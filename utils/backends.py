"""
推理后端：
  * HFBackend   —— transformers 自写采样循环（KV cache），CPU / GPU 均可；白盒提取用一次前向传播精确复现 P'。
  * VLLMBackend —— vLLM V0 AsyncLLMEngine（需 vllm<=0.10 且 VLLM_USE_V1=0），生成速度快；
                   白盒提取通过 prompt_logprobs（top-N 对数概率）复现截断后的 P'。
两者对外接口一致：
  async for token_ids in backend.stream(prompt_ids, processor, sampling, seed, request_id): ...
  supports = await backend.score_supports(prompt_ids, gen_ids, sampling)
"""
from __future__ import annotations

import asyncio
import os
import threading
import uuid
from typing import AsyncIterator, Dict, List, Optional, Sequence

import numpy as np

from utils.sampling import Support, sample_from, support_from_dense, support_from_sparse
from utils.scheme import MAX_SUPPORT, SamplingConfig


# ---------------------------------------------------------------------------- 公共工具
def resolve_model_path(model_path: str, hub: str = "modelscope") -> str:
    """本地目录直接返回；否则按 hub 下载（modelscope 不可用时回退到 HuggingFace Hub 的模型 id）。"""
    if os.path.isdir(model_path):
        return model_path
    if hub == "modelscope":
        try:
            from modelscope import snapshot_download
            return snapshot_download(model_path)
        except ImportError:
            print("[警告] 未安装 modelscope，改为从 HuggingFace Hub 加载", model_path)
    return model_path


def load_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def collect_stop_ids(tokenizer, path: Optional[str] = None) -> List[int]:
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    for tok in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            ids.add(int(tid))
    if path is not None:
        try:
            from transformers import GenerationConfig
            gc = GenerationConfig.from_pretrained(path)
            eos = gc.eos_token_id
            if eos is not None:
                ids.update([int(eos)] if isinstance(eos, int) else [int(e) for e in eos])
        except Exception:
            pass
    return sorted(ids)


def build_prompt_ids(tokenizer, query: str, system_prompt: Optional[str] = None,
                     enable_thinking: bool = False) -> List[int]:
    """Qwen3 聊天模板；enable_thinking=False 时使用非思考模式（模板会插入空的 <think></think>）。"""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": query or ""})
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=enable_thinking)
    else:  # 无模板的基座模型：直接续写
        text = (system_prompt + "\n" if system_prompt else "") + (query or "")
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_text(tokenizer, text: str) -> List[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


# ---------------------------------------------------------------------------- HF 后端
class HFBackend:
    name = "hf"

    def __init__(self, model_path: str, device: str = "auto", dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if dtype == "auto":
            if device.startswith("cuda"):
                torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                torch_dtype = torch.float32
        else:
            torch_dtype = getattr(torch, dtype)
        self.tokenizer = load_tokenizer(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype, trust_remote_code=True)
        self.model.to(device).eval()
        self.dtype = str(torch_dtype).replace("torch.", "")
        self.vocab_size = int(self.model.get_output_embeddings().weight.shape[0])
        self.stop_ids = collect_stop_ids(self.tokenizer, model_path)
        self._lock = threading.Lock()
        self._cancel: Dict[str, threading.Event] = {}
        self._keep_kw = "logits_to_keep"

    def _forward(self, keep: int, **kw):
        """只计算最后 keep 个位置的 logits（Qwen3 支持 logits_to_keep；不支持的模型退回到完整 logits）。"""
        if self._keep_kw:
            try:
                return self.model(**kw, **{self._keep_kw: keep}).logits[:, -keep:]
            except TypeError:
                self._keep_kw = None
        return self.model(**kw).logits[:, -keep:]

    # -- 生成 -----------------------------------------------------------------
    def _generate_blocking(self, prompt_ids, processor, sampling: SamplingConfig, seed: int,
                           cancel: threading.Event, push):
        torch = self.torch
        rng = np.random.default_rng(seed)
        out_ids: List[int] = []
        with self._lock, torch.inference_mode():
            input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
            past = None
            for _ in range(sampling.max_new_tokens):
                if cancel.is_set():
                    break
                kw = {"input_ids": input_ids, "past_key_values": past, "use_cache": True}
                if self._keep_kw:
                    try:
                        outputs = self.model(**kw, logits_to_keep=1)
                    except TypeError:
                        self._keep_kw = None
                        outputs = self.model(**kw)
                else:
                    outputs = self.model(**kw)
                past = outputs.past_key_values
                ids, q = processor.step(outputs.logits[0, -1], out_ids)
                tok = sample_from(ids, q, rng)
                out_ids.append(tok)
                push(list(out_ids))
                if tok in self.stop_ids:
                    break
                input_ids = torch.tensor([[tok]], dtype=torch.long, device=self.device)

    async def stream(self, prompt_ids, processor, sampling: SamplingConfig, seed: int,
                     request_id: Optional[str] = None) -> AsyncIterator[List[int]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()
        rid = request_id or uuid.uuid4().hex
        self._cancel[rid] = cancel
        _END = object()

        def push(item):
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def worker():
            try:
                self._generate_blocking(prompt_ids, processor, sampling, seed, cancel, push)
            except Exception as e:  # 把异常带回事件循环
                push(e)
            finally:
                push(_END)

        threading.Thread(target=worker, daemon=True).start()
        try:
            while True:
                item = await queue.get()
                if item is _END:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            cancel.set()
            self._cancel.pop(rid, None)

    async def abort(self, request_id: str):
        ev = self._cancel.get(request_id)
        if ev is not None:
            ev.set()

    # -- 白盒复现 ---------------------------------------------------------------
    def _score_blocking(self, prompt_ids, gen_ids, sampling: SamplingConfig) -> List[Support]:
        torch = self.torch
        n = len(gen_ids)
        if n == 0:
            return []
        with self._lock, torch.inference_mode():
            full = torch.tensor([list(prompt_ids) + list(gen_ids)], dtype=torch.long, device=self.device)
            # 只保留最后 n+1 个位置的 logits：第 t 行预测 gen_ids[t]
            logits = self._forward(n + 1, input_ids=full, use_cache=False)[0]
            return [support_from_dense(logits[t], gen_ids[:t], t, sampling, self.stop_ids) for t in range(n)]

    async def score_supports(self, prompt_ids, gen_ids, sampling: SamplingConfig) -> List[Support]:
        return await asyncio.to_thread(self._score_blocking, list(prompt_ids), list(gen_ids), sampling)

    def describe(self) -> Dict[str, str]:
        return {"backend": "transformers", "device": self.device, "dtype": self.dtype}


# ---------------------------------------------------------------------------- vLLM 后端
class VLLMBackend:
    name = "vllm"

    def __init__(self, model_path: str, tensor_parallel_size: int = 1, quantization: Optional[str] = None,
                 dtype: str = "auto", max_model_len: int = 4096, gpu_memory_utilization: float = 0.8):
        os.environ.setdefault("VLLM_USE_V1", "0")   # 逐请求 logits_processors 只在 V0 引擎中可用
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        from vllm.sampling_params import SamplingParams
        self.SamplingParams = SamplingParams
        self.tokenizer = load_tokenizer(model_path)
        self.max_logprobs = 2 * MAX_SUPPORT + 16
        args = AsyncEngineArgs(
            model=model_path, tokenizer=model_path, trust_remote_code=True,
            tensor_parallel_size=tensor_parallel_size, quantization=quantization, dtype=dtype,
            max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
            max_logprobs=self.max_logprobs, enable_prefix_caching=False,
        )
        self.engine = AsyncLLMEngine.from_engine_args(args)
        from transformers import AutoConfig
        self.vocab_size = int(AutoConfig.from_pretrained(model_path, trust_remote_code=True).vocab_size)
        self.stop_ids = collect_stop_ids(self.tokenizer, model_path)
        self.device = "cuda"
        self.dtype = dtype

    async def stream(self, prompt_ids, processor, sampling: SamplingConfig, seed: int,
                     request_id: Optional[str] = None) -> AsyncIterator[List[int]]:
        # 温度 / top-k / top-p / 惩罚 / 强制长度都在 processor 内完成，引擎按其输出直接采样
        params = self.SamplingParams(
            n=1, temperature=1.0, top_p=1.0, max_tokens=sampling.max_new_tokens,
            min_tokens=sampling.min_new_tokens, stop_token_ids=self.stop_ids, seed=seed,
            logits_processors=[processor], skip_special_tokens=True,
        )
        rid = request_id or uuid.uuid4().hex
        try:
            async for out in self.engine.generate({"prompt_token_ids": list(prompt_ids)}, params, rid):
                yield list(out.outputs[0].token_ids)
        finally:
            await self.engine.abort(rid)

    async def abort(self, request_id: str):
        await self.engine.abort(request_id)

    async def score_supports(self, prompt_ids, gen_ids, sampling: SamplingConfig) -> List[Support]:
        n = len(gen_ids)
        if n == 0:
            return []
        n_lp = min(self.max_logprobs, 2 * sampling.effective_top_k + 16)
        params = self.SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=1, prompt_logprobs=n_lp)
        full = list(prompt_ids) + list(gen_ids)
        final = None
        async for out in self.engine.generate({"prompt_token_ids": full}, params, uuid.uuid4().hex):
            final = out
        plp = final.prompt_logprobs  # list[Optional[dict[token_id, Logprob]]]，第 i 项为位置 i 的分布
        P = len(prompt_ids)
        sups: List[Support] = []
        for t in range(n):
            d = plp[P + t]
            if not d:
                sups.append(None)
                continue
            ids = np.fromiter(d.keys(), dtype=np.int64)
            lps = np.fromiter((lp.logprob for lp in d.values()), dtype=np.float64)
            sups.append(support_from_sparse(ids, lps, gen_ids[:t], t, sampling, self.stop_ids))
        return sups

    def describe(self) -> Dict[str, str]:
        return {"backend": "vLLM (V0 engine)", "device": self.device, "dtype": self.dtype}

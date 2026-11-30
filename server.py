"""
大语言模型多比特水印服务端（Disreo：分布重组多比特水印）

启动示例
    CUDA_VISIBLE_DEVICES=0 python server.py --model_path Qwen/Qwen3-8B --backend vllm
    python server.py --model_path Qwen/Qwen3-0.6B --backend hf          # 无 vLLM / CPU 环境

接口
    GET  /info            模型、后端与两种模式的默认参数
    POST /generate_chat   流式生成带水印文本（每个 JSON 块以 \\0 结尾），结束时附带提取自检结果
    POST /detect_chat     水印提取：mode=blackbox 只需文本；mode=whitebox 需原始水印文本 + 原始提问（模型重算 P'）
    POST /attack          对文本做随机增 / 删 / 改，模拟轻度编辑攻击
    POST /stop            停止某个用户正在进行的生成
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from utils.attacks import ATTACK_KINDS, edit_tokens
from utils.backends import (HFBackend, VLLMBackend, build_prompt_ids, encode_text, resolve_model_path)
from utils.message import bit_accuracy, check_message
from utils.scheme import (BIT_CHOICES, BLACKBOX, MAX_SUPPORT, MODE_LABELS, MODES, WHITEBOX,
                          SamplingConfig, WatermarkScheme, default_scheme, recommended_bits)
from utils.watermark_processor import BlackBoxExtractor, WatermarkLogitsProcessor, WhiteBoxExtractor

VERSION = "2.0"
app = FastAPI(title="Disreo LLM Watermark Server", version=VERSION)

STATE: Dict[str, Any] = {}          # args / backend / tokenizer / model_name
RECORDS: "OrderedDict[str, Dict]" = OrderedDict()   # 文本哈希 -> 生成记录（白盒提取自动匹配原始提问用）
MAX_RECORDS = 2000
USER_REQUESTS: Dict[str, str] = {}  # userId -> 正在进行的 request_id


# ============================================================================ 工具函数
def _text_key(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _chunk(obj: Dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\0").encode("utf-8")


def _parse_configs(body: Dict) -> (WatermarkScheme, SamplingConfig):
    mode = body.get("mode") or BLACKBOX
    if mode not in MODES:
        raise ValueError(f"未知模式 {mode!r}，可选 {MODES}")
    scheme_in = dict(body.get("scheme") or {})
    scheme_in["mode"] = mode
    n_bits = body.get("watermark_len") or scheme_in.get("n_bits")
    if n_bits:
        scheme_in["n_bits"] = int(n_bits)
    scheme = WatermarkScheme.from_dict(scheme_in, base=default_scheme(mode))
    samp_in = dict(body.get("sampling") or {})
    for k in ("temperature", "top_p", "top_k", "presence_penalty", "max_new_tokens", "min_new_tokens"):
        if k in body and k not in samp_in:
            samp_in[k] = body[k]
    if body.get("force_length") is not None and "min_new_tokens" not in samp_in:
        mx = int(samp_in.get("max_new_tokens", SamplingConfig().max_new_tokens))
        samp_in["min_new_tokens"] = mx if body["force_length"] else 0
    sampling = SamplingConfig.from_dict(samp_in, base=STATE["default_sampling"])
    return scheme, sampling


def _decode(ids: List[int]) -> str:
    return STATE["tokenizer"].decode(ids, skip_special_tokens=True)


def _strip_stop(ids: List[int]) -> List[int]:
    stops = set(STATE["backend"].stop_ids)
    out = list(ids)
    while out and out[-1] in stops:
        out.pop()
    return out


def _remember(text: str, record: Dict):
    key = _text_key(text)
    RECORDS[key] = record
    RECORDS.move_to_end(key)
    while len(RECORDS) > MAX_RECORDS:
        RECORDS.popitem(last=False)
    log_file = STATE["args"].log_file
    if log_file:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({**record, "text": text}, ensure_ascii=False) + "\n")


def _compare(result: Dict, reference: Optional[str]) -> Dict:
    if not reference:
        return result
    chk = check_message(reference, result["n_bits"])
    if not chk.ok:
        result["reference_note"] = chk.note
        return result
    ref = chk.bits
    result["reference"] = ref
    result["bit_accuracy"] = bit_accuracy(result["bits"], ref)
    result["mismatch_positions"] = [i for i, (a, b) in enumerate(zip(result["bits"], ref)) if a != b]
    result["exact_match"] = result["bits"] == ref
    return result


async def run_detection(token_ids: List[int], scheme: WatermarkScheme, sampling: SamplingConfig,
                        prompt_ids: Optional[List[int]], alpha: float) -> Dict:
    t0 = time.time()
    if scheme.mode == BLACKBOX:
        res = BlackBoxExtractor(scheme).extract(token_ids, alpha=alpha)
    else:
        supports = await STATE["backend"].score_supports(prompt_ids, token_ids, sampling)
        res = await asyncio.to_thread(WhiteBoxExtractor(scheme).extract, token_ids, supports, alpha)
    res["elapsed"] = round(time.time() - t0, 3)
    res["mode_label"] = MODE_LABELS[scheme.mode]
    return res


# ============================================================================ 接口
@app.get("/info")
async def info():
    be = STATE["backend"]
    return {
        "version": VERSION,
        "model_name": STATE["model_name"],
        "model_path": STATE["args"].model_path,
        "backend": be.describe(),
        "vocab_size": be.vocab_size,
        "enable_thinking": STATE["args"].enable_thinking,
        "sampling_defaults": STATE["default_sampling"].to_dict(),
        "max_support": MAX_SUPPORT,
        "bit_choices": BIT_CHOICES,
        "attack_kinds": ATTACK_KINDS,
        "modes": {m: {"label": MODE_LABELS[m], "recommended_bits": recommended_bits(m),
                      "scheme": default_scheme(m).to_dict()} for m in MODES},
    }


@app.post("/generate_chat")
async def generate_chat(request: Request):
    """生成带水印文本（流式）。兼容旧字段：query / watermark / watermark_len / userId / gradio。"""
    body = await request.json()

    async def error_stream(msg: str):
        yield _chunk({"type": "error", "error": msg})

    try:
        query = body.get("query")
        if not query:
            return StreamingResponse(error_stream("提问不能为空"))
        scheme, sampling = _parse_configs(body)
        chk = check_message(body.get("watermark", ""), scheme.n_bits)
        if not chk.ok:
            return StreamingResponse(error_stream(chk.note))
        seed = body.get("seed")
        seed = int(seed) if seed not in (None, "", -1, "-1") else random.randrange(1, 2 ** 31 - 1)
        system_prompt = body.get("system_prompt") or None
        tok = STATE["tokenizer"]
        backend = STATE["backend"]
        prompt_ids = build_prompt_ids(tok, query, system_prompt, STATE["args"].enable_thinking)
        processor = WatermarkLogitsProcessor(scheme, chk.bits, sampling, stop_ids=backend.stop_ids)
        user_id = str(body.get("userId") or "anonymous")
        request_id = uuid.uuid4().hex
        USER_REQUESTS[user_id] = request_id
    except Exception as e:
        return StreamingResponse(error_stream(f"参数错误：{e}"))

    async def stream():
        t0 = time.time()
        gen_ids: List[int] = []
        try:
            yield _chunk({"type": "start", "watermark_embed": chk.bits, "message_note": chk.note,
                          "message_level": chk.level, "seed": seed, "prompt_tokens": len(prompt_ids),
                          "scheme": scheme.to_dict(), "sampling": sampling.to_dict()})
            last_emit = 0.0
            async for ids in backend.stream(prompt_ids, processor, sampling, seed, request_id):
                gen_ids = ids
                now = time.time()
                if now - last_emit > 0.05:
                    last_emit = now
                    yield _chunk({"type": "delta", "text": _decode(_strip_stop(gen_ids)).rstrip("�"),
                                  "n_tokens": len(_strip_stop(gen_ids)), "watermark_embed": chk.bits})
            gen_ids = _strip_stop(gen_ids)
            gen_time = time.time() - t0
            text = _decode(gen_ids)
            stopped = USER_REQUESTS.get(user_id) != request_id
            retok = encode_text(tok, text)
            record = {"query": query, "system_prompt": system_prompt, "prompt_ids": prompt_ids,
                      "mode": scheme.mode, "n_bits": scheme.n_bits, "sampling": sampling.to_dict(),
                      "seed": seed, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            if STATE["args"].log_file:
                record["watermark"] = chk.bits
            _remember(text, record)
            # 生成后立即按“检测端”的方式从文本做一次提取，作为自检
            det = await run_detection(retok, scheme, sampling, prompt_ids, STATE["args"].alpha)
            det = _compare(det, chk.bits)
            yield _chunk({
                "type": "final", "text": text, "n_tokens": len(gen_ids), "n_tokens_retokenized": len(retok),
                "retokenize_consistent": retok == gen_ids,
                "watermark_embed": chk.bits, "watermark_detected": det["bits"], "detect": det,
                "stats": processor.summary(), "seed": seed, "stopped": stopped,
                "gen_time": round(gen_time, 3), "tokens_per_s": round(len(gen_ids) / max(gen_time, 1e-6), 2),
                "model_name": STATE["model_name"], "scheme": scheme.to_dict(), "sampling": sampling.to_dict(),
            })
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            yield _chunk({"type": "error", "error": f"{type(e).__name__}: {e}"})
        finally:
            if USER_REQUESTS.get(user_id) == request_id:
                USER_REQUESTS.pop(user_id, None)

    return StreamingResponse(stream(), media_type="application/octet-stream")


@app.post("/detect_chat")
async def detect_chat(request: Request):
    """
    水印提取。字段：text（必填）、mode、watermark_len、scheme、sampling、
    query（白盒：原始提问）、use_record（白盒：按文本自动匹配服务端生成记录，默认 true）、reference（可选，计算比特准确率）。
    """
    try:
        body = await request.json()
        text = body.get("text")
        if not text or not str(text).strip():
            return JSONResponse({"error": "待检测文本不能为空"}, status_code=400)
        scheme, sampling = _parse_configs(body)
        tok = STATE["tokenizer"]
        token_ids = body.get("token_ids") or encode_text(tok, text)
        notes = []
        prompt_ids = None
        if scheme.mode == WHITEBOX:
            rec = RECORDS.get(_text_key(text)) if body.get("use_record", True) else None
            if rec is not None:
                prompt_ids = rec["prompt_ids"]
                sampling = SamplingConfig.from_dict(rec["sampling"])
                notes.append(f"已匹配服务端生成记录（{rec['created']}），使用其原始提问与采样参数")
            else:
                query = body.get("query")
                if not query:
                    notes.append("未提供原始提问且未匹配到生成记录：以空提问复现分布，白盒结果可能不准确")
                prompt_ids = build_prompt_ids(tok, query or "", body.get("system_prompt") or None,
                                              STATE["args"].enable_thinking)
        res = await run_detection(list(map(int, token_ids)), scheme, sampling, prompt_ids,
                                  float(body.get("alpha") or STATE["args"].alpha))
        res = _compare(res, body.get("reference"))
        res["notes"] = notes
        res["watermark_detected"] = res["bits"]     # 兼容旧字段
        res["sampling"] = sampling.to_dict()
        res["scheme"] = scheme.to_dict()
        return JSONResponse(res)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


@app.post("/attack")
async def attack(request: Request):
    try:
        body = await request.json()
        text = body.get("text") or ""
        kind = body.get("kind", "mixed")
        ratio = float(body.get("ratio", 0.05))
        seed = body.get("seed")
        tok = STATE["tokenizer"]
        ids = encode_text(tok, text)
        special = set(getattr(tok, "all_special_ids", []) or [])
        pool = [t for t in ids if t not in special]
        new_ids, stats = edit_tokens(ids, ratio, kind, seed=None if seed in (None, "", -1) else int(seed), pool=pool)
        return JSONResponse({"text": _decode(new_ids), "stats": stats, "n_tokens_before": len(ids),
                             "n_tokens_after": len(new_ids), "kind": kind, "kind_label": ATTACK_KINDS.get(kind, kind),
                             "ratio": ratio})
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)


@app.post("/stop")
async def stop(request: Request):
    body = await request.json()
    user_id = str(body.get("userId") or "anonymous")
    rid = USER_REQUESTS.pop(user_id, None)
    if rid:
        await STATE["backend"].abort(rid)
    return {"stopped": bool(rid)}


# ============================================================================ 启动
def parse_command_line_arguments():
    parser = argparse.ArgumentParser(description="Disreo 多比特水印服务端")
    parser.add_argument("--model_path", default="Qwen/Qwen3-8B", type=str, help="模型路径或模型 id（Qwen3 系列）")
    parser.add_argument("--model_name", default=None, type=str, help="前端显示的模型名，缺省取路径最后一段")
    parser.add_argument("--hub", default="modelscope", choices=["modelscope", "hf"], help="模型 id 的下载来源")
    parser.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"],
                        help="auto：可用 vLLM 且有 GPU 时用 vLLM，否则用 transformers")
    parser.add_argument("--device", default="auto", type=str, help="hf 后端设备：auto/cuda/cuda:0/cpu")
    parser.add_argument("--dtype", default="auto", type=str, help="数据类型，如 auto/bfloat16/float16/float32")
    parser.add_argument("--tensor_parallel_size", default=1, type=int)
    parser.add_argument("--quantization", default=None, type=str)
    parser.add_argument("--gpu_memory_utilization", default=0.8, type=float, help="vLLM GPU 显存占用比例")
    parser.add_argument("--max_model_len", default=4096, type=int, help="模型最大输入长度")
    parser.add_argument("--enable_thinking", action="store_true", help="开启 Qwen3 思考模式（默认关闭）")
    parser.add_argument("--host", default="0.0.0.0", type=str, help="服务监听地址")
    parser.add_argument("--port", default=8509, type=int, help="服务监听端口")
    parser.add_argument("--temperature", default=0.8, type=float, help="默认采样温度")
    parser.add_argument("--top_p", default=0.95, type=float)
    parser.add_argument("--top_k", default=50, type=int)
    parser.add_argument("--presence_penalty", default=0.0, type=float)
    parser.add_argument("--max_new_tokens", default=200, type=int, help="默认生成 token 数")
    parser.add_argument("--alpha", default=1e-3, type=float, help="判定“检测到水印”的显著性水平")
    parser.add_argument("--log_file", default=None, type=str, help="可选：把每次生成（含水印信息）追加写入 jsonl")
    return parser.parse_args()


def build_backend(args):
    path = resolve_model_path(args.model_path, args.hub)
    backend = args.backend
    if backend == "auto":
        try:
            import torch
            import vllm  # noqa: F401
            backend = "vllm" if torch.cuda.is_available() else "hf"
        except Exception:
            backend = "hf"
    if backend == "vllm":
        return VLLMBackend(path, args.tensor_parallel_size, args.quantization, args.dtype,
                           args.max_model_len, args.gpu_memory_utilization)
    return HFBackend(path, device=args.device, dtype=args.dtype)


if __name__ == "__main__":
    args = parse_command_line_arguments()
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "(未设置)"))
    backend = build_backend(args)
    STATE.update({
        "args": args, "backend": backend, "tokenizer": backend.tokenizer,
        "model_name": args.model_name or os.path.basename(os.path.normpath(args.model_path)),
        "default_sampling": SamplingConfig(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                           presence_penalty=args.presence_penalty,
                                           max_new_tokens=args.max_new_tokens, min_new_tokens=args.max_new_tokens),
    })
    print(f"模型加载成功：{STATE['model_name']} | 后端 {backend.describe()} | 词表 {backend.vocab_size}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_keep_alive=30)

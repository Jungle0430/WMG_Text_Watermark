"""
采样分布 P' 的计算：存在惩罚 -> 屏蔽结束符(强制长度) -> 温度 -> top-k -> top-p。

关键设计：这些变换全部在水印处理器内部、在 Psi 重组 *之前* 完成，推理引擎随后以
temperature=1、不截断、不惩罚的方式按处理器输出直接采样。这样
  * 最终采样分布严格等于“对 P' 做 Psi 重组”的结果（原代码里 vLLM 会在水印之后再做重复惩罚和温度，
    实际分布与水印设计不一致）；
  * 白盒提取端可以用同一套函数从前向传播的 logits 精确复现 P'。

惩罚项使用加性的 presence penalty（Qwen3 官方推荐的抑制重复方式）。它对 logits 平移不变，
因此即使只拿到 log-softmax（例如 vLLM 的 prompt_logprobs）也能精确复现；
HF 风格的乘性 repetition_penalty 依赖 logits 的正负号，无法从 logprob 复现，故不再使用。

返回值是截断后的支撑集 (token_ids, probs)，probs 为 float64 且和为 1。
"""
from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np

try:  # torch 只在处理稠密 logits 时需要
    import torch
except Exception:  # pragma: no cover
    torch = None

from utils.scheme import SamplingConfig

Support = Tuple[np.ndarray, np.ndarray]


def _finish(ids: np.ndarray, logits: np.ndarray, cfg: SamplingConfig) -> Support:
    """ids/logits 已按 logits 降序排列且完成 top-k；做温度、softmax 与 top-p。"""
    z = np.asarray(logits, dtype=np.float64) / cfg.temperature
    finite = np.isfinite(z)
    if not finite.any():
        raise ValueError("所有候选 token 均被屏蔽")
    ids, z = ids[finite], z[finite]
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    if cfg.top_p < 1.0 and len(p) > 1:
        cum = np.cumsum(p)
        keep = int(np.searchsorted(cum, cfg.top_p - 1e-12) + 1)  # 累计概率首次达到 top_p 的最短前缀
        keep = max(1, min(keep, len(p)))
        ids, p = ids[:keep], p[:keep]
        p = p / p.sum()
    return np.asarray(ids, dtype=np.int64), p


def support_from_dense(logits_row, output_ids: Sequence[int], step: int, cfg: SamplingConfig,
                       stop_ids: Iterable[int] = ()) -> Support:
    """从一整行 logits（torch.Tensor，任意设备/精度）计算支撑集。output_ids 为此前已生成的 token。"""
    x = logits_row.detach().reshape(-1).float().clone()
    V = x.shape[0]
    if cfg.presence_penalty != 0.0 and len(output_ids) > 0:
        hist = sorted(set(int(i) for i in output_ids if 0 <= int(i) < V))
        if hist:
            x[torch.as_tensor(hist, dtype=torch.long, device=x.device)] -= cfg.presence_penalty
    if step < cfg.min_new_tokens:
        stops = [int(i) for i in stop_ids if 0 <= int(i) < V]
        if stops:
            x[torch.as_tensor(stops, dtype=torch.long, device=x.device)] = float("-inf")
    k = min(cfg.effective_top_k, V)
    vals, idx = torch.topk(x, k)
    return _finish(idx.cpu().numpy(), vals.cpu().double().numpy(), cfg)


def support_from_sparse(cand_ids: np.ndarray, cand_logits: np.ndarray, output_ids: Sequence[int], step: int,
                        cfg: SamplingConfig, stop_ids: Iterable[int] = ()) -> Support:
    """
    从稀疏候选（例如 vLLM 返回的 top-N prompt_logprobs，可相差一个常数）计算支撑集。
    惩罚只会降低 logit，只要候选集合包含惩罚后的真实 top-k（N 取 2k 以上基本总能满足），结果与稠密版本一致。
    """
    ids = np.asarray(cand_ids, dtype=np.int64)
    z = np.asarray(cand_logits, dtype=np.float64).copy()
    if cfg.presence_penalty != 0.0 and len(output_ids) > 0:
        hist = np.fromiter(set(int(i) for i in output_ids), dtype=np.int64)
        z[np.isin(ids, hist)] -= cfg.presence_penalty
    if step < cfg.min_new_tokens:
        stops = np.fromiter((int(i) for i in stop_ids), dtype=np.int64)
        if stops.size:
            z[np.isin(ids, stops)] = -np.inf
    order = np.argsort(-z, kind="stable")[: cfg.effective_top_k]
    return _finish(ids[order], z[order], cfg)


def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def sample_from(ids: np.ndarray, q: np.ndarray, rng: np.random.Generator) -> int:
    q = np.asarray(q, dtype=np.float64)
    q = q / q.sum()
    return int(ids[int(rng.choice(len(q), p=q))])

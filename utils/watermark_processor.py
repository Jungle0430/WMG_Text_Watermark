"""
水印嵌入处理器与两种提取器。

符号化多比特嵌入（对原方案的推广）
------------------------------------
L 比特水印被切成若干个 s 比特的“符号”。第 t 步：
  1. 步种子 seed_t = PRF(私钥, 前 h 个生成 token)                     —— 原代码 get_rng_seed
  2. 该步负责的符号 j = PRF(seed_t) mod 符号数                         —— 原代码 random.randint 选 pos
  3. 符号取值 v = (a, w)：a = v>>b 选择 token 排列，w = v 的低 b 位选择质量窗口
     （b=1 时 w 就是原代码的比特 / flip）
  4. 在该排列与窗口下对 P' 做 Psi 重组后采样。
symbol_bits = window_bits = 1 时与原始“逐比特 + 翻转”方案完全一致。
symbol_bits = 8/16 时每个 token 同时为一个符号的全部候选值提供证据，提取端对候选值穷举打分（M 进制正交编码），
相当于很强的纠错码；window_bits > 1 时高熵 token 一次可携带多个比特。

黑盒提取：只用私钥 + 文本。统计 token 落入各候选值“目标位置区间”的次数，取得分最高者，并给出二项分布 p 值。
         上下文窗口 h=1 时一次增/删/改只破坏约 2 个 token 的证据，对轻微编辑鲁棒。
白盒提取：用原始模型对 (提示词 + 原始水印文本) 做一次前向传播复现每步的 P'，精确计算各候选值下该 token 的
         重组概率 Q_v(x_t)，按对数似然比求和后取最大者；p 值由似然比的 Markov 界给出。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from utils.message import bits_to_symbols, check_message, symbols_to_bits
from utils.prf import KeyedPRF
from utils.psi import Psi_Reorganize
from utils.sampling import Support, entropy, support_from_dense
from utils.scheme import BLACKBOX, WHITEBOX, SamplingConfig, WatermarkScheme


# ============================================================================ 统计工具
def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k)，X ~ Binomial(n, p)。"""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
            for i in range(k, n + 1)]
    m = max(logs)
    return float(min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs)))


def max_correct(p_single: float, n_candidates: int) -> float:
    """对 n 个候选取最大值的校正：1-(1-p)^n（数值稳定写法）。"""
    if p_single >= 1.0:
        return 1.0
    if p_single <= 0.0:
        return 0.0
    return float(-math.expm1(n_candidates * math.log1p(-p_single)))


def fisher_combine(pvals: Iterable[float]) -> float:
    """Fisher 法合并独立 p 值：X=-2Σln p ~ χ²(2k)，偶数自由度有闭式解。"""
    ps = [min(max(float(p), 1e-300), 1.0) for p in pvals]
    if not ps:
        return 1.0
    k = len(ps)
    half_x = -sum(math.log(p) for p in ps)          # X/2
    term, total = 1.0, 1.0
    for i in range(1, k):
        term *= half_x / i
        total += term
    return float(min(1.0, math.exp(-half_x + math.log(total))))


def fmt_p(p: float, log10_p: Optional[float] = None) -> str:
    if log10_p is not None and log10_p < -300:
        return f"<1e-{int(-log10_p)}"
    return "<1e-300" if p <= 1e-300 else f"{p:.2e}"


# ============================================================================ 公共部分
class _WatermarkBase:
    def __init__(self, scheme: WatermarkScheme):
        self.scheme = scheme
        self.sizes: List[int] = scheme.sizes
        self.layout = scheme.layout()
        self.prf = KeyedPRF(scheme.private_key, scheme.context_width)
        self.reorganize = Psi_Reorganize(psi=scheme.psi, bias_max=scheme.bias_max, entropy_topk=scheme.entropy_topk)

    def step_key(self, gen_ids: Sequence[int], t: int):
        seed = self.prf.context_seed(gen_ids, t)
        j = self.prf.symbol_index(seed, len(self.sizes))
        return seed, j

    def _ngram_repeated(self, ids: Sequence[int], t: int, seen: set) -> bool:
        """
        repeat_ngram=r：若第 t 步的前文片段 ids[t-r:t] 已作为更早某一步的前文出现过，则该步不加水印 / 不计分。
        只由 token 序列决定，嵌入端与提取端同步；需按 t 递增逐步调用。用于阻止水印放大重复循环。
        """
        r = self.scheme.repeat_ngram
        if r <= 0 or t < r:
            return False
        g = tuple(int(x) for x in ids[t - r:t])
        if g in seen:
            return True
        seen.add(g)
        return False


# ============================================================================ 嵌入
class WatermarkLogitsProcessor(_WatermarkBase):
    """
    水印处理器。两种用法：
      * ``step(logits_row, output_ids)``  -> (支撑集 token, 重组后概率)，供 HF 后端自写采样循环使用；
      * ``__call__(prompt_ids, output_ids, logits_row)`` -> 新的 logits 行，符合 vLLM V0 的
        logits_processors 三参数签名。此时 SamplingParams 必须设为 temperature=1、不截断、无惩罚，
        温度 / top-k / top-p / 惩罚 / 强制长度全部在本处理器内部完成。
    """

    def __init__(self, scheme: WatermarkScheme, message_bits: str, sampling: SamplingConfig,
                 stop_ids: Iterable[int] = (), record_stats: bool = True):
        super().__init__(scheme)
        chk = check_message(message_bits, scheme.n_bits)
        if not chk.ok:
            raise ValueError(chk.note)
        self.message_bits = chk.bits
        self.values = bits_to_symbols(self.message_bits, self.sizes)
        self.sampling = sampling
        self.stop_ids = [int(i) for i in stop_ids]
        self.record_stats = record_stats
        # 第 k 步（k>=r）的前文片段，按步存放；只由 token 历史决定，引擎重复调用同一步时也保持一致
        self._grams: List[tuple] = []
        self._gram_count: Counter = Counter()
        self.stats: Dict[str, list] = {"entropy": [], "delta": [], "symbol": [], "support": [], "skipped": []}

    def _repeated(self, output_ids: Sequence[int], t: int) -> bool:
        r = self.scheme.repeat_ngram
        if r <= 0:
            return False
        keep = max(0, t - r)                       # 第 r..t-1 步的前文
        while len(self._grams) > keep:             # 被重复调用：回退
            self._gram_count[self._grams.pop()] -= 1
        while len(self._grams) < keep:             # 补齐
            k = len(self._grams) + r
            g = tuple(int(x) for x in output_ids[k - r:k])
            self._grams.append(g)
            self._gram_count[g] += 1
        if t < r:
            return False
        g = tuple(int(x) for x in output_ids[t - r:t])
        rep = self._gram_count[g] > 0
        self._grams.append(g)
        self._gram_count[g] += 1
        return rep

    def watermark_support(self, ids: np.ndarray, p: np.ndarray, output_ids: Sequence[int]) -> np.ndarray:
        t = len(output_ids)
        seed, j = self.step_key(output_ids, t)
        skipped = self._repeated(output_ids, t)
        delta = 0.0
        if skipped or len(ids) < 2:
            q = p
        else:
            lay = self.layout[j]
            v = self.values[j]
            a, w = v >> lay["window_bits"], v & (lay["n_windows"] - 1)
            os_ = self.prf.order_seeds(seed, j, 1, orders=[a])
            u = self.prf.uniforms(os_, ids)[0]
            r = self.prf.offsets(os_, lay["n_windows"])[0]
            delta = self.reorganize.bias_strength(p)
            q = self.reorganize.reorganize(p, u, window=w, n_windows=lay["n_windows"], offset=r, delta=delta)
        if self.record_stats:
            self.stats["entropy"].append(entropy(p))
            self.stats["delta"].append(delta)
            self.stats["symbol"].append(j)
            self.stats["support"].append(len(ids))
            self.stats["skipped"].append(skipped)
        return q

    def step(self, logits_row, output_ids: Sequence[int]):
        ids, p = support_from_dense(logits_row, output_ids, len(output_ids), self.sampling, self.stop_ids)
        return ids, self.watermark_support(ids, p, output_ids)

    def __call__(self, prompt_ids, output_ids, logits_row):
        ids, q = self.step(logits_row, list(output_ids))
        out = torch.full_like(logits_row, float("-inf"))
        with np.errstate(divide="ignore"):
            logq = np.log(q)
        out[torch.as_tensor(ids, dtype=torch.long, device=logits_row.device)] = \
            torch.as_tensor(logq, dtype=out.dtype, device=logits_row.device)
        return out

    def summary(self) -> Dict[str, float]:
        ent = np.asarray(self.stats["entropy"], dtype=np.float64)
        if ent.size == 0:
            return {}
        return {
            "mean_entropy": float(ent.mean()),
            "high_entropy_ratio": float((ent > 0.5).mean()),
            "mean_bias": float(np.mean(self.stats["delta"])),
            "mean_support": float(np.mean(self.stats["support"])),
            "skipped_steps": int(np.sum(self.stats["skipped"])),
        }


# ============================================================================ 黑盒提取
class BlackBoxExtractor(_WatermarkBase):
    """只需私钥与文本（token 序列）。"""

    def extract(self, token_ids: Sequence[int], alpha: float = 1e-3, dedup: bool = True) -> Dict:
        token_ids = [int(x) for x in token_ids]
        n_sym = len(self.sizes)
        counts = [np.zeros((lay["n_orders"], lay["n_windows"]), dtype=np.int64) for lay in self.layout]
        n_tok = [0] * n_sym
        seen_pairs, seen_grams = set(), set()
        skipped = 0
        for t, x in enumerate(token_ids):
            seed, j = self.step_key(token_ids, t)
            if self._ngram_repeated(token_ids, t, seen_grams):
                skipped += 1
                continue
            if dedup:   # 同一 (上下文, token) 只计一次，避免重复片段虚增得分
                key = (seed, x)
                if key in seen_pairs:
                    skipped += 1
                    continue
                seen_pairs.add(key)
            lay = self.layout[j]
            os_ = self.prf.order_seeds(seed, j, lay["n_orders"])
            u = self.prf.uniforms(os_, np.array([x]))[:, 0]
            r = self.prf.offsets(os_, lay["n_windows"])
            win = np.minimum((np.mod(u - r, 1.0) * lay["n_windows"]).astype(np.int64), lay["n_windows"] - 1)
            counts[j][np.arange(lay["n_orders"]), win] += 1
            n_tok[j] += 1

        symbols, values, pvals = [], [], []
        hit_total = 0
        exp_total = 0.0
        var_total = 0.0
        for j, lay in enumerate(self.layout):
            s, M = lay["size"], lay["n_windows"]
            n = n_tok[j]
            scores = counts[j].reshape(-1)                       # 下标 = a*M + w = 候选值 v
            v = int(np.argmax(scores)) if n > 0 else 0
            sc = int(scores[v]) if n > 0 else 0
            p0 = 1.0 / M
            z = (sc - n * p0) / math.sqrt(n * p0 * (1 - p0)) if n > 0 else 0.0
            p_one = binom_sf(sc, n, p0) if n > 0 else 1.0
            p_adj = max_correct(p_one, 2 ** s)
            srt = np.sort(scores)[::-1]
            margin = int(srt[0] - srt[1]) if len(srt) > 1 else int(srt[0])
            hit_total += sc
            exp_total += n * p0
            var_total += n * p0 * (1 - p0)
            values.append(v)
            if n > 0:
                pvals.append(p_adj)
            symbols.append({
                "index": j, "size": s, "value": v, "bits": format(v, f"0{s}b"), "n_tokens": n,
                "score": sc, "expected_null": round(n * p0, 2), "z": round(z, 3), "margin": margin,
                "p_value": p_adj, "p_value_str": fmt_p(p_adj),
            })
        p_total = fisher_combine(pvals) if pvals else 1.0
        n_scored = sum(n_tok)
        bits = symbols_to_bits(values, self.sizes)
        z_all = (hit_total - exp_total) / math.sqrt(var_total) if var_total > 0 else 0.0
        return {
            "mode": BLACKBOX, "n_bits": self.scheme.n_bits, "bits": bits,
            "n_tokens": len(token_ids), "n_scored": n_scored, "n_skipped": skipped,
            "hit_rate": round(hit_total / n_scored, 4) if n_scored else 0.0,
            "z_score": round(z_all, 3),
            "p_value": p_total, "p_value_str": fmt_p(p_total),
            "detected": bool(p_total < alpha), "alpha": alpha,
            "symbols": symbols,
        }


# ============================================================================ 白盒提取
class WhiteBoxExtractor(_WatermarkBase):
    """
    需要原始水印文本与原始模型：由调用方（服务端后端）对 (提示词 + 文本) 做前向传播，
    按与生成时相同的 SamplingConfig 复现每步支撑集 supports[t] = (ids, P')，再交给本类打分。
    """

    _CHUNK = 2048  # 有偏置时按排列分块计算，限制内存

    def _step_ratios(self, ids: np.ndarray, p: np.ndarray, idx: int, seed: int, j: int) -> np.ndarray:
        """返回该步在符号 j 的全部 2^s 个候选值下的 Q_v(x)/P'(x)，下标 v = a*M + w。"""
        lay = self.layout[j]
        A, M = lay["n_orders"], lay["n_windows"]
        os_ = self.prf.order_seeds(seed, j, A)
        U = self.prf.uniforms(os_, ids)                       # [A, K]
        r = self.prf.offsets(os_, M)                          # [A]
        delta = self.reorganize.bias_strength(p)
        if delta <= 0.0:
            return self.reorganize.ratio_unbiased(p, idx, U, r, M).reshape(-1)
        ratio = np.empty(A * M, dtype=np.float64)
        px = max(float(p[idx]), 1e-300)
        for a0 in range(0, A, self._CHUNK):
            Ua = U[a0:a0 + self._CHUNK]
            n = len(Ua)
            q = self.reorganize.reorganize(p, np.repeat(Ua, M, axis=0), window=np.tile(np.arange(M), n),
                                           n_windows=M, offset=np.repeat(r[a0:a0 + n], M), delta=delta)
            ratio[a0 * M:(a0 + n) * M] = q[:, idx] / px
        return ratio

    def extract(self, token_ids: Sequence[int], supports: Sequence[Optional[Support]], alpha: float = 1e-3) -> Dict:
        token_ids = [int(x) for x in token_ids]
        eps = self.scheme.eps
        n_sym = len(self.sizes)
        ll = [np.zeros(2 ** s, dtype=np.float64) for s in self.sizes]
        n_tok = [0] * n_sym
        n_info = [0] * n_sym
        missing = 0
        skipped = 0
        seen_grams: set = set()
        for t, x in enumerate(token_ids):
            seed, j = self.step_key(token_ids, t)
            if self._ngram_repeated(token_ids, t, seen_grams):
                skipped += 1
                continue
            sup = supports[t] if t < len(supports) else None
            if sup is None:
                missing += 1
                continue
            ids, p = sup
            hit = np.nonzero(ids == x)[0]
            if hit.size == 0:          # 该 token 不在复现的支撑集中（文本被改动 / 分词不一致 / 参数不一致）
                missing += 1
                continue
            n_tok[j] += 1
            if len(ids) < 2:           # 确定性步：所有候选值下概率都不变，不含信息
                continue
            ratio = self._step_ratios(ids, p, int(hit[0]), seed, j)
            ll[j] += np.log((1.0 - eps) * ratio + eps)
            if ratio.max() - ratio.min() > 0.5:
                n_info[j] += 1

        symbols, values = [], []
        llr_total = 0.0
        for j, s in enumerate(self.sizes):
            v = int(np.argmax(ll[j])) if n_tok[j] > 0 else 0
            best = float(ll[j][v]) if n_tok[j] > 0 else 0.0
            post = np.exp(ll[j] - ll[j].max())
            post /= post.sum()
            srt = np.sort(ll[j])[::-1]
            margin = float(srt[0] - srt[1]) if len(srt) > 1 else float(srt[0])
            log_p_sym = s * math.log(2.0) - best
            p_sym = float(math.exp(min(0.0, log_p_sym)))
            llr_total += best
            values.append(v)
            symbols.append({
                "index": j, "size": s, "value": v, "bits": format(v, f"0{s}b"), "n_tokens": n_tok[j],
                "n_informative": n_info[j], "llr": round(best, 3), "margin": round(margin, 3),
                "confidence": round(float(post[v]), 6), "p_value": p_sym,
                "p_value_str": fmt_p(p_sym, log_p_sym / math.log(10)),
            })
        # 似然比的 Markov 界：P_H0(max_m LLR(m) >= τ) <= 2^L · e^{-τ}
        log_p = self.scheme.n_bits * math.log(2.0) - llr_total
        p_total = float(math.exp(min(0.0, log_p)))
        bits = symbols_to_bits(values, self.sizes)
        return {
            "mode": WHITEBOX, "n_bits": self.scheme.n_bits, "bits": bits,
            "n_tokens": len(token_ids), "n_scored": sum(n_tok), "n_missing": missing, "n_skipped": skipped,
            "n_informative": sum(n_info), "llr": round(llr_total, 3),
            "p_value": p_total, "p_value_str": fmt_p(p_total, log_p / math.log(10)),
            "detected": bool(log_p < math.log(alpha)), "alpha": alpha,
            "min_confidence": round(min((s["confidence"] for s in symbols), default=0.0), 6),
            "symbols": symbols,
        }


# 兼容旧接口名
WatermarkExtractor = BlackBoxExtractor

"""
离线仿真（无需 GPU / 模型）：用按聊天模型熵分布构造的合成语言模型，评估水印参数的容量、鲁棒性与质量代价。
README 中的仿真数据均由本脚本得到，例如：

    python simulate.py --mode blackbox --trials 100                         # 黑盒默认参数 + 5/10/20% 增删改
    python simulate.py --mode whitebox --trials 60                          # 白盒默认参数
    python simulate.py --mode whitebox --noise 0.05                         # logits 加噪声，模拟 bf16 误差
    python simulate.py --mode blackbox --bias_max 6 --profile low           # 改偏置 / 换成更低熵的分布
    python simulate.py --mode blackbox --null                               # 无水印文本的误报率

输出：平均熵、被选 token 的平均对数概率（越低说明对原分布的偏离越大）、各攻击强度下的比特准确率 / 整串全对率 / 检出率。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import numpy as np

from utils.attacks import edit_tokens
from utils.message import bit_accuracy, random_message
from utils.sampling import _finish
from utils.scheme import SamplingConfig, WatermarkScheme, default_scheme
from utils.watermark_processor import BlackBoxExtractor, WatermarkLogitsProcessor, WhiteBoxExtractor

V = 151936
# 每步原始分布（T=1）的最大概率 p_max 的混合分布：(占比, 下界, 上界)
PROFILES = {
    "chat": [(0.45, 0.93, 0.999), (0.20, 0.70, 0.93), (0.17, 0.40, 0.70), (0.18, 0.10, 0.40)],
    "low": [(0.60, 0.95, 0.999), (0.18, 0.75, 0.95), (0.12, 0.45, 0.75), (0.10, 0.15, 0.45)],
}


class SyntheticLM:
    """每步在约 300 个候选 token 上给出一个分布：p_max 按 profile 抽取，其余质量按 Zipf 分配；候选 id 取自 Zipf 词表。"""

    def __init__(self, rng: np.random.Generator, profile: str = "chat", n_cand: int = 300):
        self.rng = rng
        self.mix = PROFILES[profile]
        self.n_cand = n_cand
        w = np.arange(1, V + 1, dtype=np.float64) ** -1.1
        self.cdf = np.cumsum(w / w.sum())
        self.perm = rng.permutation(V)

    def draw_ids(self, n: int) -> np.ndarray:
        idx = np.minimum(np.searchsorted(self.cdf, self.rng.random(n * 2)), V - 1)
        _, first = np.unique(idx, return_index=True)
        return self.perm[idx[np.sort(first)][:n]]

    def step(self):
        probs = np.array([m[0] for m in self.mix])
        _, lo, hi = self.mix[self.rng.choice(len(self.mix), p=probs / probs.sum())]
        pmax = self.rng.uniform(lo, hi)
        ids = self.draw_ids(self.n_cand)
        tail = np.arange(1, len(ids), dtype=np.float64) ** -1.2
        p = np.concatenate([[pmax], tail / tail.sum() * (1 - pmax)])
        return ids, np.log(np.maximum(p, 1e-12))


def support(ids, logits, cfg: SamplingConfig, noise: float = 0.0, rng=None):
    z = logits + (rng.normal(0, noise, size=logits.shape) if noise > 0 else 0.0)
    order = np.argsort(-z, kind="stable")[: cfg.effective_top_k]
    return _finish(ids[order], z[order], cfg)


def main():
    ap = argparse.ArgumentParser(description="Disreo 水印离线仿真")
    ap.add_argument("--mode", default="blackbox", choices=["blackbox", "whitebox"])
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--n_tokens", type=int, default=200)
    ap.add_argument("--profile", default="chat", choices=list(PROFILES))
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--attacks", default="0.05,0.1,0.2", help="黑盒攻击强度（逗号分隔）")
    ap.add_argument("--noise", type=float, default=0.0, help="白盒复现时给 logits 加的高斯噪声标准差")
    ap.add_argument("--null", action="store_true", help="不加水印，统计误报率")
    ap.add_argument("--seed", type=int, default=0)
    for k in ("n_bits", "context_width", "symbol_bits", "window_bits", "bias_max", "psi", "eps", "repeat_ngram"):
        ap.add_argument(f"--{k}", type=float if k in ("bias_max", "psi", "eps") else int, default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)
    lm = SyntheticLM(rng, args.profile)
    cfg = SamplingConfig(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                         max_new_tokens=args.n_tokens, min_new_tokens=args.n_tokens)
    over = {k: getattr(args, k) for k in ("n_bits", "context_width", "symbol_bits", "window_bits", "bias_max", "psi",
                                           "eps", "repeat_ngram") if getattr(args, k) is not None}
    scheme = WatermarkScheme.from_dict({**over, "mode": args.mode}, base=default_scheme(args.mode))
    attacks = [0.0] + ([float(x) for x in args.attacks.split(",") if x] if args.mode == "blackbox" else [])
    stats = {a: {"bit_acc": [], "exact": [], "detected": []} for a in attacks}
    ent, logp = [], []
    t0 = time.time()
    for _ in range(args.trials):
        msg = random_message(scheme.n_bits, py_rng)
        proc = WatermarkLogitsProcessor(scheme, msg, cfg)
        toks, raws = [], []
        for _t in range(args.n_tokens):
            ids, lg = lm.step()
            sid, p = support(ids, lg, cfg)
            q = p if args.null else proc.watermark_support(sid, p, toks)
            k = int(rng.choice(len(q), p=q / q.sum()))
            toks.append(int(sid[k]))
            raws.append((ids, lg))
            ent.append(float(-(p * np.log(p)).sum()))
            logp.append(math.log(p[k]))
        for a in attacks:
            if args.mode == "whitebox":
                sups = [support(ids, lg, cfg, args.noise, rng) for ids, lg in raws]
                r = WhiteBoxExtractor(scheme).extract(toks, sups)
            else:
                at = toks if a == 0 else edit_tokens(toks, a, "mixed", seed=py_rng.randrange(1 << 30),
                                                     pool=list(lm.draw_ids(500)))[0]
                r = BlackBoxExtractor(scheme).extract(at)
            stats[a]["bit_acc"].append(bit_accuracy(r["bits"], msg))
            stats[a]["exact"].append(r["bits"] == msg)
            stats[a]["detected"].append(r["detected"])
    out = {
        "scheme": scheme.to_dict(), "sampling": cfg.to_dict(), "profile": args.profile, "null": args.null,
        "mean_entropy": round(float(np.mean(ent)), 4), "mean_logp_chosen": round(float(np.mean(logp)), 4),
        "seconds": round(time.time() - t0, 1),
        "results": {f"edit {a:.0%}": {k: round(float(np.mean(v)), 4) for k, v in d.items()} for a, d in stats.items()},
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

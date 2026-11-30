"""
轻量级文本攻击模拟（token 级随机增 / 删 / 改），用于检验黑盒水印的鲁棒性。
插入与替换使用的 token 从文本自身的 token 中随机抽取，保持语言与字符集一致。
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

ATTACK_KINDS = {
    "insert": "随机插入",
    "delete": "随机删除",
    "substitute": "随机替换",
    "mixed": "混合增删改",
}


def edit_tokens(token_ids: Sequence[int], ratio: float, kind: str = "mixed", seed: Optional[int] = None,
                pool: Optional[Sequence[int]] = None) -> Tuple[List[int], Dict[str, int]]:
    """对 token 序列做 round(ratio * n) 次随机编辑，返回新序列与各类编辑次数。"""
    if kind not in ATTACK_KINDS:
        raise ValueError(f"未知攻击类型 {kind!r}，可选 {list(ATTACK_KINDS)}")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("攻击比例需在 0~1 之间")
    rng = random.Random(seed)
    toks = list(int(t) for t in token_ids)
    pool = list(pool) if pool else list(toks)
    n_edit = int(round(ratio * len(toks)))
    stats = {"insert": 0, "delete": 0, "substitute": 0}
    for _ in range(n_edit):
        k = kind if kind != "mixed" else rng.choice(["insert", "delete", "substitute"])
        if k == "delete" and len(toks) > 1:
            del toks[rng.randrange(len(toks))]
        elif k == "insert" and pool:
            toks.insert(rng.randrange(len(toks) + 1), rng.choice(pool))
        elif k == "substitute" and toks and pool:
            toks[rng.randrange(len(toks))] = rng.choice(pool)
        else:
            continue
        stats[k] += 1
    stats["total"] = stats["insert"] + stats["delete"] + stats["substitute"]
    return toks, stats

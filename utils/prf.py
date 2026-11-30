"""
设备无关的带密钥伪随机函数 (keyed PRF)。

原实现每生成一个 token 都用 ``torch.randperm(V, generator=rng)`` 生成整张词表的置换，存在三个问题：
  1. 同一种子在 CUDA 与 CPU 上得到的置换不同，嵌入端与提取端必须在同一种设备上运行；
  2. 每步要生成 15 万规模的置换，提取端对每个 token 还要重复一次，开销大；
  3. 多比特 M 进制解码需要对每个候选值重新生成置换，几乎不可行。

这里改为用 splitmix64 混合函数直接为 (上下文, 符号位置, 候选值, token) 计算一个 [0,1) 上的
均匀数 u。按 u 从小到大排序就等价于一个随机置换（u >= 0.5 即原代码中“置换后的右半区”），
但只需对真正参与采样的少量候选 token 计算，结果与设备、PyTorch 版本无关。
"""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

MASK64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_TOKEN_MUL = 0xD1B54A32D192ED03
_PAIR_MUL = 0xC2B2AE3D27D4EB4F
_SALT_CONTEXT = 0x243F6A8885A308D3
_SALT_POSITION = 0x13198A2E03707344
_SALT_ORDER = 0xA4093822299F31D0
SENTINEL_TOKEN = 0xFFFFFFFF  # 生成开始之前的“空”上下文位置
_INV_2_53 = 1.0 / 9007199254740992.0


def splitmix64(x: int) -> int:
    """标量版 splitmix64（Python 整数，结果为 64 位无符号）。"""
    x = (x + _GOLDEN) & MASK64
    x = ((x ^ (x >> 30)) * _M1) & MASK64
    x = ((x ^ (x >> 27)) * _M2) & MASK64
    return x ^ (x >> 31)


def splitmix64_np(x: np.ndarray) -> np.ndarray:
    """向量版 splitmix64（numpy uint64，溢出按 2^64 取模，与标量版逐位一致）。"""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(_GOLDEN)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(_M1)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(_M2)
        return x ^ (x >> np.uint64(31))


def key_to_seed(private_key: str) -> int:
    return int.from_bytes(hashlib.sha256(private_key.encode("utf-8")).digest()[:8], "little")


class KeyedPRF:
    """
    水印使用的全部伪随机量都由本类给出：

    * ``context_seed``  : 由私钥与前 ``context_width`` 个已生成 token 决定的步种子（对应原代码 get_rng_seed）
    * ``symbol_index``  : 该步负责嵌入第几个“符号”（对应原代码 random.randint 选 pos）
    * ``uniforms``      : 给定 (步种子, 符号位置, 候选值对) 时每个 token 的位置 u ∈ [0,1)
    """

    def __init__(self, private_key: str, context_width: int):
        if context_width < 0:
            raise ValueError("context_width 不能为负数")
        self.private_key = private_key
        self.context_width = int(context_width)
        self._key_seed = key_to_seed(private_key)
        self._base = splitmix64(self._key_seed ^ _SALT_CONTEXT ^ (self.context_width * _GOLDEN & MASK64))

    # ------------------------------------------------------------------ 上下文
    def context_tokens(self, gen_ids: Sequence[int], t: int) -> tuple:
        """第 t 个生成 token 的上下文（不足时用 SENTINEL 左补齐）。只使用生成部分，提取端无需提示词。"""
        h = self.context_width
        return tuple(int(gen_ids[i]) if i >= 0 else SENTINEL_TOKEN for i in range(t - h, t))

    def context_seed(self, gen_ids: Sequence[int], t: int) -> int:
        s = self._base
        for tok in self.context_tokens(gen_ids, t):
            s = splitmix64(s ^ (tok & MASK64))
        return s

    # ------------------------------------------------------------------ 位置分配
    @staticmethod
    def symbol_index(seed: int, n_symbols: int) -> int:
        if n_symbols <= 1:
            return 0
        return splitmix64(seed ^ _SALT_POSITION) % n_symbols

    # ------------------------------------------------------------------ token 位置 u
    @staticmethod
    def order_seeds(seed: int, symbol: int, n_orders: int, orders=None) -> np.ndarray:
        """
        符号取值 v = (a, w)：高位 a = v >> b 选择第 a 个排列，低 b 位 w 选择质量窗口。
        b = 1 时同一排列的两个候选值即原代码中的“正序 / 翻转”。
        """
        base = splitmix64(seed ^ _SALT_ORDER ^ ((symbol + 1) * _PAIR_MUL & MASK64))
        a = np.arange(n_orders, dtype=np.uint64) if orders is None else np.asarray(orders, dtype=np.uint64)
        with np.errstate(over="ignore"):
            return splitmix64_np(np.uint64(base) ^ (a * np.uint64(_GOLDEN)))

    @staticmethod
    def uniforms(order_seeds: np.ndarray, token_ids: np.ndarray) -> np.ndarray:
        """返回形状 [n_orders, n_tokens] 的 u ∈ [0,1)。"""
        ps = np.asarray(order_seeds, dtype=np.uint64).reshape(-1, 1)
        tok = np.asarray(token_ids, dtype=np.int64).astype(np.uint64).reshape(1, -1)
        with np.errstate(over="ignore"):
            r = splitmix64_np(ps ^ (tok * np.uint64(_TOKEN_MUL)))
        return (r >> np.uint64(11)).astype(np.float64) * _INV_2_53

    @staticmethod
    def offsets(order_seeds: np.ndarray, n_windows: int) -> np.ndarray:
        """窗口随机偏移 r ∈ [0,1)；M=2 时恒为 0（与原方案一致，依靠排列的翻转对称性保证无偏）。"""
        ps = np.asarray(order_seeds, dtype=np.uint64)
        if n_windows <= 2:
            return np.zeros(ps.shape, dtype=np.float64)
        r = splitmix64_np(ps ^ np.uint64(_SALT_POSITION))
        return (r >> np.uint64(11)).astype(np.float64) * _INV_2_53

"""
Psi 分布重组 (Psi_Reorganize) —— 本方法的核心嵌入算子。

原始形式（M = 2 个窗口，与原代码完全等价）
-----------------------------------------
给定截断后的采样分布 P'（支撑集上的概率 p），把 token 按密钥决定的位置 u 从小到大排列，计算累计概率质量：
  * 比特 1：累计质量位于 [0, psi) 的部分置零，[psi, 1-psi) 不变，[1-psi, 1] 加倍；
  * 比特 0：镜像处理（原代码先把置换翻转 flip 再做同样操作）。
psi = 0.5 时就是“上半质量加倍、下半质量置零”。对随机密钥取期望，重组后的分布等于 P'（无偏）。

推广形式（M = 2^b 个窗口）
-------------------------
把“上半 / 下半”推广为 M 个等宽的质量窗口 [r + w/M, r + (w+1)/M) (mod 1)，窗口序号 w 携带 b 个比特，
被选中窗口内的质量放大 M 倍、其余置零；r 为由密钥决定的随机偏移（M=2 时取 0 以保持与原方案一致）。
对 r 取期望同样严格无偏。高熵 token 一次最多可携带 b 比特（原方案最多 1 比特），
白盒模式因此能在 200 个 token 内稳定提取 32 比特。

熵自适应反馈偏置（原代码 use_bias）
---------------------------------
计算切分点之前，先给位于目标窗口对应位置区间（M=2 时即“右半区” u>=0.5）的 token 的 logit 加上
δ_t = δmax · H_norm(top-k)，使切分点向目标区间移动，便于不访问模型的黑盒提取；最终概率仍以原始 p
乘以重组权重得到（与原代码 ``shift_logits + p_logits`` 一致）。
相对原实现的修改：δ_t 不再乘以 top-k logits 的均值——logits 整体平移不改变分布，却会改变原偏置的大小
（均值为负时甚至变成负偏置），这里改为有界、平移不变的 δmax·H_norm。
"""
from __future__ import annotations

import numpy as np


def _overlap(lo_a, hi_a, lo_b, hi_b):
    return np.clip(np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b), 0.0, None)


def window_overlap(prev: np.ndarray, cum: np.ndarray, start: np.ndarray, width: float) -> np.ndarray:
    """[prev, cum] 与环形窗口 [start, start+width) (mod 1) 的交集长度；start 形状可广播到 prev。"""
    end = start + width
    m = _overlap(prev, cum, start, np.minimum(end, 1.0))
    wrap = end > 1.0
    if np.any(wrap):
        m = m + np.where(wrap, _overlap(prev, cum, 0.0, end - 1.0), 0.0)
    return m


def in_window(u: np.ndarray, start: np.ndarray, width: float) -> np.ndarray:
    return np.mod(u - start, 1.0) < width


class Psi_Reorganize:
    def __init__(self, psi: float = 0.5, bias_max: float = 0.0, entropy_topk: int = 8):
        if not 0.0 < psi <= 0.5:
            raise ValueError("psi 需在 (0, 0.5] 之间")
        self.psi = float(psi)
        self.bias_max = float(bias_max)
        self.entropy_topk = int(entropy_topk)

    def __repr__(self):
        return f"Psi_Reorganize(psi={self.psi}, bias_max={self.bias_max}, entropy_topk={self.entropy_topk})"

    # ------------------------------------------------------------------ 偏置
    def normalized_entropy(self, p: np.ndarray) -> float:
        """top-k 归一化熵 H_norm ∈ [0,1]（与原代码相同的 top-8 设定）。"""
        k = min(self.entropy_topk, len(p))
        if k <= 1:
            return 0.0
        top = np.sort(np.asarray(p, dtype=np.float64))[::-1][:k]
        top = top / top.sum()
        top = top[top > 0]
        return float(-(top * np.log(top)).sum() / np.log(k))

    def bias_strength(self, p: np.ndarray) -> float:
        if self.bias_max <= 0.0:
            return 0.0
        return self.bias_max * self.normalized_entropy(p)

    # ------------------------------------------------------------------ 窗口权重
    def _mass_weights(self, prev, cum, window, n_windows, offset):
        """每个 token 的重组权重（质量区间与目标窗口交集 / 自身质量 × M 之前的分子部分）。"""
        if n_windows == 2 and self.psi != 0.5:
            # 原始 psi 三段式：窗口 1 = 上方，窗口 0 = 镜像（下方）
            lo, hi = self.psi, 1.0 - self.psi
            up = (np.clip(cum, lo, 1.0) - np.clip(prev, lo, 1.0)) + (np.clip(cum, hi, 1.0) - np.clip(prev, hi, 1.0))
            down = (np.clip(cum, 0.0, hi) - np.clip(prev, 0.0, hi)) + (np.clip(cum, 0.0, lo) - np.clip(prev, 0.0, lo))
            return np.where(window == 1, up, down)
        width = 1.0 / n_windows
        start = np.mod(offset + window * width, 1.0)
        return n_windows * window_overlap(prev, cum, start, width)

    def reorganize(self, p: np.ndarray, u: np.ndarray, window, n_windows: int = 2, offset=0.0,
                   delta: float | None = None) -> np.ndarray:
        """
        p        : [K]     支撑集上的概率（和为 1）
        u        : [C, K]  C 个候选值各自的 token 位置（未翻转）；也可为 [K]
        window   : [C]     各候选值的窗口序号 w ∈ [0, M)
        offset   : [C]     各候选值的窗口偏移 r（M=2 时为 0）
        返回     : [C, K]  重组后的概率（每行和为 1）
        """
        p = np.asarray(p, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        squeeze = u.ndim == 1
        if squeeze:
            u = u[None, :]
        C = u.shape[0]
        window = np.broadcast_to(np.asarray(window, dtype=np.int64).reshape(-1), (C,)).reshape(C, 1)
        offset = np.broadcast_to(np.asarray(offset, dtype=np.float64).reshape(-1), (C,)).reshape(C, 1)
        width = 1.0 / n_windows
        if delta is None:
            delta = self.bias_strength(p)
        P = np.broadcast_to(p, u.shape)
        if delta > 0.0:
            green = in_window(u, np.mod(offset + window * width, 1.0), width)
            pb = P * np.where(green, np.exp(delta), 1.0)
            pb = pb / pb.sum(axis=-1, keepdims=True)
        else:
            pb = P
        order = np.argsort(u, axis=-1, kind="stable")
        pb_s = np.take_along_axis(pb, order, axis=-1)
        cum = np.cumsum(pb_s, axis=-1)
        cum[:, -1] = 1.0                       # 消除浮点累加误差
        prev = np.concatenate([np.zeros_like(cum[:, :1]), cum[:, :-1]], axis=-1)
        m = self._mass_weights(prev, cum, window, n_windows, offset)
        w_s = np.where(pb_s > 0, m / np.maximum(pb_s, 1e-300), 0.0)
        w = np.empty_like(w_s)
        np.put_along_axis(w, order, w_s, axis=-1)
        q = P * w                               # 以原始概率乘权重（偏置只用于确定切分点）
        q = q / q.sum(axis=-1, keepdims=True)
        return q[0] if squeeze else q

    def ratio_unbiased(self, p: np.ndarray, idx: int, U: np.ndarray, offsets: np.ndarray, n_windows: int) -> np.ndarray:
        """
        δ=0 时的快速白盒打分：U 为 [A, K] 个排列下的位置，返回 [A, M] 的 Q(x)/P'(x)。
        只需 x 之前的累计质量 F，无需对每个候选值重新排序。
        """
        px = float(p[idx])
        F = (U < U[:, idx:idx + 1]).astype(np.float64) @ p              # [A]
        prev = F[:, None]
        cum = np.minimum(F + px, 1.0)[:, None]
        w = np.arange(n_windows)[None, :]
        m = self._mass_weights(prev, cum, w, n_windows, offsets[:, None])
        return m / max(px, 1e-300)

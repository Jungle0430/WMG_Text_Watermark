"""
水印方案与采样参数的配置，以及白盒 / 黑盒两种模式的默认预设。

嵌入端与提取端必须使用完全相同的 WatermarkScheme（私钥、上下文窗口、符号位宽、psi、偏置强度），
前端从服务端 /info 读取默认值，请求时原样带回，保证两端一致。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Dict, List, Optional

from utils.message import symbol_sizes

WHITEBOX = "whitebox"
BLACKBOX = "blackbox"
MODES = (WHITEBOX, BLACKBOX)
MODE_LABELS = {WHITEBOX: "白盒提取", BLACKBOX: "黑盒提取"}

# 截断后参与重组的候选 token 数上限（top_k=0 时也会使用这个上限）。
# 温度 ≤1 时排在 256 名之后的 token 概率总和通常 <1e-3，对采样与提取都可忽略。
MAX_SUPPORT = 256


@dataclass
class WatermarkScheme:
    mode: str = BLACKBOX
    n_bits: int = 8
    private_key: str = "default_private_key"
    context_width: int = 1        # 用前 h 个生成 token 做哈希（黑盒取 1：一次编辑只影响约 2 个 token）
    symbol_bits: int = 8          # 每个符号的比特数；=1 且 window_bits=1 时退化为原始逐比特翻转方案
    window_bits: int = 1          # 每步质量窗口携带的比特数 b（M=2^b 个窗口；b=1 即原方案的上/下半区翻转）
    psi: float = 0.5              # Psi 重组的切分比例（仅 b=1 时生效；0.5 即“上半质量加倍、下半置零”）
    bias_max: float = 0.0         # 熵自适应反馈偏置的上限 δmax（0 = 无偏）
    entropy_topk: int = 8         # 计算归一化熵时使用的 top-k
    eps: float = 0.05             # 白盒似然平滑系数，抵抗数值误差
    repeat_ngram: int = 4         # 最近 r 个 token 组成的片段在前文出现过时该步不加水印（防止重复循环），两端同步跳过；0 关闭

    def __post_init__(self):
        self.validate()

    # ------------------------------------------------------------------
    def validate(self) -> "WatermarkScheme":
        if self.mode not in MODES:
            raise ValueError(f"未知模式 {self.mode!r}，可选 {MODES}")
        self.n_bits = int(self.n_bits)
        self.context_width = int(self.context_width)
        self.symbol_bits = int(self.symbol_bits)
        self.window_bits = int(self.window_bits)
        self.entropy_topk = int(self.entropy_topk)
        self.psi = float(self.psi)
        self.bias_max = float(self.bias_max)
        self.eps = float(self.eps)
        self.repeat_ngram = int(self.repeat_ngram)
        if not 0 <= self.repeat_ngram <= 16:
            raise ValueError("重复片段长度 r 需在 0~16 之间")
        if not 1 <= self.n_bits <= 256:
            raise ValueError("水印比特数需在 1~256 之间")
        if not 0 <= self.context_width <= 16:
            raise ValueError("上下文窗口需在 0~16 之间")
        if not 1 <= self.symbol_bits <= 16:
            raise ValueError("符号位宽需在 1~16 之间")
        if not 1 <= self.window_bits <= 4:
            raise ValueError("窗口比特数需在 1~4 之间")
        if not 0.0 < self.psi <= 0.5:
            raise ValueError("psi 需在 (0, 0.5] 之间")
        if not 0.0 <= self.bias_max <= 20.0:
            raise ValueError("偏置强度需在 0~20 之间")
        if not 0.0 < self.eps < 1.0:
            raise ValueError("eps 需在 (0, 1) 之间")
        if not self.private_key:
            raise ValueError("私钥不能为空")
        return self

    @property
    def sizes(self) -> List[int]:
        return symbol_sizes(self.n_bits, self.symbol_bits)

    @property
    def n_symbols(self) -> int:
        return len(self.sizes)

    def layout(self) -> List[Dict[str, int]]:
        """每个符号的 (位宽 s, 窗口比特 b, 窗口数 M, 排列数 A)，满足 2^s = A·M。"""
        out = []
        for s in self.sizes:
            b = min(self.window_bits, s)
            out.append({"size": s, "window_bits": b, "n_windows": 2 ** b, "n_orders": 2 ** (s - b)})
        return out

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]], base: Optional["WatermarkScheme"] = None) -> "WatermarkScheme":
        """用 d 中的字段覆盖 base（缺省为该模式的预设），忽略未知字段与 None。"""
        d = dict(d or {})
        mode = d.get("mode") or (base.mode if base else BLACKBOX)
        base = base or default_scheme(mode)
        allowed = {f.name for f in fields(cls)}
        upd = {k: v for k, v in d.items() if k in allowed and v is not None and v != ""}
        return replace(base, **upd).validate()


@dataclass
class SamplingConfig:
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 50
    presence_penalty: float = 0.0  # 加性存在惩罚，作用于已生成 token；出现循环重复时可调到 0.5~1.5
    max_new_tokens: int = 200
    min_new_tokens: int = 200      # = max_new_tokens 时强制生成满长度（屏蔽结束符）

    def __post_init__(self):
        self.validate()

    def validate(self) -> "SamplingConfig":
        self.temperature = float(self.temperature)
        self.top_p = float(self.top_p)
        self.top_k = int(self.top_k)
        self.presence_penalty = float(self.presence_penalty)
        self.max_new_tokens = int(self.max_new_tokens)
        self.min_new_tokens = int(self.min_new_tokens)
        if not 0.05 <= self.temperature <= 3.0:
            raise ValueError("采样温度需在 0.05~3.0 之间")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p 需在 (0, 1] 之间")
        if not 0 <= self.top_k <= MAX_SUPPORT:
            raise ValueError(f"top_k 需在 0~{MAX_SUPPORT} 之间（0 表示使用上限 {MAX_SUPPORT}）")
        if not 0.0 <= self.presence_penalty <= 2.0:
            raise ValueError("存在惩罚需在 0~2 之间")
        if not 1 <= self.max_new_tokens <= 4096:
            raise ValueError("生成长度需在 1~4096 之间")
        self.min_new_tokens = max(0, min(self.min_new_tokens, self.max_new_tokens))
        return self

    @property
    def effective_top_k(self) -> int:
        return MAX_SUPPORT if self.top_k <= 0 else min(self.top_k, MAX_SUPPORT)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]], base: Optional["SamplingConfig"] = None) -> "SamplingConfig":
        d = dict(d or {})
        base = base or SamplingConfig()
        allowed = {f.name for f in fields(cls)}
        upd = {k: v for k, v in d.items() if k in allowed and v is not None and v != ""}
        return replace(base, **upd).validate()


# ---------------------------------------------------------------------- 预设
# 白盒：32 bit / 200 token。无偏（bias_max=0），2 个 16 bit 符号 × 8 个质量窗口；
#       提取时重算模型分布做似然比解码。仿真（平均熵≈0.5 nat）中 32 bit 全对率 100%，对 logits 数值误差不敏感。
# 黑盒：8 bit / 200 token。上下文窗口 1、16 个窗口 + 熵自适应偏置 δmax=7，提取只需私钥与文本。
#       仿真（300 条）中 8 bit 全对率：无攻击 98.7%，5% 增删改 98.0%，10% 96.7%，20% 92.7%（代价：困惑度约升高 30%）。
_PRESETS: Dict[str, WatermarkScheme] = {}


def _init_presets():
    _PRESETS[WHITEBOX] = WatermarkScheme(mode=WHITEBOX, n_bits=32, context_width=4, symbol_bits=16, window_bits=3,
                                         psi=0.5, bias_max=0.0, entropy_topk=8, eps=0.05, repeat_ngram=4)
    _PRESETS[BLACKBOX] = WatermarkScheme(mode=BLACKBOX, n_bits=8, context_width=1, symbol_bits=8, window_bits=4,
                                         psi=0.5, bias_max=7.0, entropy_topk=8, eps=0.05, repeat_ngram=4)


_init_presets()

# 推荐容量（200 token 时）：超出后前端给出提示但仍允许实验
RECOMMENDED_BITS = {WHITEBOX: 32, BLACKBOX: 8}
BIT_CHOICES = [4, 8, 12, 16, 24, 32, 40, 48, 64]


def default_scheme(mode: str) -> WatermarkScheme:
    if mode not in _PRESETS:
        raise ValueError(f"未知模式 {mode!r}")
    return replace(_PRESETS[mode])


def recommended_bits(mode: str, n_tokens: int = 200) -> int:
    """按 token 数线性折算推荐容量（取 4 的倍数）。"""
    base = RECOMMENDED_BITS.get(mode, 8)
    est = base * max(n_tokens, 1) / 200.0
    return max(4, int(math.floor(est / 4.0)) * 4)

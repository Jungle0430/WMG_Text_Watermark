"""水印信息（比特串）相关的工具函数。"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

_ALLOWED_SEPARATORS = re.compile(r"[\s_,，\-]+")


@dataclass
class MessageCheck:
    ok: bool                 # 是否可以直接用于嵌入
    bits: str                # 规范化（必要时补 0）后的比特串；ok=False 时为空
    level: str               # "ok" | "info" | "error"
    note: str                # 给前端显示的说明


def normalize_bits(text: Optional[str]) -> str:
    """去掉空格、下划线、逗号等分隔符。"""
    return _ALLOWED_SEPARATORS.sub("", text or "")


def check_message(text: Optional[str], n_bits: int) -> MessageCheck:
    """
    校验用户输入的水印信息：
      * 只能包含 0/1；
      * 长度超过所选比特数 -> 报错提示（不做静默截断，避免嵌入的不是用户以为的信息）；
      * 长度不足 -> 末尾自动补 0。
    """
    bits = normalize_bits(text)
    if n_bits <= 0:
        return MessageCheck(False, "", "error", "水印比特数必须为正整数")
    if bits and not set(bits) <= {"0", "1"}:
        bad = sorted(set(bits) - {"0", "1"})
        return MessageCheck(False, "", "error", f"水印信息只能包含 0 和 1，发现非法字符：{''.join(bad)[:10]}")
    if len(bits) > n_bits:
        return MessageCheck(False, "", "error",
                            f"水印信息过长：输入 {len(bits)} 位，超过当前容量 {n_bits} 位，请删减 {len(bits) - n_bits} 位或调大比特数")
    if len(bits) < n_bits:
        padded = bits + "0" * (n_bits - len(bits))
        return MessageCheck(True, padded, "info", f"输入 {len(bits)} 位，已在末尾自动补 {n_bits - len(bits)} 个 0")
    return MessageCheck(True, bits, "ok", f"{n_bits} 位，长度正确")


def random_message(n_bits: int, rng: Optional[random.Random] = None) -> str:
    rng = rng or random.SystemRandom()
    return "".join(rng.choice("01") for _ in range(n_bits))


def symbol_sizes(n_bits: int, symbol_bits: int) -> List[int]:
    """把 n_bits 切成若干个符号，每个符号至多 symbol_bits 位（最后一个可能更短）。"""
    symbol_bits = max(1, int(symbol_bits))
    sizes = [symbol_bits] * (n_bits // symbol_bits)
    if n_bits % symbol_bits:
        sizes.append(n_bits % symbol_bits)
    return sizes


def bits_to_symbols(bits: str, sizes: Sequence[int]) -> List[int]:
    out, pos = [], 0
    for s in sizes:
        out.append(int(bits[pos:pos + s], 2))
        pos += s
    return out


def symbols_to_bits(values: Sequence[int], sizes: Sequence[int]) -> str:
    return "".join(format(int(v), f"0{s}b") for v, s in zip(values, sizes))


def bit_accuracy(a: str, b: str) -> Optional[float]:
    a, b = normalize_bits(a), normalize_bits(b)
    if not a or not b or len(a) != len(b):
        return None
    return sum(x == y for x, y in zip(a, b)) / len(a)


def bits_to_hex(bits: str) -> str:
    bits = normalize_bits(bits)
    if not bits:
        return ""
    width = (len(bits) + 3) // 4
    return "0x" + format(int(bits, 2), f"0{width}X")


def group_bits(bits: str, group: int = 8) -> str:
    """每 group 位加一个空格，便于阅读。"""
    return " ".join(bits[i:i + group] for i in range(0, len(bits), group))

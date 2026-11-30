"""前端两个页面共用的 HTML 渲染函数（只拼字符串，不依赖 gradio）。"""
from __future__ import annotations

import html
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from utils.message import bits_to_hex, check_message, normalize_bits

MODE_TEXT = {"whitebox": "白盒", "blackbox": "黑盒"}


def esc(x) -> str:
    return html.escape(str(x))


# ---------------------------------------------------------------------------- 页头
def header_html(title: str, subtitle: str, info: Optional[Dict]) -> str:
    if info:
        be = info.get("backend", {})
        rows = [("生成模型", info.get("model_name", "?")), ("推理后端", be.get("backend", "?")),
                ("设备 / 精度", f"{be.get('device', '?')} / {be.get('dtype', '?')}"),
                ("词表大小", f"{info.get('vocab_size', '?'):,}" if isinstance(info.get("vocab_size"), int) else "?")]
    else:
        rows = [("服务端", "未连接，请先启动 server.py")]
    dl = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in rows)
    return (f'<div id="wm-header"><div><h1>{esc(title)}</h1><p class="wm-sub">{esc(subtitle)}</p></div>'
            f"<dl>{dl}</dl></div>")


# ---------------------------------------------------------------------------- 水印信息校验
def message_status_html(text: Optional[str], n_bits: int) -> str:
    chk = check_message(text, int(n_bits))
    if chk.level == "ok":
        body = f'<span class="ok">✓ {esc(chk.note)}</span>'
    elif chk.level == "info":
        body = f'<span class="info">{esc(chk.note)}</span>'
    else:
        body = f'<span class="error">✗ {esc(chk.note)}</span>'
    return f'<div class="wm-msg-status">{body}</div>'


def capacity_hint(mode: str, n_bits: int, recommended: int) -> str:
    if n_bits > recommended:
        return (f"当前 {n_bits} bit 超过{MODE_TEXT.get(mode, mode)}模式在 200 token 下的推荐容量 {recommended} bit，"
                f"提取正确率会下降，可加长生成长度")
    return ""


# ---------------------------------------------------------------------------- 结果面板
def params_html(items: Sequence[Tuple[str, object]]) -> str:
    cells = "".join(f"<div><span>{esc(k)}</span><b>{esc(v)}</b></div>" for k, v in items)
    return f'<div class="wm-params">{cells}</div>'


def _cells(bits: str, start: int, end: int, ref: Optional[str]) -> str:
    cells = []
    for i in range(start, min(end, len(bits))):
        b = bits[i]
        cls = "b1" if b == "1" else "b0"
        title = f"第 {i + 1} 位"
        if ref is not None and i < len(ref) and ref[i] != b:
            cls = "miss"
            title += f"：应为 {ref[i]}"
        cells.append(f'<i class="wm-bit {cls}" title="{title}">{b}</i>')
    return "".join(cells)


def ribbon_html(rows: Sequence[Tuple[str, str, Optional[str]]], group: int = 8) -> str:
    """
    rows: (行标签, 比特串, 参照比特串或 None)。按字节分组，各行的同一字节上下对齐、一起换行；
    参照存在时不一致的位用琥珀色虚线标出。
    """
    rows = [(label, normalize_bits(bits), ref) for label, bits, ref in rows if normalize_bits(bits)]
    if not rows:
        return ""
    n = max(len(bits) for _, bits, _ in rows)
    labels = "".join(f"<span>{esc(label)}</span>" for label, _, _ in rows)
    blocks = []
    for g in range(0, n, group):
        lines = "".join(f'<div class="wm-line">{_cells(bits, g, g + group, ref)}</div>' for _, bits, ref in rows)
        blocks.append(f'<div class="wm-byte" title="第 {g + 1}–{min(g + group, n)} 位">{lines}</div>')
    hexes = "".join(f"<span>{esc(label)} {esc(bits_to_hex(bits))}</span>" for label, bits, _ in rows)
    return (f'<div class="wm-ribbon"><div class="wm-labels">{labels}</div>'
            f'<div class="wm-bytes">{"".join(blocks)}</div></div><div class="wm-hex">{hexes}</div>')


def accuracy_html(det: Dict) -> str:
    acc = det.get("bit_accuracy")
    if acc is None:
        return ""
    n = det.get("n_bits", 0)
    wrong = len(det.get("mismatch_positions", []))
    if wrong == 0:
        return f'<div class="wm-acc">比特准确率 <b>100%</b>（{n}/{n} 位一致）</div>'
    pos = "、".join(str(i + 1) for i in det.get("mismatch_positions", [])[:12])
    more = " 等" if wrong > 12 else ""
    return (f'<div class="wm-acc">比特准确率 <b>{acc * 100:.1f}%</b>'
            f'（<span class="bad">{wrong} 位不一致：第 {pos} 位{more}</span>）</div>')


def verdict_html(det: Dict) -> str:
    p = float(det.get("p_value", 1.0))
    if det.get("detected"):
        seal = '<div class="wm-seal" title="p 值低于显著性水平">检测到<br>水印</div>'
    elif p < 0.05:
        seal = '<div class="wm-seal weak" title="有一定证据，但未达到显著性水平">疑似<br>水印</div>'
    else:
        seal = '<div class="wm-seal off">未检出<br>水印</div>'
    stats: List[Tuple[str, str]] = [("p 值", det.get("p_value_str", "?"))]
    if det.get("mode") == "whitebox":
        stats += [("对数似然比", f"{det.get('llr', 0):.1f}"),
                  ("最低符号置信度", f"{det.get('min_confidence', 0) * 100:.2f}%"),
                  ("参与打分 / 信息量大的 token", f"{det.get('n_scored', 0)} / {det.get('n_informative', 0)}")]
        if det.get("n_missing"):
            stats.append(("未能复现的 token", str(det["n_missing"])))
    else:
        stats += [("z 分数", f"{det.get('z_score', 0):.2f}"),
                  ("目标区间命中率", f"{det.get('hit_rate', 0) * 100:.1f}%"),
                  ("参与打分的 token", str(det.get("n_scored", 0)))]
    stats.append(("提取耗时", f"{det.get('elapsed', 0):.2f} s"))
    st = "".join(f"<span>{esc(k)}</span><b>{esc(v)}</b>" for k, v in stats)
    return f'<div class="wm-verdict">{seal}<div class="wm-stats">{st}</div></div>'


def symbols_table_html(det: Dict) -> str:
    syms = det.get("symbols") or []
    if not syms:
        return ""
    wb = det.get("mode") == "whitebox"
    head = ("<tr><th>符号</th><th>比特</th><th>token 数</th>"
            + ("<th>对数似然比</th><th>与次优差距</th><th>置信度</th>" if wb else
               "<th>命中 / 期望</th><th>z 分数</th><th>领先次优</th>")
            + "<th>p 值</th></tr>")
    rows = []
    for s in syms:
        if wb:
            extra = f"<td>{s['llr']:.1f}</td><td>{s['margin']:.1f}</td><td>{s['confidence'] * 100:.2f}%</td>"
        else:
            extra = f"<td>{s['score']} / {s['expected_null']}</td><td>{s['z']:.2f}</td><td>{s['margin']}</td>"
        rows.append(f"<tr><td>{s['index'] + 1}</td><td class='mono'>{esc(s['bits'])}</td>"
                    f"<td>{s['n_tokens']}</td>{extra}<td>{esc(s['p_value_str'])}</td></tr>")
    return f'<h3>各符号明细</h3><table class="wm-table">{head}{"".join(rows)}</table>'


def notes_html(notes: Iterable[str]) -> str:
    notes = [n for n in notes if n]
    if not notes:
        return ""
    return '<ul class="wm-notes">' + "".join(f"<li>{esc(n)}</li>" for n in notes) + "</ul>"


def wrap(inner: str) -> str:
    return f'<div class="wm-result">{inner}</div>'


def empty_html(text: str) -> str:
    return wrap(f'<div class="wm-empty">{esc(text)}</div>')


def error_html(text: str) -> str:
    return wrap(f'<div class="wm-error">{esc(text)}</div>')

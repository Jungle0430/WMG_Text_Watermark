"""
水印提取端前端（Gradio），含轻度增删改攻击模拟。

    python detect.py --server http://127.0.0.1:8509      # 浏览器访问 http://127.0.0.1:8517/
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, Optional

import gradio as gr
import requests

from theme import CSS, DisreoTheme
from utils.message import check_message
from utils.scheme import BIT_CHOICES, BLACKBOX, WHITEBOX, SamplingConfig, default_scheme, recommended_bits
from utils.ui import (accuracy_html, capacity_hint, empty_html, error_html, header_html, message_status_html,
                      notes_html, params_html, ribbon_html, symbols_table_html, verdict_html, wrap)

SERVER = "http://127.0.0.1:8509"
INFO: Dict = {}
MODE_CHOICES = [("黑盒提取（仅需文本与私钥）", BLACKBOX), ("白盒提取（需原始水印文本与原始模型）", WHITEBOX)]
ATTACK_CHOICES = [("混合增删改", "mixed"), ("随机插入", "insert"), ("随机删除", "delete"), ("随机替换", "substitute")]
ADV_FIELDS = ["private_key", "context_width", "symbol_bits", "window_bits", "bias_max", "psi", "repeat_ngram"]
EMPTY_TIP = "粘贴待检测文本后点击“提取水印”。黑盒模式只需文本；白盒模式还需要生成时的原始提问。"


def fetch_info(timeout: float = 5.0) -> Optional[Dict]:
    try:
        r = requests.get(f"{SERVER}/info", timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def mode_scheme(mode: str) -> Dict:
    if INFO.get("modes", {}).get(mode):
        return INFO["modes"][mode]["scheme"]
    return default_scheme(mode).to_dict()


def mode_bits(mode: str) -> int:
    if INFO.get("modes", {}).get(mode):
        return int(INFO["modes"][mode]["recommended_bits"])
    return recommended_bits(mode)


def adv_values(mode: str):
    s = mode_scheme(mode)
    return [s[k] for k in ADV_FIELDS]


# ============================================================================ 事件
def on_load():
    global INFO
    INFO = fetch_info() or {}
    samp = INFO.get("sampling_defaults") or SamplingConfig().to_dict()
    mode = BLACKBOX
    head = header_html("大语言模型多比特水印提取",
                       "从文本中提取多比特水印；黑盒模式只需私钥，白盒模式用原始模型重算分布做似然比解码",
                       INFO or None)
    return [head, mode, mode_bits(mode), gr.update(visible=False),
            samp["temperature"], samp["top_p"], samp["top_k"], samp["presence_penalty"], samp["max_new_tokens"],
            samp["min_new_tokens"] >= samp["max_new_tokens"], *adv_values(mode)]


def on_mode(mode):
    return [mode_bits(mode), gr.update(visible=mode == WHITEBOX), *adv_values(mode)]


def on_reference(ref, n_bits):
    if not ref:
        return ""
    return message_status_html(ref, n_bits)


def on_bits(n_bits, ref, mode):
    hint = capacity_hint(mode, int(n_bits), mode_bits(mode))
    status = message_status_html(ref, n_bits) if ref else ""
    if hint:
        status += f"<div class='wm-msg-status'><span class='info'>{hint}</span></div>"
    return status


def apply_attack(text, original, kind, ratio_pct, seed):
    if not text or not text.strip():
        raise gr.Error("请先输入待检测文本")
    base = original or text
    payload = {"text": base, "kind": kind, "ratio": float(ratio_pct) / 100.0,
               "seed": None if seed in (None, -1) else int(seed)}
    try:
        r = requests.post(f"{SERVER}/attack", json=payload, timeout=30)
        d = r.json()
    except Exception as e:
        raise gr.Error(f"无法连接服务端：{e}")
    if "error" in d:
        raise gr.Error(d["error"])
    st = d["stats"]
    msg = (f"<div class='wm-msg-status'><span class='info'>已对原文施加{d['kind_label']}：插入 {st['insert']}、"
           f"删除 {st['delete']}、替换 {st['substitute']}，共 {st['total']} 处"
           f"（原文 {d['n_tokens_before']} 个 token，攻击后 {d['n_tokens_after']} 个）。点“恢复原文”可撤销。</span></div>")
    return d["text"], base, msg


def undo_attack(text, original):
    if original:
        return original, None, "<div class='wm-msg-status'><span class='ok'>已恢复原文</span></div>"
    return text, None, ""


def on_text_input(_text):
    # 用户手动改动文本后，以当前文本作为新的“原文”
    return None, ""


def render_result(d: Dict, attacked: bool) -> str:
    samp = d.get("sampling") or {}
    wb = d.get("mode") == WHITEBOX
    items = [
        ("提取模式", "白盒" if wb else "黑盒"),
        ("水印比特数", f"{d.get('n_bits')} bit"),
        ("文本 token 数", d.get("n_tokens")),
        ("参与打分 token", d.get("n_scored")),
        ("文本状态", "已施加攻击" if attacked else "未施加模拟攻击"),
    ]
    if wb:
        items += [("采样温度", samp.get("temperature")), ("top-p / top-k", f"{samp.get('top_p')} / {samp.get('top_k') or 256}")]
    rows = [("提取", d.get("bits", ""), d.get("reference"))]
    if d.get("reference"):
        rows = [("参考", d["reference"], None)] + rows
    body = ("<h3>提取参数</h3>" + params_html(items)
            + "<h3>提取到的水印信息</h3>" + ribbon_html(rows) + accuracy_html(d)
            + verdict_html(d) + notes_html(d.get("notes", [])) + symbols_table_html(d))
    return wrap(body)


def extract(text, original, mode, n_bits, reference, query, use_record, temperature, top_p, top_k, presence,
            max_new, force, key, ctx, sym, win, bias, psi, rep_ngram):
    if not text or not text.strip():
        raise gr.Error("请先输入待检测文本")
    n_bits = int(n_bits)
    if reference:
        chk = check_message(reference, n_bits)
        if not chk.ok:
            gr.Warning(f"参考水印：{chk.note}")
            reference = None
    max_new = int(max_new or 200)
    payload = {
        "text": text, "mode": mode, "watermark_len": n_bits, "reference": reference or None,
        "query": query or None, "use_record": bool(use_record),
        "sampling": {"temperature": temperature, "top_p": top_p, "top_k": int(top_k), "presence_penalty": presence,
                     "max_new_tokens": max_new, "min_new_tokens": max_new if force else 0},
        "scheme": {"private_key": key, "context_width": int(ctx), "symbol_bits": int(sym), "window_bits": int(win),
                   "bias_max": bias, "psi": psi, "repeat_ngram": int(rep_ngram)},
    }
    try:
        r = requests.post(f"{SERVER}/detect_chat", json=payload, timeout=(10, 600))
        d = r.json()
    except Exception as e:
        return error_html(f"无法连接服务端 {SERVER}：{e}")
    if "error" in d:
        return error_html(d["error"])
    return render_result(d, attacked=original is not None)


# ============================================================================ 界面
def build_ui():
    with gr.Blocks(theme=DisreoTheme(), css=CSS, title="多比特水印提取") as demo:
        header = gr.HTML(header_html("大语言模型多比特水印提取", "正在连接服务端……", None))
        original = gr.State(None)
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=300, elem_classes="wm-rail"):
                mode = gr.Radio(MODE_CHOICES, value=BLACKBOX, label="提取模式")
                n_bits = gr.Dropdown(BIT_CHOICES, value=8, label="水印比特数（与嵌入时一致）")
                reference = gr.Textbox(label="参考水印（可选，填写后计算比特准确率）", elem_id="wm-reference", max_lines=2)
                ref_status = gr.HTML("", padding=False)
                with gr.Group(visible=False) as wb_group:
                    query = gr.Textbox(label="原始提问（白盒提取用于复现生成分布）", lines=2)
                    use_record = gr.Checkbox(value=True, label="文本与服务端生成记录完全一致时，自动使用当时的提问与采样参数")
                    temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="生成时的采样温度")
                    top_p = gr.Slider(0.5, 1.0, value=0.95, step=0.01, label="生成时的 top-p")
                    top_k = gr.Slider(0, 256, value=50, step=1, label="生成时的 top-k（0 表示上限 256）")
                    presence = gr.Slider(0.0, 2.0, value=0.0, step=0.1, label="生成时的存在惩罚")
                    with gr.Row():
                        max_new = gr.Number(value=200, label="生成长度", precision=0)
                        force = gr.Checkbox(value=True, label="生成时强制满长度")
                with gr.Accordion("高级水印参数（须与嵌入端一致）", open=False):
                    key = gr.Textbox(label="私钥", type="password")
                    ctx = gr.Slider(0, 8, step=1, label="上下文窗口 h")
                    sym = gr.Slider(1, 16, step=1, label="符号位宽 s")
                    win = gr.Slider(1, 4, step=1, label="窗口比特 b")
                    bias = gr.Slider(0.0, 12.0, step=0.5, label="反馈偏置上限 δmax")
                    psi = gr.Slider(0.05, 0.5, step=0.05, label="ψ（仅 b=1 时生效）")
                    rep_ngram = gr.Slider(0, 8, step=1, label="重复片段长度 r（0 关闭）")
                    reset_adv = gr.Button("恢复该模式的默认值", size="sm")
            with gr.Column(scale=3, min_width=360):
                text = gr.Textbox(label="待检测文本", lines=12, max_lines=30, placeholder="粘贴由嵌入端生成的水印文本",
                                  elem_id="wm-text")
                with gr.Accordion("攻击模拟：对文本做随机增删改，检验黑盒水印的鲁棒性", open=False):
                    with gr.Row():
                        kind = gr.Radio(ATTACK_CHOICES, value="mixed", label="攻击类型", scale=3)
                        ratio = gr.Slider(0, 30, value=5, step=1, label="编辑比例（% token）", scale=2)
                    with gr.Row():
                        att_seed = gr.Number(value=-1, label="随机种子（-1 为随机）", precision=0, scale=1)
                        att_btn = gr.Button("对原文施加攻击", scale=1)
                        undo_btn = gr.Button("恢复原文", scale=1)
                    att_status = gr.HTML("", padding=False)
                ext_btn = gr.Button("提取水印", variant="primary")
                result = gr.HTML(empty_html(EMPTY_TIP))

        adv = [key, ctx, sym, win, bias, psi, rep_ngram]
        demo.load(on_load, outputs=[header, mode, n_bits, wb_group, temperature, top_p, top_k, presence, max_new,
                                    force, *adv])
        mode.input(on_mode, inputs=[mode], outputs=[n_bits, wb_group, *adv])
        n_bits.change(on_bits, inputs=[n_bits, reference, mode], outputs=[ref_status])
        reference.input(on_reference, inputs=[reference, n_bits], outputs=[ref_status])
        reset_adv.click(lambda m: adv_values(m), inputs=[mode], outputs=adv)
        text.input(on_text_input, inputs=[text], outputs=[original, att_status])
        att_btn.click(apply_attack, inputs=[text, original, kind, ratio, att_seed], outputs=[text, original, att_status])
        undo_btn.click(undo_attack, inputs=[text, original], outputs=[text, original, att_status])
        ext_btn.click(extract, inputs=[text, original, mode, n_bits, reference, query, use_record, temperature, top_p,
                                       top_k, presence, max_new, force, *adv],
                      outputs=[result], show_progress="minimal")
    return demo


def run_cli(args):
    while True:
        text = input("\n请输入待检测的文本（回车退出）：").strip()
        if not text:
            break
        payload = {"text": text, "mode": args.wm_mode, "watermark_len": args.bits}
        try:
            d = requests.post(f"{SERVER}/detect_chat", json=payload, timeout=600).json()
        except requests.RequestException as e:
            print("✗", e)
            continue
        if "error" in d:
            print("✗", d["error"])
        else:
            print(f"提取结果 {d['bits']}  p={d['p_value_str']}  {'检测到水印' if d['detected'] else '未检出水印'}")


def argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="gradio", choices=["gradio", "cli"], help="界面模式")
    parser.add_argument("--server", default=None, type=str, help="服务端地址，如 http://127.0.0.1:8509")
    parser.add_argument("--server_url", default=None, type=str, help="（兼容旧参数）完整的 detect_chat 地址")
    parser.add_argument("--wm_mode", default=BLACKBOX, choices=[BLACKBOX, WHITEBOX], help="命令行模式下的提取模式")
    parser.add_argument("--bits", default=8, type=int, help="命令行模式下的水印比特数")
    parser.add_argument("--concurrency_count", default=5, type=int)
    parser.add_argument("--host", default="127.0.0.1", type=str)
    parser.add_argument("--port", default=8517, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = argument_parser()
    if args.server:
        SERVER = args.server.rstrip("/")
    elif args.server_url:
        SERVER = args.server_url.rsplit("/", 1)[0]
    if args.mode == "gradio":
        build_ui().queue(default_concurrency_limit=args.concurrency_count).launch(
            server_name=args.host, server_port=args.port, max_threads=max(40, args.concurrency_count), share=False)
    else:
        run_cli(args)

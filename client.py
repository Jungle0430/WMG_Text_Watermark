"""
水印嵌入端前端（Gradio）。

    python client.py --server http://127.0.0.1:8509      # 浏览器访问 http://127.0.0.1:8510/
    python client.py --mode cli                          # 命令行模式
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, Optional

import gradio as gr
import requests

from theme import CSS, DisreoTheme
from utils.message import check_message, random_message
from utils.scheme import BIT_CHOICES, BLACKBOX, WHITEBOX, SamplingConfig, default_scheme, recommended_bits
from utils.ui import (accuracy_html, capacity_hint, empty_html, error_html, header_html, message_status_html,
                      notes_html, params_html, ribbon_html, symbols_table_html, verdict_html, wrap)

SERVER = "http://127.0.0.1:8509"
INFO: Dict = {}
MODE_CHOICES = [("黑盒提取（8 bit，抗轻度增删改）", BLACKBOX), ("白盒提取（32 bit，需原文与模型）", WHITEBOX)]
EXAMPLES = ["请介绍一下长城。", "写一段关于春天的短文。", "如何提高学习效率？", "简单介绍一下汉服。",
            "介绍一下大语言模型的水印技术。", "Write a short poem about the sea."]
ADV_FIELDS = ["private_key", "context_width", "symbol_bits", "window_bits", "bias_max", "psi", "repeat_ngram"]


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
    bits = mode_bits(mode)
    msg = random_message(bits)
    title = header_html("大语言模型多比特水印嵌入",
                        "基于分布重组（Disreo）的多比特文本水印：生成时嵌入比特信息，生成后立即按检测端方式自检",
                        INFO or None)
    return [title, mode, bits, msg, message_status_html(msg, bits), "",
            samp["temperature"], samp["top_p"], samp["top_k"], samp["presence_penalty"], samp["max_new_tokens"],
            samp["min_new_tokens"] >= samp["max_new_tokens"], -1, *adv_values(mode)]


def on_mode(mode):
    bits = mode_bits(mode)
    msg = random_message(bits)
    return [bits, msg, message_status_html(msg, bits), "", *adv_values(mode)]


def on_bits(n_bits, message, mode):
    n_bits = int(n_bits)
    hint = capacity_hint(mode, n_bits, mode_bits(mode))
    return message_status_html(message, n_bits), (f"<div class='wm-msg-status'><span class='info'>{hint}</span></div>"
                                                   if hint else "")


def on_dice(n_bits):
    msg = random_message(int(n_bits))
    return msg, message_status_html(msg, n_bits)


def on_reset_adv(mode):
    return adv_values(mode)


def render_final(d: Dict) -> str:
    det = d.get("detect") or {}
    samp = d.get("sampling") or {}
    sch = d.get("scheme") or {}
    stats = d.get("stats") or {}
    items = [
        ("生成模型", d.get("model_name", "?")),
        ("水印模式", "白盒" if sch.get("mode") == WHITEBOX else "黑盒"),
        ("嵌入比特数", f"{sch.get('n_bits')} bit"),
        ("采样温度", samp.get("temperature")),
        ("top-p / top-k", f"{samp.get('top_p')} / {samp.get('top_k') or 256}"),
        ("存在惩罚", samp.get("presence_penalty")),
        ("生成 token 数", f"{d.get('n_tokens')} / {samp.get('max_new_tokens')}"),
        ("生成耗时", f"{d.get('gen_time', 0):.2f} s"),
        ("生成速度", f"{d.get('tokens_per_s', 0):.1f} token/s"),
        ("平均熵", f"{stats.get('mean_entropy', 0):.3f} nat"),
        ("随机种子", d.get("seed")),
        ("符号 × 窗口", f"{sch.get('symbol_bits')} bit × {2 ** int(sch.get('window_bits', 1))}"),
    ]
    notes = []
    if d.get("stopped"):
        notes.append("生成被手动停止，文本短于设定长度，提取可靠性会下降。")
    if not d.get("retokenize_consistent", True):
        notes.append(f"文本重新分词后为 {d.get('n_tokens_retokenized')} 个 token，与生成时的 token 序列存在局部差异；"
                     "提取按重新分词后的序列进行，只影响差异附近的少数 token。")
    notes += det.get("notes", [])
    body = (
        "<h3>本次生成参数</h3>" + params_html(items)
        + "<h3>嵌入与提取对照（提取方式与检测端相同：仅依据输出文本）</h3>"
        + ribbon_html([("嵌入", d.get("watermark_embed", ""), None),
                       ("提取", det.get("bits", ""), d.get("watermark_embed"))])
        + accuracy_html(det) + verdict_html(det) + notes_html(notes) + symbols_table_html(det)
    )
    return wrap(body)


def generate(query, mode, n_bits, message, temperature, top_p, top_k, presence, max_new, force, seed,
             key, ctx, sym, win, bias, psi, rep_ngram, request: gr.Request):
    n_bits = int(n_bits)
    if not query or not query.strip():
        raise gr.Error("请先输入提问")
    chk = check_message(message, n_bits)
    if not chk.ok:
        gr.Warning(chk.note)
        yield gr.update(), gr.update(), gr.update(), message_status_html(message, n_bits)
        return
    if chk.level == "info":
        gr.Info(chk.note)
    max_new = int(max_new or 200)
    payload = {
        "query": query, "mode": mode, "watermark": chk.bits, "watermark_len": n_bits,
        "userId": getattr(request, "session_hash", None) or "anonymous", "gradio": True,
        "seed": None if seed in (None, -1) else int(seed),
        "sampling": {"temperature": temperature, "top_p": top_p, "top_k": int(top_k),
                     "presence_penalty": presence, "max_new_tokens": max_new,
                     "min_new_tokens": max_new if force else 0},
        "scheme": {"private_key": key, "context_width": int(ctx), "symbol_bits": int(sym), "window_bits": int(win),
                   "bias_max": bias, "psi": psi, "repeat_ngram": int(rep_ngram)},
    }
    status = message_status_html(chk.bits, n_bits)
    yield "", empty_html("正在生成……"), chk.bits, status
    try:
        with requests.post(f"{SERVER}/generate_chat", json=payload, stream=True, timeout=(10, 1800)) as r:
            r.raise_for_status()
            for raw in r.iter_lines(chunk_size=8192, decode_unicode=False, delimiter=b"\0"):
                if not raw:
                    continue
                d = json.loads(raw.decode("utf-8"))
                kind = d.get("type")
                if kind == "delta":
                    yield d["text"], empty_html(f"正在生成……已生成 {d.get('n_tokens', 0)} 个 token"), gr.update(), gr.update()
                elif kind == "final":
                    yield d["text"], render_final(d), gr.update(), gr.update()
                elif kind == "error":
                    yield gr.update(), error_html(d.get("error", "未知错误")), gr.update(), gr.update()
    except requests.RequestException as e:
        yield gr.update(), error_html(f"无法连接服务端 {SERVER}：{e}"), gr.update(), gr.update()


def stop(request: gr.Request):
    try:
        requests.post(f"{SERVER}/stop", json={"userId": getattr(request, "session_hash", None) or "anonymous"},
                      timeout=5)
    except requests.RequestException:
        pass


def clear():
    return "", "", empty_html("生成完成后，这里会显示本次的参数、嵌入与提取的比特对照以及检测结论。")


# ============================================================================ 界面
def build_ui():
    with gr.Blocks(theme=DisreoTheme(), css=CSS, title="多比特水印嵌入") as demo:
        header = gr.HTML(header_html("大语言模型多比特水印嵌入", "正在连接服务端……", None))
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=300, elem_classes="wm-rail"):
                mode = gr.Radio(MODE_CHOICES, value=BLACKBOX, label="水印模式")
                n_bits = gr.Dropdown(BIT_CHOICES, value=8, label="嵌入比特数", allow_custom_value=False)
                cap_hint = gr.HTML("", padding=False)
                with gr.Row(equal_height=True):
                    message = gr.Textbox(label="水印信息（0/1 比特串，初始随机生成，可手动修改）", elem_id="wm-message",
                                         scale=5, max_lines=2)
                    dice = gr.Button("随机生成", scale=1, min_width=90)
                msg_status = gr.HTML("", padding=False)
                temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="采样温度")
                top_p = gr.Slider(0.5, 1.0, value=0.95, step=0.01, label="top-p")
                top_k = gr.Slider(0, 256, value=50, step=1, label="top-k（0 表示上限 256）")
                presence = gr.Slider(0.0, 2.0, value=0.0, step=0.1, label="存在惩罚（出现重复循环时调到 0.5~1.5）")
                with gr.Row():
                    max_new = gr.Number(value=200, label="生成长度（token）", precision=0, minimum=1, maximum=4096)
                    seed = gr.Number(value=-1, label="随机种子（-1 为随机）", precision=0)
                force = gr.Checkbox(value=True, label="强制生成满长度（屏蔽结束符）")
                with gr.Accordion("高级水印参数（嵌入端与提取端必须一致）", open=False):
                    key = gr.Textbox(label="私钥", type="password")
                    ctx = gr.Slider(0, 8, step=1, label="上下文窗口 h（前 h 个 token 决定伪随机排列）")
                    sym = gr.Slider(1, 16, step=1, label="符号位宽 s（每个符号的比特数）")
                    win = gr.Slider(1, 4, step=1, label="窗口比特 b（每步 2^b 个质量窗口，b=1 即原上/下半区翻转）")
                    bias = gr.Slider(0.0, 12.0, step=0.5, label="反馈偏置上限 δmax（0 为无偏）")
                    psi = gr.Slider(0.05, 0.5, step=0.05, label="ψ（仅 b=1 时生效）")
                    rep_ngram = gr.Slider(0, 8, step=1, label="重复片段长度 r（最近 r 个 token 在前文出现过时该步不加水印，防止循环；0 关闭）")
                    reset_adv = gr.Button("恢复该模式的默认值", size="sm")
            with gr.Column(scale=3, min_width=360):
                query = gr.Textbox(label="提问", lines=3, placeholder="例如：请介绍一下长城。")
                with gr.Row():
                    gen_btn = gr.Button("生成带水印文本", variant="primary", scale=3)
                    stop_btn = gr.Button("停止生成", scale=1)
                    clear_btn = gr.Button("清空", scale=1)
                gr.Examples(EXAMPLES, inputs=[query], label="示例提问")
                output = gr.Textbox(label="水印文本", lines=10, max_lines=24, show_copy_button=True, interactive=False,
                                    elem_id="wm-output")
                result = gr.HTML(empty_html("生成完成后，这里会显示本次的参数、嵌入与提取的比特对照以及检测结论。"))

        adv = [key, ctx, sym, win, bias, psi, rep_ngram]
        demo.load(on_load, outputs=[header, mode, n_bits, message, msg_status, cap_hint, temperature, top_p, top_k,
                                    presence, max_new, force, seed, *adv])
        mode.input(on_mode, inputs=[mode], outputs=[n_bits, message, msg_status, cap_hint, *adv])
        n_bits.change(on_bits, inputs=[n_bits, message, mode], outputs=[msg_status, cap_hint])
        message.input(lambda m, n: message_status_html(m, n), inputs=[message, n_bits], outputs=[msg_status])
        dice.click(on_dice, inputs=[n_bits], outputs=[message, msg_status])
        reset_adv.click(on_reset_adv, inputs=[mode], outputs=adv)
        gen_btn.click(generate, inputs=[query, mode, n_bits, message, temperature, top_p, top_k, presence, max_new,
                                        force, seed, *adv],
                      outputs=[output, result, message, msg_status], show_progress="minimal")
        stop_btn.click(stop)
        clear_btn.click(clear, outputs=[query, output, result])
    return demo


def run_cli(args):
    info = fetch_info() or {}
    mode = args.wm_mode
    bits = mode_bits(mode)
    print(f"服务端模型：{info.get('model_name', '?')}；模式：{mode}；比特数：{bits}")
    while True:
        query = input("\n请输入您的问题（回车退出）：").strip()
        if not query:
            break
        msg = input(f"水印信息（{bits} 位 0/1，回车随机）：").strip() or random_message(bits)
        chk = check_message(msg, bits)
        if not chk.ok:
            print("✗", chk.note)
            continue
        payload = {"query": query, "mode": mode, "watermark": chk.bits, "watermark_len": bits}
        shown = ""
        with requests.post(f"{SERVER}/generate_chat", json=payload, stream=True) as r:
            for raw in r.iter_lines(delimiter=b"\0"):
                if not raw:
                    continue
                d = json.loads(raw.decode("utf-8"))
                if d.get("type") == "delta":
                    print(d["text"][len(shown):], end="", flush=True)
                    shown = d["text"]
                elif d.get("type") == "final":
                    print(d["text"][len(shown):])
                    det = d["detect"]
                    print(f"\n[生成 {d['n_tokens']} token] 嵌入 {d['watermark_embed']} | 提取 {det['bits']} | "
                          f"准确率 {det.get('bit_accuracy', 0) * 100:.1f}% | p={det['p_value_str']}")
                elif d.get("type") == "error":
                    print("✗", d["error"])


def argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="gradio", choices=["gradio", "cli"], help="界面模式")
    parser.add_argument("--server", default=None, type=str, help="服务端地址，如 http://127.0.0.1:8509")
    parser.add_argument("--sever_url", default=None, type=str, help="（兼容旧参数）完整的 generate_chat 地址")
    parser.add_argument("--wm_mode", default=BLACKBOX, choices=[BLACKBOX, WHITEBOX], help="命令行模式下的水印模式")
    parser.add_argument("--concurrency_count", default=5, type=int)
    parser.add_argument("--host", default="127.0.0.1", type=str)
    parser.add_argument("--port", default=8510, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = argument_parser()
    if args.server:
        SERVER = args.server.rstrip("/")
    elif args.sever_url:
        SERVER = args.sever_url.rsplit("/", 1)[0]
    if args.mode == "gradio":
        build_ui().queue(default_concurrency_limit=args.concurrency_count).launch(
            server_name=args.host, server_port=args.port, max_threads=max(40, args.concurrency_count), share=False)
    else:
        run_cli(args)

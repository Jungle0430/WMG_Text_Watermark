from __future__ import annotations
from typing import Iterable
import gradio as gr
from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts, sizes
from theme import LightBlueTheme

import requests
import json
import argparse

def submitBtn_fn(detect_bot, watermark_len, server_url):
    payload = {'text': detect_bot, 'watermark_len': int(watermark_len)}
    try:
        with requests.post(server_url, json=payload, stream=True) as response:
            response.raise_for_status()
            for chunk in response.iter_lines(chunk_size=8192, decode_unicode=False, delimiter=b"\0"):
                if chunk:
                    data = json.loads(chunk.decode('utf-8'))
                    print(f"data: {data}")
                    message = data.get("watermark_detected", "")
                    yield message
    except requests.RequestException as e:
        yield f"Error: {e}"

def create_gradio_interface(server_url, port, host, concurrency_count):
    with gr.Blocks(theme=LightBlueTheme()) as demo:
        gr.HTML(f"""<h1 align="center"style="color: black;">{"大语言模型水印检测系统"}</h1>""")
        with gr.Row():
            with gr.Column():
                gr.Markdown('<span style="color: black;">&nbsp;水印信息长度</span>')
                watermark_len = gr.Textbox(placeholder="水印信息长度", lines=1, container=False, value='', label="水印长度")
            # watermark_len = gr.Textbox(placeholder="水印信息长度", lines=1, container=False, value='', label="水印长度")
        with gr.Row():
            detect_bot = gr.Textbox(label='text', placeholder="请输入待检测的文本", lines=10, container=False, value='')
        with gr.Row():
            submitBtn = gr.Button("提交", variant="primary", elem_id="submit-button")
        with gr.Row():
            with gr.Column():    
                gr.Markdown('<span style="color: black;">&nbsp;提取到的水印信息</span>')
                watermark_detected = gr.Textbox(placeholder="提取到的水印信息", lines=1, container=False, value='', label="水印信息")

        demo.css = """
        footer {
            display: none !important;
        }
        #Button_style {
            color: #2D3748;
            font-size: 24px;
            background-color: #6495ED;
            border-color: #1E90FF;
        }
        #user_name input {
            color: black;
        }
        """

        submitBtn.click(submitBtn_fn, inputs=[detect_bot, watermark_len, gr.State(server_url)], outputs=[watermark_detected], show_progress=True)

    demo.queue().launch(server_port=port, server_name=host, max_threads=concurrency_count, share=False)

def argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='gradio', type=str, help='Whether to load the gradio screen')
    parser.add_argument('--server_url', default='http://127.0.0.1:8509/detect_chat', type=str)
    parser.add_argument('--concurrency_count', default=5, type=int)
    parser.add_argument('--host', default='127.0.0.1', type=str)
    parser.add_argument('--port', default=8517, type=int)
    return parser.parse_args()

if __name__ == "__main__":
    args = argument_parser()
    if args.mode == 'gradio':
        create_gradio_interface(args.server_url, args.port, args.host, args.concurrency_count)
    else:
        while True:
            text = input('请输入待检测的文本：')
            try:
                response = requests.post(args.server_url, json={'text': text}, stream=True)
                response.raise_for_status()
                for chunk in response.iter_lines(chunk_size=8192, decode_unicode=False, delimiter=b"\0"):
                    if chunk:
                        data = json.loads(chunk.decode('utf-8'))
                        message = data.get("watermark_detected", "")
            except requests.RequestException as e:
                print(f"Error: {e}")
            print('\n')
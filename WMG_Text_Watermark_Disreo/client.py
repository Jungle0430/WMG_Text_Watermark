import gradio as gr
import requests
import json, argparse
from theme import LightBlueTheme

def client(**kwagrs):
    if kwagrs['mode'] == 'gradio':
        def submitBtn_fn(user_input, chatbot, history, history_max, watermark_len, watermark_embed):
            chatbot.append((user_input, ""))
    
            watermark_len_input = int(watermark_len) if watermark_len.isdigit() else 0
            watermark_embed_input = watermark_embed.strip()
    
            payload = {
                'query': user_input,
                'chat_aim': True,
                'userId': kwagrs['user_id'],
                'watermark': watermark_embed_input,
                'watermark_len': watermark_len_input,
                'history': history[-history_max:] if history_max > 0 else [],
                'gradio': True,
            }
            print("user_input:", user_input)

            with requests.post(kwagrs['sever_url'], json=payload, stream=True) as request_get:
                request_get.raise_for_status()
        
                for chunk in request_get.iter_lines(chunk_size=8192, decode_unicode=False, delimiter=b"\0"):
                    if chunk:
                        data = json.loads(chunk.decode('utf-8'))
                        # print(data)
                        text = data["text"].rstrip('\r\n')
                        sampled_positions = data.get("sampled_positions", [])
                        watermark_embed = data.get("watermark_embed", "")
                        watermark_detected = data.get("watermark_detected", "")
                
                        # 更新 chatbot
                        chatbot[-1] = (user_input, text)
                
                        # 更新 history
                        if history:
                            history[-1] = (user_input, text)
                        else:
                            history.append((user_input, text))
                
                        # 返回更新后的状态
                        yield chatbot, history, watermark_embed, watermark_detected

                request_get.close()    

        def reset_user_input():
            return gr.update(show_label=False, value=None, placeholder="请输入您的问题", lines=5, container=False)

        def stop_fn(user_name):
            requests.post(kwagrs['sever_url'],
                          json={'query': None,
                                'chat_aim': False,
                                'watermark': "",
                                'watermark_len': 0,
                                'userId': user_name,
                                'history': [],
                                'gradio': True,
                                }, stream=True)

        def emptyBtn_fn():
            return [], []

        with gr.Blocks(theme=LightBlueTheme()) as demo:
            # 使用行布局包含标题和logo
            with gr.Row():
                gr.HTML(f"""<h1 align="center"style="color: black;">{"大语言模型水印嵌入系统"}</h1>""")
                
            with gr.Row():
                with gr.Column(scale=1):
                    user_name = gr.Textbox(label='User', placeholder="请输入用户名", lines=1, container=False, value=kwagrs['user_id'], elem_id="user_name")
                with gr.Column(scale=4):
                    with gr.Row():
                        stop_gen = gr.Button("停止生成", elem_id="Button_style")
                        emptyBtn = gr.Button("清理历史消息", elem_id="Button_style")
                    history_max = gr.Slider(0, 5, value=5, step=1, label="Session rounds", interactive=True, visible=False)
            chatbot = gr.Chatbot(height=400, show_label=False)

            with gr.Row():
                with gr.Column(scale=2):
                    with gr.Row():
                        gr.Markdown('<span style="color: black;">&nbsp;水印信息长度</span>')
                        gr.Markdown('<span style="color: black;">&nbsp;嵌入的水印信息</span>')
                    with gr.Row():
                        watermark_len = gr.Textbox(placeholder="水印信息长度", lines=1, container=False, value='', label="水印长度")
                        watermark_embed = gr.Textbox(placeholder="嵌入的水印信息", lines=1, container=False, value='', label="水印信息")
                    gr.Markdown('<span style="color: black;">&nbsp;提取的水印信息</span>')
                    watermark_detected = gr.Textbox(placeholder="提取的水印信息", lines=1, container=False, value='', interactive=False)
                with gr.Column(scale=4):
                    user_input = gr.Textbox(show_label=False, placeholder="请输入你的问题", lines=4, container=False)
                    submitBtn = gr.Button("提交", variant="primary", elem_id="Button_style")
            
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

            history = gr.State([])
            submitBtn.click(submitBtn_fn, inputs=[user_input, chatbot, history, history_max, watermark_len, watermark_embed], outputs=[chatbot, history, watermark_embed, watermark_detected], show_progress=True)
            submitBtn.click(reset_user_input, inputs=[], outputs=[user_input])
            stop_gen.click(stop_fn, inputs=[user_name])
            emptyBtn.click(emptyBtn_fn, outputs=[chatbot, history])

        demo.queue().launch(server_port=kwagrs['port'], server_name=kwagrs['host'], max_threads=kwagrs['concurrency_count'], share=False)

    else:
        history = []
        while True:
            query = input('请输入您的问题：')
            request_get = requests.post(kwagrs['sever_url'],
                                     json={'query':query,
                                            'chat_aim':True,
                                            'userId':kwagrs['user_id'],
                                            'history':history,
                                            'gradio':True,
                                            }, stream=True)

            response = ''
            for chunk in request_get.iter_lines(chunk_size=8192, decode_unicode=False, delimiter=b"\0"):
                if chunk:
                    data = json.loads(chunk.decode('utf-8'))
                    response_temp = data["text"].rstrip('\r\n')
                    for i in response_temp[len(response):]:
                        print(i, end='')
                    response = response_temp
            print('\n')
            history.append((query, response))
            history = history[-kwagrs['history_max']:] if kwagrs['history_max'] > 0 else []

def argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='gradio', type=str, help='Whether to load the gradio screen')
    parser.add_argument('--sever_url', default='http://127.0.0.1:8509/generate_chat', type=str)
    parser.add_argument('--history_max', default=5, type=int)
    parser.add_argument('--model_name', default='Qwen1.5-7B-Chat', type=str)
    parser.add_argument('--concurrency_count', default=5, type=int)
    parser.add_argument('--host', default='127.0.0.1', type=str)
    parser.add_argument('--port', default=8510, type=int)
    parser.add_argument('--user_id', default='admin', type=str)
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = argument_parser()
    kwagrs = {
        'mode': args.mode,
        'sever_url': args.sever_url,
        'history_max': args.history_max,
        'model_name': args.model_name,
        'concurrency_count': args.concurrency_count,
        'host': args.host,
        'port': args.port,
        'user_id': args.user_id
    }
    client(**kwagrs)
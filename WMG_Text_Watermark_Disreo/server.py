import os
os.environ['VLLM_USE_V1'] = '0'
os.environ['VLLM_USE_MODELSCOPE'] = 'True'
import torch
import random
import numpy as np
import uvicorn, uuid, json, argparse
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from vllm import AsyncEngineArgs, AsyncLLMEngine
from vllm.sampling_params import SamplingParams
from modelscope import AutoTokenizer, GenerationConfig, AutoConfig

from utils.watermark_processor import WatermarkLogitsProcessor, WatermarkExtractor

print('服务器启动成功！')
print('CUDA_VISIBLE_DEVICES:', os.environ['CUDA_VISIBLE_DEVICES'])

app = FastAPI()
user_id_to_run_id = dict()

def setup_random_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def load_model_with_vllm(model_path: str,
                        max_model_length: int,
                        tensor_parallel_size: int,
                        quantization: str,
                        gpu_memory_utilization: float,
                        dtype: str):
    """
    使用vLLM加载大语言模型
    
    参数:
        model_path: 模型路径
        max_model_length: 模型最大输入长度
        tensor_parallel_size: 张量并行大小
        quantization: 量化方法
        gpu_memory_utilization: GPU内存使用率
        dtype: 数据类型
        
    返回:
        generation_config: 生成配置
        tokenizer: 分词器
        stop_tokens: 停止标记列表
        engine: vLLM引擎实例
        vocab_size: 词汇表大小
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, max_model_len=max_model_length)
    generation_config = GenerationConfig.from_pretrained(model_path, trust_remote_code=True, max_model_len=max_model_length)
    tokenizer.eos_token_id = tokenizer.convert_tokens_to_ids('<|endoftext|>')
    
    stop_tokens = [
        tokenizer.convert_tokens_to_ids('<|im_end|>'),
        tokenizer.eos_token_id
    ]

    engine_args = AsyncEngineArgs(
        model=model_path,
        tokenizer=model_path,
        trust_remote_code=True,
        tensor_parallel_size=tensor_parallel_size,
        quantization=quantization,
        dtype=dtype,
        max_model_len=max_model_length,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    vocab_size = AutoConfig.from_pretrained(model_path, trust_remote_code=True).vocab_size
    return generation_config, tokenizer, stop_tokens, engine, vocab_size

@app.post("/generate_chat")
async def generate_chat(request: Request):
    """处理聊天生成请求，支持流式响应和水印嵌入"""
    global args, generation_config, tokenizer, stop_tokens, engine, vocab_size
    try:
        # 解析请求参数
        request_data = await request.json()
        query = request_data.get('query', None)
        watermark = request_data.get('watermark', None)
        watermark_len = request_data.get('watermark_len', 8)
        chat_aim = request_data.get('chat_aim', False)
        user_id = request_data.get('userId', None)
        use_gradio_format = request_data.get('gradio', True)
        
        wm_processor = WatermarkLogitsProcessor(
            watermark=watermark,
            watermark_len=watermark_len,
            vocab_size=vocab_size,
            context_width=args.context_width,
            device="cuda" if torch.cuda.is_available() else "cpu",
            )
        
        sampling_params_with_wm = SamplingParams(
            temperature=0.8,
            repetition_penalty=1.2,
            max_tokens=args.max_new_tokens,
            stop_token_ids=stop_tokens,
            logits_processors=[wm_processor]
            )
        
        wm_extractor = WatermarkExtractor(
            watermark_len=watermark_len,
            vocab_size=vocab_size,
            context_width=args.context_width,
            device="cuda" if torch.cuda.is_available() else "cpu"
            )

        if chat_aim:
            setup_random_seed(args.seed)
            
            # 构建聊天消息并转换为模型输入格式
            watermarks = [{"role": "user", "content": query}]
            text = tokenizer.apply_chat_template(
                watermarks,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False  # 在思考和非思考模式之间切换，默认为True
            )
            model_inputs = tokenizer(text)
            prompt_tokens = model_inputs['input_ids']
            prompt_len = len(prompt_tokens)

            request_id = str(uuid.uuid4().hex)
            user_id_to_run_id[user_id] = request_id

            input_data = {"prompt_token_ids": prompt_tokens}
            
            with torch.no_grad():
                generator = engine.generate(
                    prompt=input_data,
                    sampling_params=sampling_params_with_wm,
                    request_id=request_id
                )

            if use_gradio_format:
                async def generate_streaming_response():
                    """生成Gradio格式的流式响应"""
                    async for item in generator:
                        tokens = item.outputs[0].token_ids
                        if tokens[-1] in stop_tokens:
                            tokens = tokens[:-1]
                        text = tokenizer.decode(tokens)
                        yield (json.dumps({
                            'text': text,
                            'watermark_embed': watermark,
                            'watermark_detected': "",
                        }) + '\0').encode('utf-8')
                    
                    watermark_detected = wm_extractor.extract(tokens)

                    yield (json.dumps({
                        'text': text,
                        'watermark_embed': watermark,
                        'watermark_detected': watermark_detected,
                    }) + '\0').encode('utf-8')
                        
                    await engine.abort(request_id)
                    
                return StreamingResponse(generate_streaming_response())
            else:
                pass
                    
                return StreamingResponse(generate_streaming_response())

    except Exception as e:
        return {"error": str(e)}
    
@app.post("/detect_chat")
async def detect_watermark_in_chat(request: Request):
    """检测文本中的水印信息"""
    global args, tokenizer, vocab_size
    try:
        request_body = await request.json()
        text = request_body.get('text', None) 
        # print(f"Text to be detected: {text}")
        watermark_len = request_body.get('watermark_len', 8)

        if text is None:
            raise HTTPException(status_code=400, detail="Text is required")

        output_tokens = tokenizer(text)['input_ids']
        wm_extractor = WatermarkExtractor(
            watermark_len=watermark_len,
            vocab_size=vocab_size,
            context_width=args.context_width,
            device="cuda" if torch.cuda.is_available() else "cpu"
            )
        watermark_detected = wm_extractor.extract(output_tokens)

        response_data = json.dumps({'watermark_detected': watermark_detected})

        async def generate_response():
            yield response_data

        return StreamingResponse(generate_response(), media_type="application/json")
    
    except Exception as e:
        return {"error": str(e)}

def parse_command_line_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default='Qwen/Qwen3-8B', type=str, help='大语言模型路径')
    parser.add_argument('--tensor_parallel_size', default=1, type=int)
    parser.add_argument('--quantization', default=None, type=str)
    parser.add_argument('--dtype', default='auto', type=str, help='数据类型')
    parser.add_argument('--gpu_memory_utilization', default=0.8, type=float, help='GPU内存使用率')
    parser.add_argument('--max_model_len', default=4096, type=int, help='模型最大输入长度')
    parser.add_argument('--host', default='0.0.0.0', type=str, help='服务监听地址')
    parser.add_argument('--port', default=8509, type=int, help='服务监听端口')
    parser.add_argument('--context_width', default=5, type=int, help='随机种子哈希参考token数')
    parser.add_argument('--max_new_tokens', default=500, type=int, help='最大生成token数')
    parser.add_argument('--seed', default=509, type=int, help='随机数种子')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_command_line_arguments()
    
    # 加载模型和相关配置
    generation_config, tokenizer, stop_tokens, engine, vocab_size = load_model_with_vllm(
        args.model_path,
        args.max_model_len,
        args.tensor_parallel_size,
        args.quantization,
        args.gpu_memory_utilization,
        args.dtype
    )
    print('模型加载成功！')

    uvicorn.run(app, host=args.host, port=args.port, log_level="debug", timeout_keep_alive=30)
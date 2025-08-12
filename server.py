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
from modelscope import AutoTokenizer, GenerationConfig

from utils import watermark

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
    return generation_config, tokenizer, stop_tokens, engine

@app.post("/generate_chat")
async def generate_chat(request: Request):
    """处理聊天生成请求，支持流式响应和水印嵌入"""
    global args, generation_config, tokenizer, stop_tokens, engine
    try:
        # 解析请求参数
        request_data = await request.json()
        query = request_data.get('query', None)
        chat_aim = request_data.get('chat_aim', False)
        user_id = request_data.get('userId', None)
        use_gradio_format = request_data.get('gradio', True)

        if chat_aim:
            setup_random_seed(args.seed)
            
            # 构建聊天消息并转换为模型输入格式
            messages = [{"role": "user", "content": query}]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False  # 在思考和非思考模式之间切换，默认为True
            )
            model_inputs = tokenizer(text)
            prompt_tokens = model_inputs['input_ids']

            request_id = str(uuid.uuid4().hex)
            user_id_to_run_id[user_id] = request_id

            sampling_params_without_wm, sampling_params_with_wm, wm_processor = \
                watermark.get_sampling_params(
                    tokenizer,
                    engine,
                    stop_tokens=stop_tokens,
                    top_k=generation_config.top_k,
                    top_p=generation_config.top_p,
                    temperature=generation_config.temperature,
                    message_length=args.message_length,
                    max_new_tokens=args.max_new_tokens,
                    radix=args.radix,
                    request_id=request_id,
                    num_candidates=args.num_candidates,
                    prompt_tokens=tuple(prompt_tokens)
                )

            msg_binary, msg_encoded = watermark.sample_message(args.message_length, args.use_ecc)
            wm_processor.set_message(msg_encoded)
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
                            'message_embed': wm_processor.converted_message,
                            'message_detected': "",
                        }) + '\0').encode('utf-8')
                            
                    detect_result = watermark.detect_watermark(
                        tokenizer,
                        text,
                        radix=args.radix,
                        message_length=args.message_length,
                        num_candidates=args.num_candidates
                    )

                    yield (json.dumps({
                        'text': text,
                        'message_embed': wm_processor.converted_message,
                        'message_detected': detect_result['pred_message'],
                    }) + '\0').encode('utf-8')
                        
                    await engine.abort(request_id)
                    
                return StreamingResponse(generate_streaming_response())
            else:
                async def generate_streaming_response():
                    """生成标准格式的流式响应"""
                    async for item in generator:
                        tokens = item.outputs[0].token_ids
                        if tokens[-1] in stop_tokens:
                            tokens.pop()
                        text = tokenizer.decode(tokens)
                        yield (json.dumps({
                            'text': text,
                            'message_embed': wm_processor.converted_message,
                            'message_detected': "",
                        }) + '\0').encode('utf-8')
                        
                    # 检测水印消息
                    detect_result = watermark.detect_watermark(
                        tokenizer,
                        text,
                        radix=args.radix,
                        message_length=args.message_length,
                        num_candidates=args.num_candidates
                    )

                    yield (json.dumps({
                        'text': text,
                        'message_embed': wm_processor.converted_message,
                        'message_detected': detect_result['pred_message'],
                    }) + '\0').encode('utf-8')
                        
                    await engine.abort(user_id_to_run_id[user_id])
                    
                return StreamingResponse(generate_streaming_response())

    except Exception as e:
        return {"error": str(e)}
    
@app.post("/detect_chat")
async def detect_watermark_in_chat(request: Request):
    """检测文本中的水印信息"""
    global args, tokenizer
    try:
        request_body = await request.json()
        text = request_body.get('text', None) 

        if text is None:
            raise HTTPException(status_code=400, detail="Text is required")

        # 检测水印消息
        detect_result = watermark.detect_watermark(
            tokenizer,
            text,
            radix=args.radix,
            message_length=args.message_length,
            num_candidates=args.num_candidates
        )

        response_data = json.dumps({'message_detected': detect_result['pred_message']})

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
    parser.add_argument('--use_ecc', default=False, type=bool, help='是否使用纠错码')
    parser.add_argument('--message_length', default=8, type=int, help='水印消息长度')
    parser.add_argument('--radix', default=2, type=int, help='单次水印嵌入比特数')
    parser.add_argument('--max_new_tokens', default=500, type=int, help='最大生成token数')
    parser.add_argument('--num_candidates', default=8, type=int, help='候选水印数量')
    parser.add_argument('--embed_message', default="", type=str, help='嵌入的消息内容，空表示随机生成')
    parser.add_argument('--seed', default=509, type=int, help='随机数种子')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_command_line_arguments()
    
    # 加载模型和相关配置
    generation_config, tokenizer, stop_tokens, engine = load_model_with_vllm(
        args.model_path,
        args.max_model_len,
        args.tensor_parallel_size,
        args.quantization,
        args.gpu_memory_utilization,
        args.dtype
    )
    print('模型加载成功！')

    uvicorn.run(app, host=args.host, port=args.port, log_level="debug", timeout_keep_alive=30)
import json
import regex
import requests
import logging
from Config import MODEL_CONFIG




# def gpt4o_mini_analysis(prompt):
#     url = "https://cn2us02.opapi.win/v1/chat/completions"

#     api_key = MODEL_CONFIG['llm']['model_key']

#     payload = json.dumps({
#         "model": "gpt-4o-mini",
#         "messages": [
#             {
#                 "role": "system",
#                 "content": "You are a helpful assistant."
#             },
#             {
#                 "role": "user",
#                 "content": prompt
#             }
#         ]
#     })
#     headers = {
#         'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
#         'Content-Type': 'application/json',
#         "Authorization": 'Bearer ' + api_key,
#     }

#     response = requests.request("POST", url, headers=headers, data=payload)
#     res = response.json()
#     res_content = res['choices'][0]['message']['content']
#     return res_content


def qwen_analysis(prompt , temperature=0.7):
    url = MODEL_CONFIG['llm']['api_base']
    api_key = MODEL_CONFIG['llm']['model_key']

    payload = json.dumps({
        "model": MODEL_CONFIG['llm']['model_name'],
        "messages": [   
            {
                "role": "system",
                "content": "You are a helpful assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": temperature,  # 可根据需要调整
        "max_tokens": 2048   # 千问的最大tokens限制
    })
    headers = {
        #'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
        'Content-Type': 'application/json',
        "Authorization": 'Bearer ' + api_key,
    }

    response = requests.request("POST", url, headers=headers, data=payload)
    res = response.json()
    res_content = res['choices'][0]['message']['content']
    return res_content

    # try:
    #     # 发送请求，设置超时时间（避免无限等待）
    #     response = requests.request("POST", url, headers=headers, data=payload)
    #     response.raise_for_status()  # 触发HTTP错误（如401、404）的异常
        
    #     # 解析响应
    #     res = response.json()
        
    #     # 检查是否包含'choices'字段
    #     if 'choices' not in res or len(res['choices']) == 0:
    #         logging.error(f"Qwen API响应缺少'choices'字段: {res}")
    #         return None
        
    #     # 提取生成内容
    #     res_content = res['choices'][0]['message']['content']
    #     return res_content
        
    # except requests.exceptions.HTTPError as e:
    #     # 处理HTTP错误（如401认证失败、404地址错误）
    #     logging.error(f"Qwen API请求失败（HTTP错误）: {str(e)}，状态码: {response.status_code}")
    #     logging.error(f"响应内容: {response.text}")
    # except requests.exceptions.RequestException as e:
    #     # 处理网络错误（如超时、连接失败）
    #     logging.error(f"Qwen API网络错误: {str(e)}")
    # except json.JSONDecodeError:
    #     # 处理JSON解析失败（响应不是有效JSON）
    #     logging.error(f"Qwen API响应解析失败，原始内容: {response.text}")
    # except Exception as e:
    #     # 捕获其他未知错误
    #     logging.error(f"Qwen API调用未知错误: {str(e)}")
    
    # return None  # 错误时返回None，方便调用方处理




# 提取完整的JSON数据
def extract_complete_json(response_text):
    json_pattern = r'(\{(?:[^{}]|(?1))*\})'
    matches = regex.findall(json_pattern, response_text)
    if matches:
        try:
            for match in matches:
                json_data = json.loads(match)
                return json_data
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
    return None



def get_embedding(text):
    """
    这是自进化框架的核心：将文本转化为向量
    模型名固定使用: text-embedding-v4
    """
    api_key = MODEL_CONFIG['llm']['model_key']
    url = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
    
    headers = {
        'Content-Type': 'application/json',
        "Authorization": f'Bearer {api_key}',
    }
    
    payload = {
        "model": "text-embedding-v3",
        "input": {
            "texts": [text]
        },
        "parameters": {
            "text_type": "query" # 检索模式
        }
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=20)
        result = response.json()
        return result['output']['embeddings'][0]['embedding']
    except Exception as e:
        import numpy as np
        logging.error(f"Embedding API Error: {e}")
        return np.zeros(1024).tolist() # 保底返回全零向量









import os
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from decord import VideoReader, cpu




def analysis_video_minicpm(video_path, question):

    model_path = MODEL_CONFIG['video_lmm']['local_model_path']
    
    def uniform_sample(l, n):
        gap = len(l) / n
        idxs = [int(i * gap + gap / 2) for i in range(n)]
        return [l[i] for i in idxs]
    
    def encode_video(video_path):
        MAX_NUM_FRAMES = 64  # if cuda OOM set a smaller number
        vr = VideoReader(video_path, ctx=cpu(0))
        sample_fps = round(vr.get_avg_fps() / 1)  # FPS
        frame_idx = [i for i in range(0, len(vr), sample_fps)]
        if len(frame_idx) > MAX_NUM_FRAMES:
            frame_idx = uniform_sample(frame_idx, MAX_NUM_FRAMES)
        frames = vr.get_batch(frame_idx).asnumpy()
        frames = [Image.fromarray(v.astype('uint8')) for v in frames]
        print(f'Video: {video_path}, num frames: {len(frames)}')
        return frames
    
    try:
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            attn_implementation='sdpa',
            torch_dtype=torch.bfloat16
        )
        model = model.eval().cuda()
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        frames = encode_video(video_path)
        msgs = [{'role': 'user', 'content': frames + [question]}]
        
        params = {
            "use_image_id": False,
            "max_slice_nums": 1  # use 1 if cuda OOM and video resolution > 448*448
        }
        
        answer = model.chat(
            image=None,
            msgs=msgs,
            tokenizer=tokenizer,
            **params
        )
        
        return answer
        
    except Exception as e:
        print(f"处理视频时发生错误: {str(e)}")
        return None
    finally:
        if 'model' in locals():
            del model
            torch.cuda.empty_cache()
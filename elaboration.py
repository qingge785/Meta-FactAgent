import os
import torch
import logging
import numpy as np
import re
from PIL import Image
from decord import VideoReader, cpu
from transformers import AutoModel, AutoTokenizer
from Config import MODEL_CONFIG

# 配置日志（DEBUG级别，显示调试信息）
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# 加载模型和分词器
def load_model():
    model_path = MODEL_CONFIG['video_lmm']['local_model_path']
    logging.debug(f"加载模型：{model_path}")
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        attn_implementation='sdpa',
        torch_dtype=torch.bfloat16
    )
    model = model.eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    logging.info("模型和分词器加载完成")
    return model, tokenizer

# 抽取视频帧（带时间信息）
def extract_video_frames(video_path, max_frames_per_segment=32):
    logging.debug(f"开始提取视频帧：{video_path}")
    vr = VideoReader(video_path, ctx=cpu(0))
    fps = vr.get_avg_fps()
    sample_interval = max(1, round(fps / 2))  # 每2秒采样一帧
    frame_indices = list(range(0, len(vr), sample_interval))
    
    frames = []
    for idx in frame_indices:
        frame_np = vr[idx].asnumpy()
        frames.append({
            "image": Image.fromarray(frame_np.astype('uint8')),
            "original_index": idx,
            "timestamp": idx / fps  # 时间戳（秒）
        })
    
    logging.debug(f"视频帧提取完成：共{len(frames)}帧，FPS={fps:.1f}，采样间隔={sample_interval}帧")
    return frames, fps

def segment_video_by_attribute(frames, attribute, model, tokenizer):
    """
    核心优化：为每个属性定制专属分段逻辑，确保分段独立
    1. 专属Prompt：明确每个属性的"变化定义"和"分段标准"
    2. 专属参数：根据属性特点微调temperature
    3. 专属帧信息：突出该属性相关的观察重点
    """
    logging.debug(f"\n===== 开始{attribute}属性分段（完全独立分析）=====")
    if len(frames) <= 1:
        logging.debug(f"帧数量<=1（共{len(frames)}帧），直接返回默认分段")
        return [{"start_idx": 0, "end_idx": len(frames)-1, 
                 "start_time": frames[0]["timestamp"], 
                 "end_time": frames[-1]["timestamp"],
                 "frames": frames}]
    
    # 【优化1】为每个属性定制专属帧信息（突出该属性相关的观察维度）
    max_frame_info = 30
    if attribute == "Subject":
        # Subject属性：帧信息强调"主体/人物/核心对象"
        frame_info_list = [f"Frame {i} (time: {frame['timestamp']:.1f}s) - 观察重点：画面中的核心主体、人物、主要对象" 
                           for i, frame in enumerate(frames[:max_frame_info])]
    elif attribute == "Scene":
        # Scene属性：帧信息强调"场景/环境/地点"
        frame_info_list = [f"Frame {i} (time: {frame['timestamp']:.1f}s) - 观察重点：画面中的场景、环境、地点、背景" 
                           for i, frame in enumerate(frames[:max_frame_info])]
    elif attribute == "Action":
        # Action属性：帧信息强调"动作/行为/事件"
        frame_info_list = [f"Frame {i} (time: {frame['timestamp']:.1f}s) - 观察重点：画面中主体的动作、行为、发生的事件" 
                           for i, frame in enumerate(frames[:max_frame_info])]
    
    if len(frames) > max_frame_info:
        frame_info_list.append(f"... (total {len(frames)} frames, sampled every 2 seconds)")
    frame_info = "\n".join(frame_info_list)
    
    if attribute == "Subject":
        prompt = f"""MANDATORY TASK: Segment video frames into continuous segments based on SUBJECT changes.
RULES (MUST FOLLOW STRICTLY):
1. Subject definition: The main entity/person/object that the video segment focuses on (e.g., "Herman Munster", "a cat", "a car").
2. ONLY split into multiple segments IF:
   - A new main subject appears (e.g., from "Herman Munster" to "another character").
   - The original main subject disappears completely (no trace of it in subsequent frames).
   - The focus shifts to a DIFFERENT main subject (e.g., from "a dog" to "a tree").
3. NEVER split into multiple segments IF:
   - The same main subject remains (even if posture/expression/position changes).
   - Minor objects appear/disappear (but the main subject is still the focus).
   - The subject's appearance has small changes (e.g., smiling → serious, standing → sitting).
4. OUTPUT FORMAT (ONLY the string, NO OTHER TEXT):
   start1-end1,start2-end2,...
5. REQUIREMENTS:
   - Cover all frames (start from 0, end at {len(frames)-1}).
   - Use as FEW segments as possible (prefer 1 segment if no real subject change).
   - No spaces, no explanations, no extra characters.
6. EXAMPLES:
   - Correct (no subject change, 20 frames): 0-19
   - Correct (subject changes at frame 9, 20 frames): 0-8,9-19
   - Incorrect (unnecessary split, same subject): 0-5,6-19 (WRONG: subject didn't change)

Frames (focus on main subject):
{frame_info}"""
        temperature = 0.01  # 更低温度，减少随机过度分段
    
    elif attribute == "Scene":
        prompt = f"""MANDATORY TASK: Segment video frames into continuous segments based on SCENE changes.
RULES (MUST FOLLOW STRICTLY):
1. Scene definition: The location/setting/environment where the event happens (e.g., "living room", "park", "studio").
2. ONLY split into multiple segments IF:
   - The background environment changes COMPLETELY (e.g., from "indoor room" to "outdoor garden").
   - The location's key features are gone (e.g., from "office with desk" to "empty white room").
   - Camera switches to a NEW location (e.g., from "kitchen" to "bedroom").
3. NEVER split into multiple segments IF:
   - The same scene remains (even if minor objects move/change).
   - Lighting/color changes (but the location is still the same).
   - Small items are added/removed (e.g., lamp turned on, book placed on table).
4. OUTPUT FORMAT (ONLY the string, NO OTHER TEXT):
   start1-end1,start2-end2,...
5. REQUIREMENTS:
   - Cover all frames (start from 0, end at {len(frames)-1}).
   - Use as FEW segments as possible (prefer 1 segment if no real scene change).
   - No spaces, no explanations, no extra characters.
6. EXAMPLES:
   - Correct (no scene change, 30 frames): 0-29
   - Correct (scene changes at frame 10 and 22, 30 frames): 0-9,10-21,22-29
   - Incorrect (unnecessary split, same scene): 0-10,11-29 (WRONG: scene didn't change)

Frames (focus on location/environment):
{frame_info}"""
        temperature = 0.03  # 降低温度，减少过度分段
    
    elif attribute == "Action":
        prompt = f"""MANDATORY TASK: Segment video frames into continuous segments based on ACTION changes.
RULES (MUST FOLLOW STRICTLY):
1. Action definition: The specific behavior/activity of the main subject (e.g., "speaking", "walking", "eating", "sitting").
2. ONLY split into multiple segments IF:
   - The main subject's core behavior changes (e.g., from "speaking" to "walking").
   - The current action stops COMPLETELY and a new action starts (e.g., from "sitting" to "standing up").
   - A new key action begins (e.g., from "watching TV" to "answering the phone").
3. NEVER split into multiple segments IF:
   - The same action continues (even if intensity changes: e.g., speaking louder/softer).
   - The action has minor variations (e.g., walking slowly → walking faster).
   - The subject pauses briefly (but the action resumes: e.g., speaking → pause → speaking).
4. OUTPUT FORMAT (ONLY the string, NO OTHER TEXT):
   start1-end1,start2-end2,...
5. REQUIREMENTS:
   - Cover all frames (start from 0, end at {len(frames)-1}).
   - Use as FEW segments as possible (prefer 1 segment if no real action change).
   - No spaces, no explanations, no extra characters.
6. EXAMPLES:
   - Correct (no action change, 25 frames): 0-24
   - Correct (action changes at frame 12, 25 frames): 0-11,12-24
   - Incorrect (unnecessary split, same action): 0-8,9-24 (WRONG: action didn't change)

Frames (focus on subject's behavior/activity):
{frame_info}"""
        temperature = 0.05  # 适当降低温度，避免过度拆分
    
    # 打印专属Prompt（调试用）
    logging.debug(f"\n{attribute}属性专属分段Prompt：")
    logging.debug("-" * 50)
    logging.debug(prompt)
    logging.debug("-" * 50)
    
    msgs = [{'role': 'user', 'content': [prompt]}]
    params = {
        "use_image_id": False,
        "max_slice_nums": 1,
        "temperature": temperature,  # 【优化3】每个属性专属temperature
        "max_new_tokens": 100
    }
    
    with torch.no_grad():
        try:
            logging.debug(f"调用大模型（{attribute}属性，temperature={temperature}），参数：{params}")
            result = model.chat(image=None, msgs=msgs, tokenizer=tokenizer, **params)
            
            # 调试输出原始结果
            logging.debug(f"\n{attribute}属性分段 - 大模型原始输出：")
            logging.debug("=" * 50)
            logging.debug(f"原始输出内容：{result}")
            logging.debug("=" * 50)
            
            # 清理结果（字符串格式）
            cleaned_result = result.strip()
            cleaned_result = re.sub(r'[^0-9,-]', '', cleaned_result)
            cleaned_result = re.sub(r'[-]+', '-', cleaned_result)
            cleaned_result = re.sub(r'[,]+', ',', cleaned_result)
            cleaned_result = cleaned_result.strip(',-')
            
            logging.debug(f"\n{attribute}属性分段 - 清理后输出：{cleaned_result}")
            
            if not cleaned_result:
                raise ValueError("清理后无有效区间信息")
            
            # 解析分段
            segments = []
            interval_strings = cleaned_result.split(',')
            logging.debug(f"{attribute}属性 - 分割后的区间：{interval_strings}")
            
            for interval in interval_strings:
                if '-' not in interval:
                    logging.warning(f"{attribute}属性 - 过滤无效区间：{interval}")
                    continue
                start_str, end_str = interval.split('-', 1)
                if not start_str.isdigit() or not end_str.isdigit():
                    logging.warning(f"{attribute}属性 - 过滤无效区间（非数字）：{interval}")
                    continue
                start = max(0, int(start_str))
                end = min(len(frames)-1, int(end_str))
                if start > end:
                    logging.warning(f"{attribute}属性 - 过滤无效区间（start>end）：{start}-{end}")
                    continue
                segments.append({"start_idx": start, "end_idx": end})
            
            if not segments:
                raise ValueError(f"{attribute}属性 - 未解析到有效分段")
            
            # 补全缺失帧并生成完整分段信息
            full_segments = []
            used_indices = set()
            for seg in segments:
                start = seg["start_idx"]
                end = seg["end_idx"]
                if start not in used_indices:
                    full_segments.append({
                        "start_idx": start,
                        "end_idx": end,
                        "start_time": frames[start]["timestamp"],
                        "end_time": frames[end]["timestamp"],
                        "frames": frames[start:end+1]
                    })
                    used_indices.update(range(start, end+1))
                    logging.debug(f"{attribute}属性 - 添加分段：start={start}, end={end}, 时间={frames[start]['timestamp']:.1f}s-{frames[end]['timestamp']:.1f}s")
            
            # 补全未覆盖的帧
            missing_indices = sorted(set(range(len(frames))) - used_indices)
            if missing_indices:
                logging.warning(f"{attribute}属性 - 补全缺失帧：{missing_indices}")
                last_start = missing_indices[0]
                last_end = missing_indices[-1]
                full_segments.append({
                    "start_idx": last_start,
                    "end_idx": last_end,
                    "start_time": frames[last_start]["timestamp"],
                    "end_time": frames[last_end]["timestamp"],
                    "frames": frames[last_start:last_end+1]
                })
            
            # 排序并输出最终结果
            full_segments.sort(key=lambda x: x["start_idx"])
            logging.debug(f"\n{attribute}属性 - 最终分段结果（{len(full_segments)}个）：")
            for i, seg in enumerate(full_segments):
                logging.debug(f"  分段{i+1}：{seg['start_time']:.1f}s-{seg['end_time']:.1f}s（帧{seg['start_idx']}-{seg['end_idx']}）")
            
            return full_segments
        
        except ValueError as e:
            logging.error(f"{attribute}属性分段失败：{str(e)}", exc_info=True)
        except Exception as e:
            logging.error(f"{attribute}属性分段异常：{str(e)}", exc_info=True)
        
        # 降级返回默认分段
        total_frames = len(frames)
        default_segment = [{"start_idx": 0, "end_idx": total_frames-1,
                           "start_time": frames[0]["timestamp"],
                           "end_time": frames[-1]["timestamp"],
                           "frames": frames}]
        logging.debug(f"{attribute}属性 - 降级返回默认分段")
        return default_segment

# 以下函数（split_claim_by_attributes、generate_attribute_descriptions、process_video_by_attributes）不变
def split_claim_by_attributes(claim, model, tokenizer):
    """拆分claim（带调试输出）"""
    logging.debug("\n===== 开始拆分Claim =====")
    logging.debug(f"原始Claim：{claim}")
    
    prompt = f"""Extract 3 types of information from the claim. Return ONLY 3 lines (plain text, no extra content).
1. Subject: Main entity/object/person/organization (return "None" if not mentioned)
2. Scene: Location/setting (return "None" if not mentioned)
3. Action: Specific behaviors/actions (return "None" if not mentioned)

Claim: {claim}

Output (3 lines only):"""
    
    logging.debug(f"\nClaim拆分Prompt：")
    logging.debug("-" * 50)
    logging.debug(prompt)
    logging.debug("-" * 50)
    
    msgs = [{'role': 'user', 'content': [prompt]}]
    params = {
        "use_image_id": False,
        "max_slice_nums": 1,
        "temperature": 0.1,
        "max_new_tokens": 150
    }
    
    with torch.no_grad():
        try:
            logging.debug(f"调用大模型拆分Claim，参数：{params}")
            result = model.chat(image=None, msgs=msgs, tokenizer=tokenizer,** params)
            
            logging.debug(f"\nClaim拆分 - 大模型原始输出：")
            logging.debug("=" * 50)
            logging.debug(f"原始输出：{result}")
            logging.debug(f"输出长度：{len(result)}字符")
            logging.debug("=" * 50)
            
            lines = [line.strip() for line in result.strip().split('\n') if line.strip()]
            logging.debug(f"拆分后按行处理：{lines}")
            
            subject_str = lines[0] if len(lines) > 0 else "None"
            scene_str = lines[1] if len(lines) > 1 else "None"
            action_str = lines[2] if len(lines) > 2 else "None"
            
            subject_str = re.sub(r'^1\.\s*Subject:\s*', '', subject_str)
            scene_str = re.sub(r'^2\.\s*Scene:\s*', '', scene_str)
            action_str = re.sub(r'^3\.\s*Action:\s*', '', action_str)
            
            logging.debug(f"\nClaim拆分最终结果：")
            logging.debug(f"  Subject: {subject_str}")
            logging.debug(f"  Scene: {scene_str}")
            logging.debug(f"  Action: {action_str}")
            
            return subject_str, scene_str, action_str
        
        except Exception as e:
            logging.error(f"Claim拆分失败：{str(e)}", exc_info=True)
            return "None", "None", "None"

def generate_attribute_descriptions(segments, attribute, model, tokenizer):
    """生成属性描述（带调试输出）"""
    logging.debug(f"\n===== 开始生成{attribute}属性描述 =====")
    logging.debug(f"需生成分段数量：{len(segments)}")
    descriptions = []
    
    for i, segment in enumerate(segments):
        logging.debug(f"\n--- 生成分段{i+1}的{attribute}描述 ---")
        mid_idx = len(segment["frames"]) // 2
        representative_frame = segment["frames"][mid_idx]["image"]
        logging.debug(f"分段{i+1}：时间范围={segment['start_time']:.1f}s-{segment['end_time']:.1f}s，选择中间帧{mid_idx}作为代表")
        
       # 【核心优化】为每个属性定制「强隔离」Prompt，明确禁止提及其他属性
        if attribute == "Subject":
            prompt = f"""TASK: Describe ONLY the SUBJECT of this video segment (1 concise sentence).
RULES (MUST OBEY):
1. Focus ONLY on the main entity/person/object the segment is about (e.g., "Herman Munster", "a black cat", "a wooden table").
2. NEVER mention: scene/location (e.g., "living room", "park"), action/behavior (e.g., "speaking", "walking").
3. Be specific but concise (no extra details).
4. If no clear subject, return "No clear main subject".

EXAMPLES:
- Correct: "A tall Frankenstein-like character with a square head."
- Incorrect: "Herman Munster is speaking in a living room." (mentions action and scene)
- Incorrect: "A man in a kitchen." (mentions scene)

Time range of segment: {segment['start_time']:.1f}s to {segment['end_time']:.1f}s"""
        
        elif attribute == "Scene":
            prompt = f"""TASK: Describe ONLY the SCENE of this video segment (1 concise sentence).
RULES (MUST OBEY):
1. Focus ONLY on the location/setting/environment (e.g., "a cozy living room", "an outdoor park", "a studio with a backdrop").
2. NEVER mention: subject/person/object (e.g., "Herman Munster", "a cat"), action/behavior (e.g., "speaking", "running").
3. Be specific but concise (describe key scene features).
4. If no clear scene, return "No clear scene/location".

EXAMPLES:
- Correct: "A vintage living room with wooden furniture and a fireplace."
- Incorrect: "Herman Munster is in a living room." (mentions subject)
- Incorrect: "A park where people are walking." (mentions subject and action)

Time range of segment: {segment['start_time']:.1f}s to {segment['end_time']:.1f}s"""
        
        elif attribute == "Action":
            prompt = f"""TASK: Describe ONLY the ACTION of this video segment (1 concise sentence).
RULES (MUST OBEY):
1. Focus ONLY on the core behavior/activity (e.g., "speaking directly to the camera", "walking slowly", "sitting and listening").
2. NEVER mention: subject/person/object (e.g., "Herman Munster", "a cat"), scene/location (e.g., "living room", "park").
3. Be specific but concise (describe what is happening, not who/where).
4. If no clear action, return "No clear action/behavior".

EXAMPLES:
- Correct: "Speaking with a serious expression and hand gestures."
- Incorrect: "Herman Munster is speaking in a living room." (mentions subject and scene)
- Incorrect: "A man walking in the park." (mentions subject and scene)

Time range of segment: {segment['start_time']:.1f}s to {segment['end_time']:.1f}s"""
        
        logging.debug(f"分段{i+1}的描述Prompt：")
        logging.debug("-" * 30)
        logging.debug(prompt)
        logging.debug("-" * 30)
        
        msgs = [{'role': 'user', 'content': [representative_frame, prompt]}]
        params = {
            "use_image_id": False,
            "max_slice_nums": 1,
            "temperature": 0.2,
            "max_new_tokens": 100
        }
        
        with torch.no_grad():
            try:
                logging.debug(f"调用大模型生成分段{i+1}描述，参数：{params}")
                desc = model.chat(image=None, msgs=msgs, tokenizer=tokenizer, **params)
                
                logging.debug(f"分段{i+1}描述 - 原始输出：{desc}")
                
                clean_desc = desc.strip()
                clean_desc = re.sub(r'^Note:.*|^Explanation:.*', '', clean_desc).strip()
                
                logging.debug(f"分段{i+1}描述 - 清理后：{clean_desc}")
                
                descriptions.append(clean_desc)
            except Exception as e:
                logging.error(f"生成分段{i+1}的{attribute}描述失败：{str(e)}", exc_info=True)
                err_desc = f"No {attribute} description available for segment {i+1}"
                descriptions.append(err_desc)
                logging.debug(f"分段{i+1}描述 - 错误替代：{err_desc}")
    
    logging.debug(f"\n{attribute}属性描述生成完成，共{len(descriptions)}条")
    for i, desc in enumerate(descriptions):
        logging.debug(f"  分段{i+1}：{desc}")
    
    return descriptions

def process_video_by_attributes(video_path, claim, model, tokenizer):
    logging.info("\n" + "="*60)
    logging.info("开始处理视频和Claim")
    logging.info(f"视频路径：{video_path}")
    logging.info(f"Claim：{claim}")
    logging.info("="*60)
    
    # 1. 提取视频帧
    frames, fps = extract_video_frames(video_path)
    if not frames:
        logging.error("未能提取视频帧，终止处理")
        return {}
    
    # 2. 拆分claim为属性维度
    subject_claim, scene_claim, action_claim = split_claim_by_attributes(claim, model, tokenizer)
    attribute_claims = {
        "Subject": subject_claim,
        "Scene": scene_claim,
        "Action": action_claim
    }
    logging.info(f"\nClaim最终拆分结果：{attribute_claims}")
    
    # 3. 按每个属性对视频进行分段并生成描述
    attribute_results = {}
    target_attributes = ["Subject", "Scene", "Action"]
    for attribute in target_attributes:
        logging.info(f"\n" + "-"*50)
        logging.info(f"开始处理{attribute}属性")
        logging.info("-"*50)
        
        segments = segment_video_by_attribute(frames, attribute, model, tokenizer)
        logging.info(f"{attribute}属性分段完成：共{len(segments)}个分段")
        
        descriptions = generate_attribute_descriptions(segments, attribute, model, tokenizer)
        logging.info(f"{attribute}属性描述生成完成：共{len(descriptions)}条")
        
        attribute_results[attribute] = {
            "segments": segments,
            "descriptions": descriptions,
            "claim_attribute": attribute_claims[attribute],
            "match_candidates": [
                {"segment_info": f"{seg['start_time']:.1f}s-{seg['end_time']:.1f}s", 
                 "video_description": desc,
                 "claim_description": attribute_claims[attribute]}
                for seg, desc in zip(segments, descriptions)
            ]
        }
    
    logging.info("\n" + "="*60)
    logging.info("所有属性处理完成")
    logging.info("="*60)
    
    # 打印最终结果概览
    logging.debug("\n最终结果概览：")
    for attr, res in attribute_results.items():
        logging.debug(f"\n{attr}属性：")
        logging.debug(f"  Claim对应属性：{res['claim_attribute']}")
        logging.debug(f"  分段数量：{len(res['segments'])}")
        for i, candidate in enumerate(res["match_candidates"]):
            logging.debug(f"    分段{i+1} {candidate['segment_info']}:")
            logging.debug(f"      视频描述：{candidate['video_description']}")
            logging.debug(f"      Claim描述：{candidate['claim_description']}")
    
    return attribute_results

# 使用示例
if __name__ == "__main__":
    model, tokenizer = load_model()
    video_path = "/home/yinzihang/test_video/25325203.mp4"
    claim = "A video shows a genuine clip from the show \"The Munsters\" in which Herman Munster says: \"The lesson I want you to learn is it doesn't matter what you look like ... what does matter is the size of your heart and the strength of your character.\""
    results = process_video_by_attributes(video_path, claim, model, tokenizer)
    
    # 终端打印最终结果
    print("\n" + "="*80)
    print("最终处理结果（终端概览）")
    print("="*80)
    for attr, res in results.items():
        print(f"\n【{attr}属性】")
        print(f"  Claim中的{attr}：{res['claim_attribute']}")
        print(f"  分段数量：{len(res['segments'])}")
        for i, candidate in enumerate(res["match_candidates"]):
            print(f"\n  分段{i+1} - {candidate['segment_info']}")
            print(f"    视频描述：{candidate['video_description']}")
            print(f"    Claim描述：{candidate['claim_description']}")
    print("\n" + "="*80)
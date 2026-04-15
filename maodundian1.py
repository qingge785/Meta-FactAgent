import os
import json
import torch
import logging
import numpy as np
from PIL import Image
from decord import VideoReader, cpu
from transformers import AutoModel, AutoTokenizer

# 1. 引入配置
from Config import MODEL_CONFIG

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class VideoFactCheckingSystem:
    def __init__(self, gpu_id="2"):
        self.gpu_id = gpu_id
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # --- 加载 MiniCPM-V 模型 ---
        logging.info(">>> 正在加载 MiniCPM-V 模型...")
        model_path = MODEL_CONFIG['video_lmm']['local_model_path']
        self.vlm_model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            attn_implementation='sdpa', 
            torch_dtype=torch.bfloat16
        ).eval().cuda()
        self.vlm_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        logging.info(">>> 系统初始化完成。")

    def get_input_from_json(self, video_filename, json_dir):
        """适配提供的 JSON 结构提取数据"""
        base_name = os.path.splitext(video_filename)[0]
        json_path = os.path.join(json_dir, f"{base_name}.json")
        
        if not os.path.exists(json_path):
            logging.error(f"找不到 JSON 文件: {json_path}")
            return None, None, None
            
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        claim = data.get("claim", "")
        video_info = data.get("Video_information", {})
        
        # 对应你提供的字段名
        description = video_info.get("Video_descriptor", "")
        transcript = video_info.get("video_transcript", "")
        
        return claim, description, transcript

    def classify_video_type(self, video_path):
        """判断视频类型：新闻/访谈 vs 场景变化"""
        vr = VideoReader(video_path, ctx=cpu(0))
        indices = [0, len(vr)//2, len(vr)-1]
        frames = [Image.fromarray(f.astype('uint8')) for f in vr.get_batch(indices).asnumpy()]
        
        prompt = ("Analyze these frames. Is this an 'Interview/News' (someone talking to camera/mic) "
                  "or a 'Dynamic Scene' (music video, scenery, events)? "
                  "Answer only 'Interview' or 'Scene'.")
        
        msgs = [{'role': 'user', 'content': frames + [prompt]}]
        with torch.no_grad():
            res = self.vlm_model.chat(image=None, msgs=msgs, tokenizer=self.vlm_tokenizer, max_slice_nums=1)
        
        return "interview" if "Interview" in res else "scene"

    # def perform_fact_check(self, claim, evidence, evidence_type_name):
    #     """核心核查：寻找矛盾点"""
    #     if not evidence or evidence.strip() == "":
    #         return f"Error: No {evidence_type_name} provided to verify the claim."

    #     prompt = f"""
    #     Role: Fact-Checking Expert
        
    #     Verification Target:
    #     - Claim: "{claim}"
    #     - Evidence ({evidence_type_name}): "{evidence}"

    #     Task: 
    #     Does the Evidence support or contradict the Claim? 
    #     If the evidence is about the same topic but says something different, identify it as a "Contradiction".
    #     If the evidence does not mention the core elements of the claim at all, identify it as "No Mention/Unverifiable".
        
    #     Output:
    #     1. Conflict Points: (if any)
    #     2. Verdict: (Contradictory / Consistent / Not Mentioned)
    #     3. Reason: (Brief explanation)
    #     """
        
    #     msgs = [{'role': 'user', 'content': prompt}]
    #     with torch.no_grad():
    #         res = self.vlm_model.chat(image=None, msgs=msgs, tokenizer=self.vlm_tokenizer)
    #     return res

    def perform_fact_check(self, claim, evidence, evidence_type_name):
            """
            核心核查逻辑：根据用户定义的三个矛盾点维度进行推理
            """
            if not evidence or evidence.strip() == "":
                return "Error: Evidence content is empty."

            prompt = f"""你是一名专业的事实核查员。请对比【声明】和【证据】，并给出核查分类。

            【判定准则】
            1. 直接矛盾点 (Direct Conflict): 声明与证据事实直接冲突。
            2. 间接矛盾点 (Indirect Conflict): 逻辑推导后发现不一致。
            3. 缺失矛盾点 (Missing Conflict): 证据中未提及声明的关键内容（如机构、奖项、特定事件）。
            4. 一致 (Consistent): 证据完全支持声明。

            【输入数据】
            - 声明: "{claim}"
            - 证据 ({evidence_type_name}): "{evidence}"

            【输出任务】
            请直接按照以下格式输出结果，不要输出任何解释说明、不要重复准则、不要重复输入数据：

            1. 类型：[请从上述四种类型中选一]
            2. 冲突点：[描述具体缺失或矛盾的内容]
            3. 判决：[矛盾 / 未证实（缺失）/ 一致]
            4. 原因：[简要说明理由]
            """
                    
            msgs = [{'role': 'user', 'content': prompt}]
            with torch.no_grad():
                try:
                    # 这种方式能有效减少复读
                    res = self.vlm_model.chat(image=None, msgs=msgs, tokenizer=self.vlm_tokenizer)
                            
                    # 最后的保险：如果模型还是复读了，我们用代码截取最后一部分
                    if "1. 类型：" in res:
                        res = res.split("1. 类型：")[-1]
                        res = "1. 类型：" + res
                    return res
                except Exception as e:
                    return f"分析失败: {str(e)}"                   

    def process_single_video(self, v_file, video_dir, json_in_dir, result_out_dir):
        v_path = os.path.join(video_dir, v_file)
        if not os.path.exists(v_path): return

        # 1. 提取数据
        claim, descriptor, transcript = self.get_input_from_json(v_file, json_in_dir)
        if not claim: return

        # 2. 判断视频类型
        v_type = self.classify_video_type(v_path)
        logging.info(f">>> 视频: {v_file} | 判定类型: {v_type}")

        # 3. 根据类型选择证据逻辑
        if v_type == "interview":
            # 如果是新闻类，优先用音频文本
            if transcript and transcript.strip():
                selected_evidence = transcript
                e_label = "Video Transcript (ASR)"
            else:
                # 保底逻辑：如果判定为新闻但没有音频文本，则使用描述并记录
                selected_evidence = descriptor
                e_label = "Video Descriptor (Fallback)"
                logging.warning(f"判定为新闻类但 Transcript 为空，使用 Descriptor。")
        else:
            # 场景变化类：使用视频描述
            selected_evidence = descriptor
            e_label = "Video Descriptor"

        # 4. 执行核查推理
        analysis = self.perform_fact_check(claim, selected_evidence, e_label)

        # 5. 保存结果
        base_name = os.path.splitext(v_file)[0]
        video_folder = os.path.join(result_out_dir, base_name)
        os.makedirs(video_folder, exist_ok=True)
        
        result_json = {
            "claim": claim,
            "video_type_detected": v_type,
            "evidence_used_type": e_label,
            "evidence_content_used": selected_evidence,
            "fact_check_analysis": analysis
        }
        
        save_path = os.path.join(video_folder, f"{base_name}_result.json")
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(result_json, f, indent=4, ensure_ascii=False)
        
        logging.info(f"核查结果已保存至: {save_path}")

# ============== 主入口 ==============
if __name__ == "__main__":
    VIDEO_INPUT_DIR = "/home/yinzihang/test_video"
    INPUT_JSON_DIR = "/home/yinzihang/test_output"
    FINAL_OUTPUT_DIR = "/home/yinzihang/fact_check_results_final"

    system = VideoFactCheckingSystem(gpu_id="2")

    # 指定测试视频名
    test_video = "2249801.mp4" 

    system.process_single_video(
        v_file=test_video,
        video_dir=VIDEO_INPUT_DIR,
        json_in_dir=INPUT_JSON_DIR,
        result_out_dir=FINAL_OUTPUT_DIR
    )
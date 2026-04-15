# 将视频特性抽象化，用于在经验池中搜索。

import json
import logging
import re
from collections import Counter
import numpy as np
from LLM_Call import qwen_analysis, extract_complete_json, get_embedding

class StrategyExtractor:
    def __init__(self):
        """
        核心任务：根据 3MFact 提取的原始信息，生成“视频性格剖析”并转化为向量。
        """
        # 定义你设定的 7 个核心抽象维度
        self.dimensions = [
            "Video Type",          # 视频类型 (如：新闻、个人录像、演讲)
            "Claim Type",          # 主张类型 (如：数据引用、因果推断、言论引用)
            "Domain",              # 领域 (如：金融、政治、医疗、科技)
            "Entities",            # 实体 (涉及的人物、机构、地点)
            "Information Entropy", # 语义信息熵 (信息密度：高/中/低)
            "Potential Conflicts", # 潜在冲突点 (如：利益冲突、政治敏感点)
            "Emotional Tone"       # 情感基调 (如：中性、煽动性、权威、讽刺)
        ]

    def _calculate_physical_entropy(self, text):
        """
        物理层面的信息熵计算：通过词汇多样性衡量文本的信息密度。
        """
        if not text: return 0.0
        words = re.findall(r'\w+', text.lower())
        if not words: return 0.0
        word_counts = Counter(words)
        total_words = len(words)
        # 计算香农熵
        entropy = -sum((count/total_words) * np.log2(count/total_words) for count in word_counts.values())
        return round(float(entropy), 2)

    def extract_strategic_profile(self, claim, video_descriptor, video_info=None):
        """
        利用推理模型 (qwen-max/plus) 将视频信息抽象化。
        video_info 改为可选参数
        """
        v_info = video_info if video_info else {}
        
        prompt = f"""
{{
  "Task": "Analyze the characteristic fingerprint of this fact-checking case across 7 dimensions.",
  "Context": {{
    "Claim": "{claim}",
    "Video_Background_Info": {json.dumps(v_info, ensure_ascii=False)},
    "Video_Content_Description": "{video_descriptor}"
  }},
  "Target_Dimensions": {json.dumps(self.dimensions)},
  "Requirement": "Extract a concise keyword-based summary for each dimension. Focus on the nature of the information, not the truthfulness.",
  "Output_Format": {{
    "Profile": {{
      "Video Type": "Concise category",
      "Claim Type": "Concise category",
      "Domain": "Specific domain",
      "Entities": "List key entities",
      "Information Entropy": "High/Medium/Low with brief reason",
      "Potential Conflicts": "Key sensitive points",
      "Emotional Tone": "Dominant tone"
    }}
  }}
}}
"""
        logging.info("Step 1: LLM is analyzing video strategic profile...")
        # 使用较低的 temperature (0.1) 保证分类的稳定性
        raw_response = qwen_analysis(prompt, temperature=0.1)
        
        # 提取并解析 JSON
        profile_data = extract_complete_json(raw_response)
        
        # 保底处理
        if not profile_data or "Profile" not in profile_data:
            logging.error("Failed to extract structured profile. Using raw fallback.")
            return {"raw_summary": raw_response[:200]}
            
        profile = profile_data["Profile"]
        
        # 增加物理熵指标作为参考
        profile["Physical_Entropy_Value"] = self._calculate_physical_entropy(video_descriptor)
        
        return profile

    def generate_vector(self, profile):
        """
        将 Profile 转化为用于检索的向量。
        """
        summary_text = (
            f"A {profile.get('Video Type')} video in the {profile.get('Domain')} domain. "
            f"The claim is a {profile.get('Claim Type')} involving {profile.get('Entities')}. "
            f"Tone is {profile.get('Emotional Tone')} with {profile.get('Potential Conflicts')} conflicts. "
            f"Information density is {profile.get('Information Entropy')}."
        )
        
        logging.info("Step 2: Converting profile to embedding vector...")
        vector = get_embedding(summary_text)
        return vector

    def process(self, claim, video_descriptor, video_info=None):
        """
        对外接口：video_info 改为可选
        """
        try:
            # 1. 语义抽象化
            profile = self.extract_strategic_profile(claim, video_descriptor, video_info)
            
            # 2. 向量化
            vector = self.generate_vector(profile)
            
            logging.info(f"Extractor Success: Profile={profile.get('Domain')} | Vector_Dim={len(vector)}")
            return {
                "profile": profile,
                "vector": vector
            }
        except Exception as e:
            logging.error(f"StrategyExtractor Process Error: {str(e)}")
            return None
        
if __name__ == "__main__":

    # 1. 准备模拟测试数据 (删除了 video_info)
    test_claim = "Drinking hot lemon water every day can completely eliminate all cancer cells in the human body."
    
    test_video_descriptor = """
    A woman wearing a white coat, looking like a professional nutritionist, 
    speaks excitedly to the camera. There are dramatic animations of lemon juice 
    attacking cancer cells. Huge red subtitles say 'NO MORE CANCER'. 
    She claims doctors are hiding this truth. The video quality is medium, 
    common for viral social media posts.
    """

    # 2. 初始化并运行
    print("\n" + " STARTING STRATEGY EXTRACTION TEST (No Video Info) ".center(60, "="))
    extractor = StrategyExtractor()
    # 调用时不再需要传入 video_info
    result = extractor.process(test_claim, test_video_descriptor)

    # 3. 打印结果
    if result:
        print("\n" + "[ 1. STRATEGIC PROFILE ]".center(60, "-"))
        print(json.dumps(result['profile'], indent=4, ensure_ascii=False))

        print("\n" + "[ 2. VECTOR INFO ]".center(60, "-"))
        vector = result['vector']
        print(f"Vector Dimensions: {len(vector)}")
        print(f"Vector Preview (first 5): {vector[:5]}")
        print("\n" + " TEST COMPLETED ".center(60, "="))
    else:
        print("\n[!] Error: Result is empty. Check your API settings in Config.py.")
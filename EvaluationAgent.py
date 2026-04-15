

#负责对核查结果打分，并总结“成功经验”或“失败教训”。

import json
import logging
from LLM_Call import qwen_analysis, extract_complete_json

class EvaluationAgent:
    def __init__(self, model_name="qwen-max"):
        """
        model_name: 建议使用最强模型（如 qwen-max）进行复盘，
        因为复盘需要比执行更高的逻辑抽象能力。
        """
        self.model_name = model_name

    def evaluate_and_learn(self, claim, video_info, process_logs, final_result):
        """
        复盘核查过程并生成经验包。
        claim: 原始主张
        video_info: 视频背景信息
        process_logs: 包含所有轮次的 Question, Answer, Evidence 的日志
        final_result: 最终判定的结果 (Veracity, Rationale)
        """
        
        # 整理核查日志，方便 LLM 阅读
        formatted_logs = self._format_logs(process_logs)

        prompt = f"""
{{
  "Role": "Senior Fact-Check Auditor & Strategy Optimizer",
  "Task": "Review the following fact-checking case and extract successful strategies and lessons learned.",
  "Case_Data": {{
    "Claim": "{claim}",
    "Video_Context": {json.dumps(video_info, ensure_ascii=False)},
    "Process_Log": {json.dumps(formatted_logs, ensure_ascii=False)},
    "Final_Judgement": {json.dumps(final_result, ensure_ascii=False)}
  }},
  "Evaluation_Criteria": [
    "1. Efficiency: Were the questions direct and effective?",
    "2. Evidence_Hit_Rate: Did the search queries lead to the 'smoking gun' evidence?",
    "3. Logical_Consistency: Is the final rationale strongly supported by the gathered evidence?",
    "4. Visual_Awareness: Did the model correctly interpret video details or was it misled by the transcript?"
  ],
  "Output_Requirement": "Synthesize a strategy package that will guide future agents facing similar cases.",
  "Output_Format": {{
    "score": "Integer (0-10) reflecting the overall process quality",
    "optimized_prompt": "A refined 'System Instruction' or 'Thinking Guide' for similar cases",
    "avoidance_tips": "Crucial pitfalls to avoid (e.g., 'Don't ignore the metadata', 'The transcript may be sarcastic')",
    "key_steps": ["Step 1: ...", "Step 2: ..."],
    "analysis": "Briefly explain why this strategy was effective or where it failed"
  }}
}}
"""
        logging.info("EvaluationAgent: Reviewing the case and refining strategies...")
        
        # 调用最强模型进行深度复盘
        raw_response = qwen_analysis(prompt, model_name=self.model_name, temperature=0.2)
        
        # 提取经验包 JSON
        strategy_package = extract_complete_json(raw_response)
        
        if not strategy_package or "score" not in strategy_package:
            logging.error("EvaluationAgent failed to generate a valid strategy package. Using default.")
            return self._get_default_package()
            
        logging.info(f"复盘完成！得分: {strategy_package.get('score')} | 总结了 {len(strategy_package.get('key_steps', []))} 条关键步骤。")
        return strategy_package

    def _format_logs(self, process_logs):
        """
        将杂乱的 3MFact 运行日志转化为清晰的 QA 列表。
        """
        formatted = []
        # 假设日志格式为字典，包含 Initial_Question 和 Follow_Up 节点
        for key, value in process_logs.items():
            if "Question" in str(key):
                qa_pair = {
                    "Step": key,
                    "Question": value.get("Question", ""),
                    "Answer": value.get("Answer", ""),
                    "Confidence": value.get("Confidence", "")
                }
                formatted.append(qa_pair)
        return formatted

    def _get_default_package(self):
        """保底策略包"""
        return {
            "score": 5,
            "optimized_prompt": "Follow the standard multi-modal verification steps.",
            "avoidance_tips": "Cross-check vision and audio carefully.",
            "key_steps": ["Step 1: Analyze visual cues", "Step 2: External search"],
            "analysis": "Default strategy due to evaluation failure."
        }
import os
import warnings
import torch
import re
import penman
import amrlib
from sentence_transformers import SentenceTransformer, util

warnings.filterwarnings("ignore")

class AMRExRanker:
    def __init__(self, model_path="/home/yinzihang/model_parse_xfm_bart_large-v0_1_0", gpu_id="2"):
        # 设置 GPU 环境
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lambda_weight = 0.4
        
        print(f">>> [AMR] 正在加载 SBERT 和 AMR 模型 (设备: {self.device})...")
        # 加载 SBERT 模型
        self.sbert_model = SentenceTransformer('all-MiniLM-L6-v2').to(self.device)
        # 加载 AMR 解析器
        self.amr_parser = amrlib.load_stog_model(model_dir=model_path)
        # 缓存，减少重复计算
        self.sbert_cache = {}

    def _get_triples(self, text):
        """
        将文本解析为 AMR 图并提取 (Subject, Relation, Object) 三元组
        """
        if not text.strip(): return []
        try:
            res = self.amr_parser.parse_sents([text])
            if not res or not res[0]: return []
            graph = penman.decode(res[0])
            # 建立实例映射 (例如 z / boy -> {'z': 'boy'})
            instance_map = {s: str(o) for s, r, o in graph.triples if r == ":instance"}
            # 提取非 instance 的关系三元组
            return [(instance_map.get(s, s), str(r), instance_map.get(o, o)) 
                    for s, r, o in graph.triples if r != ":instance"]
        except Exception:
            return []

    def _get_sbert_sim(self, sent1, sent2):
        """
        计算两个完整句子的 SBERT 语义相似度 (用于 AMR 解析失败时的兜底)
        """
        try:
            # 编码句子
            emb1 = self.sbert_model.encode(sent1, convert_to_tensor=True)
            emb2 = self.sbert_model.encode(sent2, convert_to_tensor=True)
            # 计算余弦相似度
            cosine_score = util.cos_sim(emb1, emb2)
            return cosine_score.item()
        except Exception as e:
            # print(f"SBERT Similarity Calculation Error: {e}")
            return 0.0

    def _score(self, t1, t2):
        """
        计算两个 AMR 三元组之间的相似度得分
        """
        # 1. 结构匹配：Subject, Relation, Object 位置完全一致的比例
        struct = sum(1 for i in range(3) if t1[i] == t2[i]) / 3.0
        
        # 2. 语义匹配：将三元组拼接成短语进行语义比较
        s1, s2 = " ".join(t1).replace(':', ''), " ".join(t2).replace(':', '')
        
        if s1 not in self.sbert_cache:
            self.sbert_cache[s1] = self.sbert_model.encode(s1, convert_to_tensor=True)
        if s2 not in self.sbert_cache:
            self.sbert_cache[s2] = self.sbert_model.encode(s2, convert_to_tensor=True)
            
        cosine = util.cos_sim(self.sbert_cache[s1], self.sbert_cache[s2]).item()
        
        # 加权融合
        return self.lambda_weight * struct + (1 - self.lambda_weight) * cosine

    def get_top_3_sentences(self, claim, description):
        """
        核心接口：从视频描述中提取与 Claim 逻辑最相关的 Top 3 句子
        """
        if not description or not description.strip():
            return "No description provided", "", ""

        # 1. 智能断句逻辑 (支持中英文，防止误切缩写和网址)
        # 规则：匹配标点后，如果后面跟着大写字母、中文或结尾，则断句
        raw_sentences = re.split(r'(?<=[.!?。！？])(?=[A-Z\u4e00-\u9fa5]|$)', description)
        
        # 2. 清洗与碎片合并（保护 U.S.A. 这种缩写）
        clean_sentences = []
        temp_buffer = ""
        for s in raw_sentences:
            s_strip = s.strip()
            if not s_strip: continue
            
            # 如果碎片太短且以点结尾，可能是缩写，存入 buffer
            if len(s_strip) < 4 and s_strip.endswith('.'):
                temp_buffer += s_strip
            else:
                full_sent = temp_buffer + s_strip
                temp_buffer = ""
                if len(full_sent) > 3:
                    clean_sentences.append(full_sent)
        
        if temp_buffer:
            clean_sentences.append(temp_buffer)

        if not clean_sentences:
            return "No valid evidence sentences found", "", ""

        # 3. 解析 Claim 的逻辑三元组
        ct = self._get_triples(claim)
        
        # 4. 计算得分
        scored_list = []
        for sent in clean_sentences:
            # A. 如果 Claim 无法解析出逻辑结构
            if not ct:
                score = self._get_sbert_sim(claim, sent)
                scored_list.append((sent, score))
                continue

            # B. 尝试解析候选句的逻辑结构
            st = self._get_triples(sent)
            
            if not st:
                # 兜底：如果候选句无法解析出三元组，使用纯 SBERT 相似度 (给予一定权重折扣)
                score = self._get_sbert_sim(claim, sent) * 0.5
                scored_list.append((sent, score))
            else:
                # C. 正常的 AMR 逻辑匹配打分
                total_match_score = 0
                for c_triple in ct:
                    # 对于 Claim 中的每个三元组，在句子中找最匹配的一个
                    matches = [self._score(c_triple, s_triple) for s_triple in st]
                    best_match = max(matches) if matches else 0
                    total_match_score += best_match
                
                # 计算平均覆盖分
                avg_score = total_match_score / len(ct)
                scored_list.append((sent, avg_score))

        # 5. 排序（按得分从高到低）
        scored_list.sort(key=lambda x: x[1], reverse=True)
        
        # 6. 提取与填充 Top 3
        top_results = []
        for i in range(min(3, len(scored_list))):
            top_results.append(scored_list[i][0])
            
        while len(top_results) < 3:
            top_results.append("")
            
        return top_results[0], top_results[1], top_results[2]

# 测试代码
if __name__ == "__main__":
    # 请确保路径正确
    MODEL_PATH = "/home/yinzihang/model_parse_xfm_bart_large-v0_1_0"
    ranker = AMRExRanker(model_path=MODEL_PATH, gpu_id="2")
    
    test_c = "Obama snubbed the funeral to play golf."
    test_d = "The video shows Obama speaking at a summit. Then he is seen walking to a golf course. It is reported that he skipped the funeral service."
    
    s1, s2, s3 = ranker.get_top_3_sentences(test_c, test_d)
    print(f"Top 1: {s1}")
    print(f"Top 2: {s2}")
    print(f"Top 3: {s3}")
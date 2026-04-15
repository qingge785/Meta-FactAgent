import json
import os
import numpy as np
import logging
import uuid
from datetime import datetime
from LLM_Call import get_embedding

class MemoryManager:
    def __init__(self, storage_path="experience_pool.json", max_capacity=50):
        """
        max_capacity: 经验池容量。测试时我们设大一点，防止触发遗忘。
        """
        self.storage_path = storage_path
        self.max_capacity = max_capacity
        
        # 遗忘权重逻辑 (代码中保留)
        self.weights = {"quality": 0.4, "frequency": 0.3, "recency": 0.3}
        
        if os.path.dirname(self.storage_path):
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            
        self.memory = self.load_memory()
        self.global_counter = self._initialize_counter()

    def _initialize_counter(self):
        if not self.memory: return 0
        return max([m.get('stats', {}).get('last_used_index', 0) for m in self.memory])

    def load_memory(self):
        if os.path.exists(self.storage_path):
            with open(self.storage_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []

    def save(self):
        with open(self.storage_path, 'w', encoding='utf-8') as f:
            json.dump(self.memory, f, ensure_ascii=False, indent=4)

    def cosine_similarity(self, vec1, vec2):
        v1, v2 = np.array(vec1), np.array(vec2)
        norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0: return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))

    def retrieve(self, current_vector, threshold=0.75):
        """
        匹配功能测试的核心：寻找最相似的策略
        """
        if not self.memory: return None
        best_match, max_sim = None, -1.0
        for entry in self.memory:
            sim = self.cosine_similarity(current_vector, entry['vector'])
            if sim > max_sim:
                max_sim, best_match = sim, entry

        if max_sim >= threshold:
            logging.info(f">>> [匹配成功] 相似度得分: {max_sim:.4f}")
            best_match['stats']['usage_count'] += 1
            best_match['stats']['last_used_index'] = self.global_counter
            return best_match
        
        logging.info(f">>> [匹配失败] 最高相似度仅为: {max_sim:.4f}")
        return None

    def add_or_update(self, vector, profile, strategy_package):
        self.global_counter += 1
        best_sim, best_idx = -1.0, -1
        for i, entry in enumerate(self.memory):
            sim = self.cosine_similarity(vector, entry['vector'])
            if sim > best_sim:
                best_sim, best_idx = sim, i

        # 相似度极高则视为同一类策略的“进化”
        if best_sim > 0.85:
            logging.info(f">>> [合并更新] 发现极高相似度({best_sim:.4f})，策略进化...")
            match = self.memory[best_idx]
            match['stats']['avg_quality'] = (match['stats']['avg_quality'] * 0.7) + (strategy_package['score'] * 0.3)
            match['vector'] = (np.array(match['vector']) * 0.8 + np.array(vector) * 0.2).tolist()
            match['stats']['last_used_index'] = self.global_counter
        else:
            new_entry = {
                "id": str(uuid.uuid4())[:8],
                "vector": vector,
                "profile": profile,
                "strategy": strategy_package,
                "stats": {
                    "avg_quality": strategy_package.get('score', 5.0),
                    "usage_count": 1,
                    "last_used_index": self.global_counter
                }
            }
            self.memory.append(new_entry)

        self.apply_forgetting() # 逻辑保留，但测试时通过设置容量避免触发
        self.save()

    def apply_forgetting(self):
        """遗忘逻辑 (Survival Score 计算)"""
        if len(self.memory) <= self.max_capacity:
            return

        for entry in self.memory:
            q = entry['stats']['avg_quality'] / 10.0
            f = min(entry['stats']['usage_count'] / 10.0, 1.0)
            r = np.exp(-(self.global_counter - entry['stats']['last_used_index']) / 20.0)
            entry['survival'] = self.weights['quality']*q + self.weights['frequency']*f + self.weights['recency']*r
        
        self.memory.sort(key=lambda x: x['survival'], reverse=True)
        self.memory = self.memory[:self.max_capacity]
        for entry in self.memory: entry.pop('survival', None)

# ==========================================
# 本次测试：仅测画像匹配 (Embedding Matching)
# ==========================================
if __name__ == "__main__":

    # 0. 初始化管理器，设置大容量防止干扰匹配测试
    test_file = "match_test_pool.json"
    if os.path.exists(test_file): os.remove(test_file)
    mgr = MemoryManager(storage_path=test_file, max_capacity=100)

    print("\n1. 存入一个特定的画像经验：【医疗类+煽动性+大蒜治病】")
    profile_1 = "Domain: Healthcare. VideoType: Social Media. Tone: Inflammatory. Claim: Garlic cures virus."
    vec_1 = get_embedding(profile_1)
    strategy_1 = {"score": 9, "optimized_prompt": "Check medical peer-reviews.", "avoidance_tips": "Ignore anecdotes."}
    mgr.add_or_update(vec_1, profile_1, strategy_1)

    print("\n2. 测试【高相似度匹配】：输入内容不同但画像相近的案例 (柠檬治癌)")
    # 虽然内容是大蒜vs柠檬，但画像特征（医疗、煽动、社交视频）非常接近
    profile_2 = "Domain: Medical. VideoType: Short Video. Tone: Excited. Claim: Lemon water cure."
    vec_2 = get_embedding(profile_2)
    
    hit = mgr.retrieve(vec_2, threshold=0.7)
    if hit:
        print(f"\n[成功] 命中相似经验！ID: {hit['id']}")
        print(f"找回的避坑指南: {hit['strategy']['avoidance_tips']}")
    else:
        print("\n[失败] 未能匹配到相似案例。")

    print("\n3. 测试【不相关匹配】：输入一个完全不同画像的案例 (金融预测)")
    profile_3 = "Domain: Finance. VideoType: News Report. Tone: Neutral. Claim: Stock market crash."
    vec_3 = get_embedding(profile_3)
    
    miss = mgr.retrieve(vec_3, threshold=0.7)
    if not miss:
        print("\n[成功] 逻辑正确：金融类案例未匹配到医疗类经验。")
    else:
        print("\n[错误] 发生了误匹配。")
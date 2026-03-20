"""
评估指标模块

提供多种 NLP 评估指标的实现，包括：
- ROUGE (Recall-Oriented Understudy for Gisting Evaluation)
- BLEU (Bilingual Evaluation Understudy)
- F1 Score
- Accuracy
- METEOR
- chrF

使用混合方案：优先使用现有评估库，没有时自实现。
"""
import logging
import re
import string
import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union


class MetricBase(ABC):
    """评估指标基类"""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    @abstractmethod
    def evaluate(
        self,
        response: str,
        reference: str,
        instruction: Optional[str] = None
    ) -> Union[float, Dict[str, float]]:
        pass
    
    def evaluate_batch(
        self,
        responses: List[str],
        references: List[str],
        instructions: Optional[List[str]] = None
    ) -> Union[float, Dict[str, float]]:
        scores = []
        instr_list = instructions if instructions is not None else [None] * len(responses)
        if len(instr_list) < len(responses):
            instr_list.extend([None] * (len(responses) - len(instr_list)))
        
        for i, (resp, ref) in enumerate(zip(responses, references)):
            instr = instr_list[i]
            result = self.evaluate(resp, ref, instr)
            scores.append(result)
        
        if not scores:
            return {"score": 0.0}
        avg_result = {}
        all_keys = set()
        for score_dict in scores:
            all_keys.update(score_dict.keys())
        
        for key in all_keys:
            valid_scores = [s.get(key, 0) for s in scores if key in s]
            avg_result[key] = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
        
        return avg_result
    
    def get_display_score(self, result: Dict[str, float], metric_name: str) -> float:
        """根据指标名称从评估结果中提取用于展示的主键值"""
        if not isinstance(result, dict):
            return 0.0

        key_mapping = {
            "rouge": "f1",          
            "bleu": "bleu",         
            "f1": "f1",             
            "accuracy": "accuracy", 
            "meteor": "meteor",     
            "chrf": "chrf",         
        }

        display_key = None
        for prefix, key in key_mapping.items():
            if metric_name.startswith(prefix):
                display_key = key
                break

        if display_key is None:
            display_key = "score"

        return result.get(display_key, 0.0)


class RougeMetric(MetricBase):
    """ROUGE 评估指标"""
    
    def __init__(self, metric_type: str = "rouge-1"):
        self.metric_type = metric_type
        self._rouge = None
        self._jieba = None
        self._try_import()
        
        super().__init__(
            name=metric_type,
            description=f"ROUGE 评估指标 ({metric_type})，衡量生成文本与参考答案的 n-gram 重叠率"
        )
    
    def _try_import(self):
        """尝试导入 rouge-chinese 和 jieba"""
        try:
            from rouge_chinese import Rouge
            self._rouge = Rouge()
            logging.info("使用 rouge-chinese 库计算 ROUGE 指标")
        except ImportError:
            self._rouge = None
            logging.warning("未找到 rouge-chinese 库，将使用自实现算法")
        
        try:
            import jieba
            self._jieba = jieba
            # 确保 jieba 词典已加载
            self._jieba.initialize()
            logging.info("使用 jieba 进行中文分词")
        except ImportError:
            self._jieba = None
            logging.warning("未找到 jieba 库，中文分词将按字符分割")
    
    def _is_chinese(self, text: str) -> bool:
        """检测文本是否包含中文"""
        return bool(re.search(r'[\u4e00-\u9fff]', text))
    
    def _tokenize_to_list(self, text: str) -> List[str]:
        """
        分词处理 - 与 rouge-chinese 完全一致
        
        rouge-chinese 的使用方式：
        hypothesis = ' '.join(jieba.cut(hypothesis))
        然后内部用 hypothesis.split() 分割
        
        所以分词结果 = list(jieba.cut(text))
        """
        if self._jieba and self._is_chinese(text):
            # 中文：使用 jieba 分词，返回词列表
            # 注意：jieba.cut 返回生成器，list() 转换为列表
            return list(self._jieba.cut(text))
        else:
            # 英文：转为小写，按空格分词
            return text.lower().split()
    
    def evaluate(
        self,
        response: str,
        reference: str,
        instruction: Optional[str] = None
    ) -> Dict[str, float]:
        """计算 ROUGE 分数"""
        if not response or not reference:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        if self._rouge:
            return self._evaluate_with_rouge_chinese(response, reference)
        else:
            return self._evaluate_manual(response, reference)
    
    def _evaluate_with_rouge_chinese(
        self, 
        response: str, 
        reference: str
    ) -> Dict[str, float]:
        """使用 rouge-chinese 计算"""
        # 分词：必须和 rouge-chinese 示例完全一致
        # ' '.join(jieba.cut(text)) 生成空格分隔的字符串
        hypothesis = ' '.join(self._jieba.cut(response)) if self._jieba else response.lower()
        ref = ' '.join(self._jieba.cut(reference)) if self._jieba else reference.lower()
        
        # 检查空文本
        if len(hypothesis.split()) == 0 or len(ref.split()) == 0:
            result = {
                "rouge-1": {"f": 0.0, "p": 0.0, "r": 0.0},
                "rouge-2": {"f": 0.0, "p": 0.0, "r": 0.0},
                "rouge-l": {"f": 0.0, "p": 0.0, "r": 0.0}
            }
        else:
            scores = self._rouge.get_scores(hypothesis, ref)
            result = scores[0]
        
        # 映射 metric_type 到 result 的 key
        type_map = {
            "rouge-1": "rouge-1",
            "rouge-2": "rouge-2", 
            "rouge-l": "rouge-l"
        }
        rouge_type = type_map.get(self.metric_type, "rouge-1")
        
        score = result[rouge_type]
        # 乘以 100 转换为百分比
        return {
            "precision": score["p"] * 100,
            "recall": score["r"] * 100,
            "f1": score["f"] * 100
        }
    
    def _evaluate_manual(
        self, 
        response: str, 
        reference: str
    ) -> Dict[str, float]:
        """
        自实现 ROUGE 算法 - 作为后备方案
        注意：此实现必须与 rouge-chinese 的逻辑完全一致
        """
        # 分词：必须与 rouge-chinese 一致
        resp_tokens = self._tokenize_to_list(response)
        ref_tokens = self._tokenize_to_list(reference)
        
        if self.metric_type == "rouge-l":
            result = self._rouge_l_manual(resp_tokens, ref_tokens)
        else:
            n = 1 if self.metric_type == "rouge-1" else 2
            result = self._rouge_n_manual(resp_tokens, ref_tokens, n)
        
        # 乘以 100 转换为百分比
        return {k: v * 100 for k, v in result.items()}
    
    def _rouge_n_manual(
        self, 
        response: List[str], 
        reference: List[str], 
        n: int
    ) -> Dict[str, float]:
        """
        自实现 ROUGE-N - 必须与 rouge-chinese 完全一致
        
        rouge-chinese 的逻辑：
        1. 基于词级别 token（jieba 分词后的词）
        2. n-gram 是连续的 n 个词
        3. overlap 计算使用 clipped count
        """
        if not response or not reference:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        # 如果文本长度小于 n，无法计算 n-gram
        if len(response) < n or len(reference) < n:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        # 生成 n-gram（基于词的滑动窗口）
        def get_ngrams(words, n):
            return [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
        
        ref_ngrams = get_ngrams(reference, n)
        resp_ngrams = get_ngrams(response, n)
        
        if not ref_ngrams or not resp_ngrams:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        # 使用 Counter 计算每个 n-gram 的出现次数
        ref_counter = Counter(ref_ngrams)
        resp_counter = Counter(resp_ngrams)
        
        # 计算 overlap（clipped count）
        # 对于 response 中的每个 n-gram，取其在 reference 中出现次数的最小值
        overlap = 0
        for ngram, count in resp_counter.items():
            if ngram in ref_counter:
                overlap += min(count, ref_counter[ngram])
        
        # 计算 precision 和 recall
        # precision = overlap / len(resp_ngrams)  # 错误！应该用 unique 还是 total？
        # recall = overlap / len(ref_ngrams)
        
        # 注意：rouge-chinese 使用的是 total n-gram 数（包括重复），不是 unique 数
        # 但是 Counter 的 sum 是 total 数
        resp_total = sum(resp_counter.values())  # response 中所有 n-gram 的总数
        ref_total = sum(ref_counter.values())    # reference 中所有 n-gram 的总数
        
        precision = overlap / resp_total if resp_total > 0 else 0.0
        recall = overlap / ref_total if ref_total > 0 else 0.0
        
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {"precision": precision, "recall": recall, "f1": f1}
    
    def _rouge_l_manual(
        self, 
        response: List[str], 
        reference: List[str]
    ) -> Dict[str, float]:
        """
        自实现 ROUGE-L（基于最长公共子序列）- 词级别
        """
        if not response or not reference:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        m, n = len(reference), len(response)
        
        # 动态规划计算 LCS 长度
        # 使用滚动数组优化空间复杂度
        prev = [0] * (n + 1)
        curr = [0] * (n + 1)
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if reference[i-1] == response[j-1]:
                    curr[j] = prev[j-1] + 1
                else:
                    curr[j] = max(prev[j], curr[j-1])
            prev, curr = curr, prev  # 交换数组
        
        lcs_length = prev[n]
        
        precision = lcs_length / n if n > 0 else 0.0
        recall = lcs_length / m if m > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {"precision": precision, "recall": recall, "f1": f1}


class BleuMetric(MetricBase):
    """BLEU 评估指标"""
    
    def __init__(self, n_gram: int = 4):
        self.n_gram = n_gram
        self._bleu_lib = None
        self._try_import()
        
        super().__init__(
            name=f"bleu-{n_gram}",
            description=f"BLEU 评估指标 (BLEU-{n_gram})，衡量生成文本与参考答案的 n-gram 精确度"
        )
    
    def _try_import(self):
        """尝试导入 BLEU 库"""
        try:
            import sacrebleu
            self._bleu_lib = "sacrebleu"
            logging.info("使用 sacrebleu 库计算 BLEU 指标")
            return
        except ImportError:
            pass
        
        try:
            from nltk.translate.bleu_score import sentence_bleu
            self._bleu_lib = "nltk"
            logging.info("使用 nltk 库计算 BLEU 指标")
            return
        except ImportError:
            pass
        
        logging.warning("未找到 BLEU 库，使用自实现 BLEU 算法")
        self._bleu_lib = None
    
    def evaluate(
        self,
        response: str,
        reference: str,
        instruction: Optional[str] = None
    ) -> Dict[str, float]:
        """计算 BLEU 分数"""
        if not response or not reference:
            return {"bleu": 0.0}
        
        if self._bleu_lib == "sacrebleu":
            return self._evaluate_with_sacrebleu(response, reference)
        elif self._bleu_lib == "nltk":
            return self._evaluate_with_nltk(response, reference)
        else:
            return self._evaluate_manual(response, reference)
    
    def _evaluate_with_sacrebleu(
        self, 
        response: str, 
        reference: str
    ) -> Dict[str, float]:
        """使用 sacrebleu 计算"""
        import sacrebleu
        
        score = sacrebleu.corpus_bleu(
            [response], 
            [[reference]], 
            smooth_method='exp'
        )
        # sacrebleu 返回 0-100 的值，无需转换
        return {"bleu": score.score}
    
    def _evaluate_with_nltk(
        self, 
        response: str, 
        reference: str
    ) -> Dict[str, float]:
        """使用 nltk 计算"""
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        
        # 使用 method3 平滑，且对中文使用 list() 转换
        smoothing = SmoothingFunction().method3
        score = sentence_bleu(
            [list(reference)], 
            list(response),
            smoothing_function=smoothing
        )
        # 乘以 100 转换为百分比
        return {"bleu": score * 100}
    
    def _evaluate_manual(
        self, 
        response: str, 
        reference: str
    ) -> Dict[str, float]:
        """自实现 BLEU 算法"""
        response_tokens = response.lower().split()
        reference_tokens = reference.lower().split()
        
        if not response_tokens or not reference_tokens:
            return {"bleu": 0.0}
        
        log_precision = 0
        for n in range(1, self.n_gram + 1):
            ref_ngrams = Counter(tuple(reference_tokens[i:i+n]) for i in range(len(reference_tokens) - n + 1))
            resp_ngrams = Counter(tuple(response_tokens[i:i+n]) for i in range(len(response_tokens) - n + 1))
            
            if not resp_ngrams:
                log_precision += float('-inf')
                continue
                
            clipped_count = sum(min(ref_ngrams[ng], resp_ngrams[ng]) for ng in resp_ngrams)
            total_count = sum(resp_ngrams.values())
            
            precision = clipped_count / total_count if total_count > 0 else 0.0
            log_precision += math.log(precision) / self.n_gram if precision > 0 else float('-inf')
        
        if math.isinf(log_precision):
            geo_mean = 0.0
        else:
            geo_mean = math.exp(log_precision)
        
        c = len(response_tokens)
        r = len(reference_tokens)
        if c > r:
            bp = 1.0
        elif c == 0:
            bp = 0.0
        else:
            bp = math.exp(1 - r / c)
        
        bleu = bp * geo_mean * 100  # 转换为百分比
        return {"bleu": bleu}


class F1Metric(MetricBase):
    """F1 评估指标"""
    
    def __init__(self):
        super().__init__(
            name="f1",
            description="F1 评估指标，基于词级别的精确率和召回率的调和平均"
        )
    
    def evaluate(
        self,
        response: str,
        reference: str,
        instruction: Optional[str] = None
    ) -> Dict[str, float]:
        if not response or not reference:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        response_words = self._tokenize(response)
        reference_words = self._tokenize(reference)
        
        response_counter = Counter(response_words)
        reference_counter = Counter(reference_words)
        
        overlap = sum(
            min(response_counter[w], reference_counter[w]) 
            for w in set(response_words) & set(reference_words)
        )
        
        precision = overlap / len(response_words) if response_words else 0.0
        recall = overlap / len(reference_words) if reference_words else 0.0
        
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # 转换为百分比
        return {
            "precision": precision * 100,
            "recall": recall * 100,
            "f1": f1 * 100
        }
    
    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        return words


class AccuracyMetric(MetricBase):
    """Accuracy 评估指标"""
    
    def __init__(self, ignore_case: bool = True, ignore_punctuation: bool = True):
        self.ignore_case = ignore_case
        self.ignore_punctuation = ignore_punctuation
        
        super().__init__(
            name="accuracy",
            description="Accuracy 评估指标，衡量生成文本与参考答案的精确匹配程度"
        )
    
    def evaluate(
        self,
        response: str,
        reference: str,
        instruction: Optional[str] = None
    ) -> Dict[str, float]:
        if not response or not reference:
            return {"accuracy": 0.0}
        
        response_norm = self._normalize(response)
        reference_norm = self._normalize(reference)
        
        exact_match = 1.0 if response_norm == reference_norm else 0.0
        partial_match = 1.0 if reference_norm in response_norm else 0.0
        
        # 转换为百分比
        return {
            "accuracy": exact_match * 100,
            "partial_accuracy": partial_match * 100
        }
    
    def _normalize(self, text: str) -> str:
        if self.ignore_case:
            text = text.lower()
        
        if self.ignore_punctuation:
            text = text.translate(str.maketrans("", "", string.punctuation))
        
        text = " ".join(text.split())
        return text


class MeteorMetric(MetricBase):
    """METEOR 评估指标"""
    
    def __init__(self):
        self._meteor = None
        self._wordnet_available = False
        self._try_import()
        
        super().__init__(
            name="meteor",
            description="METEOR 评估指标，基于对齐的评估指标，考虑同义词和词干"
        )
    
    def _try_import(self):
        try:
            from nltk.translate.meteor_score import meteor_score
            
            # 检查并下载 wordnet
            try:
                from nltk.corpus import wordnet
                wordnet.synsets("test")
                self._wordnet_available = True
            except LookupError:
                import nltk
                logging.info("正在下载 NLTK wordnet 数据...")
                try:
                    nltk.download('wordnet', quiet=True)
                    nltk.download('omw-1.4', quiet=True)
                    self._wordnet_available = True
                except Exception as e:
                    logging.warning(f"下载 wordnet 失败: {e}")
                    return
            
            self._meteor = meteor_score
            logging.info("使用 nltk 库计算 METEOR 指标")
        except ImportError:
            logging.warning("未找到 nltk METEOR 实现，METEOR 指标将不可用")
    
    def evaluate(
        self,
        response: str,
        reference: str,
        instruction: Optional[str] = None
    ) -> Dict[str, float]:
        if not self._meteor or not self._wordnet_available:
            return {"meteor": 0.0}
        
        if not response or not reference:
            return {"meteor": 0.0}
        
        try:
            response_tokens = response.lower().split()
            reference_tokens = reference.lower().split()
            
            score = self._meteor([reference_tokens], response_tokens)
            return {"meteor": score * 100}
        except Exception as e:
            logging.warning(f"METEOR 计算失败: {e}")
            return {"meteor": 0.0}


class ChrFMetric(MetricBase):
    """chrF 评估指标"""
    
    def __init__(self, n_gram: int = 6, beta: float = 2.0):
        self.n_gram = n_gram
        self.beta = beta
        
        super().__init__(
            name="chrf",
            description=f"chrF 评估指标，基于字符{n_gram}-gram 的 F 分数"
        )
    
    def evaluate(
        self,
        response: str,
        reference: str,
        instruction: Optional[str] = None
    ) -> Dict[str, float]:
        if not response or not reference:
            return {"chrf": 0.0}
        
        ref_ngrams = self._get_char_ngrams(reference, self.n_gram)
        resp_ngrams = self._get_char_ngrams(response, self.n_gram)
        
        overlap = sum(min(ref_ngrams[ng], resp_ngrams[ng]) for ng in ref_ngrams)
        
        ref_count = sum(ref_ngrams.values())
        resp_count = sum(resp_ngrams.values())
        
        precision = overlap / resp_count if resp_count > 0 else 0.0
        recall = overlap / ref_count if ref_count > 0 else 0.0
        
        if precision + recall > 0:
            f_beta = (1 + self.beta ** 2) * precision * recall / (
                precision + self.beta ** 2 * recall
            )
        else:
            f_beta = 0.0
        
        # 转换为百分比
        return {"chrf": f_beta * 100}
    
    def _get_char_ngrams(self, text: str, n: int) -> Counter:
        text = text.replace(" ", "")
        ngrams = []
        for i in range(len(text) - n + 1):
            ngrams.append(text[i:i+n])
        for k in range(1, n):
            for i in range(len(text) - k + 1):
                ngrams.append(text[i:i+k])
        return Counter(ngrams)

class MetricFactory:
    """评估指标工厂类
    
    用于创建和管理各种评估指标实例。
    """
    
    # 支持的指标类型
    SUPPORTED_METRICS = {
        "rouge-1": RougeMetric,
        "rouge-2": RougeMetric,
        "rouge-l": RougeMetric,
        "bleu-4": BleuMetric,
        "f1": F1Metric,
        "accuracy": AccuracyMetric,
        # "meteor": MeteorMetric,
        "chrf": ChrFMetric,
    }
    
    @classmethod
    def create_metric(cls, metric_name: str, **kwargs) -> Optional[MetricBase]:
        """创建评估指标实例
        
        Args:
            metric_name: 指标名称
            **kwargs: 传递给指标构造函数的参数
            
        Returns:
            评估指标实例，如果指标不支持则返回 None
        """
        metric_class = cls.SUPPORTED_METRICS.get(metric_name)
        if not metric_class:
            logging.warning(f"不支持的评估指标：{metric_name}")
            return None
        
        try:
            if metric_name.startswith("rouge"):
                return metric_class(metric_type=metric_name)
            elif metric_name.startswith("bleu"):
                n_gram = int(metric_name.split("-")[1]) if "-" in metric_name else 4
                return metric_class(n_gram=n_gram)
            else:
                return metric_class(**kwargs)
        except Exception as e:
            logging.error(f"创建评估指标失败：{metric_name}, 错误：{e}")
            return None
    
    @classmethod
    def get_all_metrics(cls) -> List[Dict[str, str]]:
        """获取所有支持的指标信息
        
        Returns:
            包含所有指标信息的列表
        """
        metrics = []
        for name, cls_obj in cls.SUPPORTED_METRICS.items():
            try:
                instance = cls_obj() if not name.startswith("rouge") else cls_obj(metric_type=name)
                metrics.append({
                    "name": instance.name,
                    "description": instance.description
                })
            except Exception as e:
                metrics.append({
                    "name": name,
                    "description": f"评估指标（{name}）"
                })
        return metrics


# 导出所有公共类
__all__ = [
    "MetricBase",
    "RougeMetric",
    "BleuMetric",
    "F1Metric",
    "AccuracyMetric",
    "MeteorMetric",
    "ChrFMetric",
    "MetricFactory",
]
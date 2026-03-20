# Copyright (c) 2025 SenseTime. All Rights Reserved.
# Author: LazyLLM Team,  https://github.com/LazyAGI/LazyLLM
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
数据集分析和指标推荐模块

根据数据集的内容特征自动分析数据集类型，并推荐适合的评估指标。
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .metrics import MetricFactory


@dataclass
class DatasetFeature:
    """数据集特征数据类
    
    Attributes:
        has_response: 是否包含 response 字段
        avg_instruction_length: 平均指令长度
        avg_output_length: 平均输出长度
        avg_response_length: 平均响应长度
        output_type: 输出类型（分类/生成/抽取等）
        is_multi_choice: 是否是选择题
        is_numeric_output: 输出是否是数值型
        is_short_answer: 是否是简答题
        is_long_text: 是否是长文本
        vocabulary_richness: 词汇丰富度
        common_patterns: 常见模式（如 yes/no, A/B/C/D 等）
    """
    has_response: bool = False
    avg_instruction_length: float = 0.0
    avg_output_length: float = 0.0
    avg_response_length: float = 0.0
    output_type: str = "generation"  # classification, extraction, generation
    is_multi_choice: bool = False
    is_numeric_output: bool = False
    is_short_answer: bool = False
    is_long_text: bool = False
    vocabulary_richness: float = 0.0
    common_patterns: List[str] = field(default_factory=list)


@dataclass
class MetricRecommendation:
    """指标推荐结果数据类
    
    Attributes:
        metric_name: 指标名称
        priority: 优先级（1-最高，3-最低）
        reason: 推荐原因
        applicable_scenarios: 适用场景
    """
    metric_name: str
    priority: int
    reason: str
    applicable_scenarios: List[str]


class DatasetAnalyzer:
    """数据集分析器
    
    分析数据集特征并推荐合适的评估指标。
    """
    
    # 选择题常见选项模式
    MULTI_CHOICE_PATTERNS = [
        r'^[A-D]\b',  # A, B, C, D
        r'^[1-4]\b',  # 1, 2, 3, 4
        r'^(是 | 否 | 对 | 错)',  # 是非题
        r'^(yes|no|true|false)\b',  # 英文是非题
    ]
    
    # 数值型输出模式
    NUMERIC_PATTERNS = [
        r'^-?\d+\.?\d*$',  # 整数或小数
        r'^-?\d+\.?\d*%$',  # 百分比
        r'^-?\d+\.?\d*\s*(分 | 分号 | 得分)$',  # 分数
    ]
    
    # 短答案特征
    SHORT_ANSWER_MAX_LENGTH = 50  # 短答案最大长度阈值
    
    # 长文本特征
    LONG_TEXT_MIN_LENGTH = 200  # 长文本最小长度阈值
    
    def __init__(self):
        """初始化数据集分析器"""
        self.metric_factory = MetricFactory()
    
    def analyze_dataset(
        self, 
        samples: List[Dict[str, Any]],
        sample_size: int = 100
    ) -> DatasetFeature:
        """分析数据集特征
        
        Args:
            samples: 数据样本列表，每个样本包含 instruction, output, response 字段
            sample_size: 采样分析的最大样本数
            
        Returns:
            数据集特征对象
        """
        if not samples:
            return DatasetFeature()
        
        # 采样
        samples = samples[:min(sample_size, len(samples))]
        
        feature = DatasetFeature()
        
        # 检查是否有 response 字段
        feature.has_response = any(
            sample.get('response') is not None for sample in samples
        )
        
        # 计算平均长度
        instr_lengths = []
        output_lengths = []
        response_lengths = []
        
        output_texts = []
        all_words = []
        pattern_counter = Counter()
        
        for sample in samples:
            instruction = str(sample.get('instruction', ''))
            output = str(sample.get('output', ''))
            response = str(sample.get('response', '')) if sample.get('response') else ''
            
            instr_lengths.append(len(instruction))
            output_lengths.append(len(output))
            if response:
                response_lengths.append(len(response))
            
            output_texts.append(output)
            
            # 分词统计
            words = self._tokenize_chinese_english(output)
            all_words.extend(words)
            
            # 检测模式
            self._detect_patterns(output, pattern_counter)
        
        feature.avg_instruction_length = sum(instr_lengths) / len(instr_lengths)
        feature.avg_output_length = sum(output_lengths) / len(output_lengths)
        feature.avg_response_length = (
            sum(response_lengths) / len(response_lengths) 
            if response_lengths else 0.0
        )
        
        # 词汇丰富度（不同词数/总词数）
        if all_words:
            feature.vocabulary_richness = len(set(all_words)) / len(all_words)
        
        # 检测输出类型
        feature.is_multi_choice = self._check_multi_choice(pattern_counter)
        feature.is_numeric_output = self._check_numeric_output(pattern_counter)
        feature.is_short_answer = feature.avg_output_length < self.SHORT_ANSWER_MAX_LENGTH
        feature.is_long_text = feature.avg_output_length > self.LONG_TEXT_MIN_LENGTH
        
        # 判断输出类型
        if feature.is_multi_choice or feature.is_numeric_output:
            feature.output_type = "classification"
        elif feature.is_short_answer:
            feature.output_type = "extraction"
        else:
            feature.output_type = "generation"
        
        # 常见模式
        feature.common_patterns = [
            pattern for pattern, count in pattern_counter.most_common(5)
        ]
        
        logging.info(f"数据集特征分析完成：{feature}")
        return feature
    
    def _tokenize_chinese_english(self, text: str) -> List[str]:
        """中英文分词
        
        Args:
            text: 输入文本
            
        Returns:
            分词结果
        """
        # 简单处理：提取所有字母数字和中文字符
        # 对于中文，每个字作为一个词
        # 对于英文，按单词分割
        words = []
        
        # 提取英文单词
        en_words = re.findall(r'\b[a-zA-Z]+\b', text)
        words.extend(en_words)
        
        # 提取中文字符
        cn_chars = re.findall(r'[\u4e00-\u9fff]', text)
        words.extend(cn_chars)
        
        return words
    
    def _detect_patterns(self, text: str, pattern_counter: Counter):
        """检测文本模式
        
        Args:
            text: 输入文本
            pattern_counter: 模式计数器
        """
        text = text.strip().lower()
        
        # 检测选择题模式
        for pattern in self.MULTI_CHOICE_PATTERNS:
            if re.match(pattern, text, re.IGNORECASE):
                pattern_counter['multi_choice'] += 1
                break
        
        # 检测数值型模式
        for pattern in self.NUMERIC_PATTERNS:
            if re.match(pattern, text, re.IGNORECASE):
                pattern_counter['numeric'] += 1
                break
        
        # 检测是否包含列表/枚举
        if re.search(r'[\n•●○\-*]\s*\w', text):
            pattern_counter['list'] += 1
        
        # 检测是否包含代码
        if re.search(r'```|def |class |import |function', text):
            pattern_counter['code'] += 1
    
    def _check_multi_choice(self, pattern_counter: Counter) -> bool:
        """检查是否是选择题"""
        return pattern_counter.get('multi_choice', 0) > 0
    
    def _check_numeric_output(self, pattern_counter: Counter) -> bool:
        """检查是否是数值型输出"""
        return pattern_counter.get('numeric', 0) > 0


class MetricRecommender:
    """指标推荐器
    
    根据数据集特征推荐合适的评估指标。
    """
    
    # 指标推荐规则
    RECOMMENDATION_RULES = {
        # 分类任务推荐
        "classification": [
            MetricRecommendation(
                metric_name="accuracy",
                priority=1,
                reason="分类任务适合使用精确匹配准确率",
                applicable_scenarios=["选择题", "是非题", "数值分类"]
            ),
            MetricRecommendation(
                metric_name="f1",
                priority=2,
                reason="F1 分数可以平衡精确率和召回率",
                applicable_scenarios=["不平衡分类", "多标签分类"]
            ),
        ],
        
        # 抽取任务推荐
        "extraction": [
            MetricRecommendation(
                metric_name="f1",
                priority=1,
                reason="抽取任务适合使用词级别 F1 分数",
                applicable_scenarios=["短答案抽取", "完形填空"]
            ),
            MetricRecommendation(
                metric_name="accuracy",
                priority=2,
                reason="精确匹配可以评估完全正确的抽取",
                applicable_scenarios=["标准化答案"]
            ),
            MetricRecommendation(
                metric_name="rouge-1",
                priority=3,
                reason="ROUGE-1 可以评估词级别的重叠",
                applicable_scenarios=["非标准化答案"]
            ),
        ],
        
        # 生成任务推荐
        "generation": [
            MetricRecommendation(
                metric_name="rouge-1",
                priority=1,
                reason="ROUGE-1 是文本生成最常用的指标之一",
                applicable_scenarios=["摘要生成", "问答生成", "翻译"]
            ),
            MetricRecommendation(
                metric_name="rouge-2",
                priority=2,
                reason="ROUGE-2 可以评估短语级别的重叠",
                applicable_scenarios=["需要考虑上下文连贯性"]
            ),
            MetricRecommendation(
                metric_name="rouge-l",
                priority=2,
                reason="ROUGE-L 可以评估句子级别的结构相似性",
                applicable_scenarios=["需要考虑整体结构"]
            ),
            MetricRecommendation(
                metric_name="bleu-4",
                priority=2,
                reason="BLEU 是机器翻译和多语言生成的标准指标",
                applicable_scenarios=["翻译", "多语言生成"]
            ),
            MetricRecommendation(
                metric_name="f1",
                priority=3,
                reason="F1 分数可以作为补充指标",
                applicable_scenarios=["需要平衡精确率和召回率"]
            ),
        ],
        
        # 长文本生成额外推荐
        "long_text_generation": [
            MetricRecommendation(
                metric_name="rouge-l",
                priority=1,
                reason="长文本适合使用 ROUGE-L 评估整体结构",
                applicable_scenarios=["文章生成", "故事创作", "报告生成"]
            ),
            MetricRecommendation(
                metric_name="meteor",
                priority=2,
                reason="METEOR 考虑同义词和词干，适合长文本语义评估",
                applicable_scenarios=["需要考虑语义相似性"]
            ),
        ],
        
        # 代码生成推荐
        "code_generation": [
            MetricRecommendation(
                metric_name="accuracy",
                priority=1,
                reason="代码生成需要精确匹配",
                applicable_scenarios=["代码补全", "代码翻译"]
            ),
            MetricRecommendation(
                metric_name="chrf",
                priority=2,
                reason="chrF 基于字符，适合评估代码结构",
                applicable_scenarios=["代码结构相似性"]
            ),
        ],
    }
    
    def __init__(self):
        """初始化指标推荐器"""
        self.analyzer = DatasetAnalyzer()
        self.metric_factory = MetricFactory()
    
    def recommend_metrics(
        self, 
        samples: List[Dict[str, Any]],
        feature: Optional[DatasetFeature] = None
    ) -> List[MetricRecommendation]:
        """推荐评估指标
        
        Args:
            samples: 数据样本列表
            feature: 数据集特征（如果已分析过可传入）
            
        Returns:
            推荐的指标列表，按优先级排序
        """
        # 分析数据集特征
        if not feature:
            feature = self.analyzer.analyze_dataset(samples)
        
        recommendations = []
        
        # 根据输出类型获取基础推荐
        output_type = feature.output_type
        base_rules = self.RECOMMENDATION_RULES.get(output_type, [])
        
        for rule in base_rules:
            # 检查指标是否可用
            metric = self.metric_factory.create_metric(rule.metric_name)
            if metric:
                recommendations.append(rule)
        
        # 长文本额外推荐
        if feature.is_long_text:
            long_text_rules = self.RECOMMENDATION_RULES.get("long_text_generation", [])
            for rule in long_text_rules:
                metric = self.metric_factory.create_metric(rule.metric_name)
                if metric and rule not in recommendations:
                    recommendations.append(rule)
        
        # 代码生成额外推荐
        if 'code' in feature.common_patterns:
            code_rules = self.RECOMMENDATION_RULES.get("code_generation", [])
            for rule in code_rules:
                metric = self.metric_factory.create_metric(rule.metric_name)
                if metric and rule not in recommendations:
                    recommendations.append(rule)
        
        # 去重并按优先级排序
        seen = set()
        unique_recommendations = []
        for rec in sorted(recommendations, key=lambda x: x.priority):
            if rec.metric_name not in seen:
                seen.add(rec.metric_name)
                unique_recommendations.append(rec)
        
        logging.info(f"推荐评估指标：{[r.metric_name for r in unique_recommendations]}")
        return unique_recommendations

    def analyze_and_recommend_metrics(
        self,
        dataset_id: int,
        dataset_type: str = 'offline'
    ) -> List[str]:
        """分析数据集并推荐评估指标。

        Args:
            dataset_id (int): 数据集 ID。
            dataset_type (str): 数据集类型，'offline' 或 'online'。

        Returns:
            推荐的指标名称列表。
        """
        try:
            # 获取数据集数据
            if dataset_type == 'online':
                # 在线数据集从 data_set 表查询
                from parts.data.model import DataSet, DataSetFile, DataSetVersion
                dataset = DataSet.query.get(dataset_id)
                if not dataset or not dataset.file_paths:
                    logging.warning(f"在线数据集 {dataset_id} 不存在或没有文件")
                    return []
                
                # 获取数据集文件
                version = DataSetVersion.query.filter_by(
                    data_set_id=dataset_id, 
                    version_type="branch"
                ).order_by(DataSetVersion.created_at.desc()).first()
                
                samples = []
                if version and version.data_set_file_ids:
                    for file_id in version.data_set_file_ids:
                        data_file = DataSetFile.query.get(file_id)
                        if data_file and data_file.path:
                            # 读取文件内容
                            import pandas as pd
                            import chardet
                            filepath = data_file.path
                            with open(filepath, "rb") as f:
                                result = chardet.detect(f.read())
                            if filepath.endswith(".csv"):
                                df = pd.read_csv(filepath, encoding=result["encoding"])
                            elif filepath.endswith(".json"):
                                df = pd.read_json(filepath, encoding=result["encoding"])
                            elif filepath.endswith(".xlsx"):
                                df = pd.read_excel(filepath)
                            else:
                                continue
                            
                            # 转换为样本格式
                            for _, row in df.iterrows():
                                if "instruction" in df.columns and "output" in df.columns:
                                    samples.append({
                                        "instruction": str(row.get("instruction", "")),
                                        "output": str(row.get("output", "")),
                                        "response": str(row.get("response", "")) if "response" in df.columns else "",
                                    })
            else:
                # 离线数据集从 evaluation_datasets_file 查询
                from .model import EvaluationDatasetData
                samples = (
                    EvaluationDatasetData.query.filter_by(dataset_id=dataset_id)
                    .limit(100)  # 采样 100 条数据进行分析
                    .all()
                )
                
                if not samples:
                    logging.warning(f"离线数据集 {dataset_id} 没有数据")
                    return []
                
                # 转换为字典格式
                samples = [
                    {
                        "instruction": s.instruction,
                        "output": s.output,
                        "response": s.response or "",
                    }
                    for s in samples
                ]
            
            if not samples:
                logging.warning(f"数据集 {dataset_id} 没有有效数据")
                return []
            
            # 使用推荐器分析并推荐
            recommendations = self.recommend_metrics(samples)
            
            # 返回推荐指标
            return [r.metric_name for r in recommendations]
        except Exception as e:
            logging.error(f"分析数据集并推荐指标失败：{e}")
            return []

    def get_recommended_metric_names(
        self,
        samples: List[Dict[str, Any]],
        top_k: int = 3
    ) -> List[str]:
        """获取推荐的指标名称列表

        Args:
            samples: 数据样本列表
            top_k: 返回前 K 个推荐指标

        Returns:
            指标名称列表
        """
        recommendations = self.recommend_metrics(samples)
        return [r.metric_name for r in recommendations[:top_k]]


# 导出公共类
__all__ = [
    "DatasetFeature",
    "MetricRecommendation",
    "DatasetAnalyzer",
    "MetricRecommender",
]

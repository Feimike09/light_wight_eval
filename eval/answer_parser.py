"""
答案解析器：从模型回复中提取 A/B/C/D 答案。

支持:
- 直接输出: "A", "B", "C", "D"
- 末尾提取: "答案是 A", "Answer: B", "因此选C"
- 思维链过滤: 跳过 <think>...</think> 标签内容
- 多候选时取最后出现的逻辑
"""

import re


def extract_answer(text: str) -> str:
    """从模型输出中提取 A/B/C/D 单选答案。

    策略（按优先级）:
    1. 过滤 <think>...</think> 或 思考标签
    2. 匹配 "答案是 X" 等明确模式
    3. 取最后出现的单个 A/B/C/D
    4. 无匹配返回空字符串

    Args:
        text: 模型输出文本

    Returns:
        'A'/'B'/'C'/'D' 或空字符串
    """
    if not text:
        return ""

    # 1) 清理思维链标签
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    # 处理未闭合的 <think> 标签
    cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    # 2) 匹配明确答案模式（优先级最高）
    explicit_patterns = [
        r"(?:答案|选[择项]?)\s*(?:是|为|：|:|[（(])\s*([A-Da-d])",
        r"(?:选项|选择)\s*([A-Da-d])",
        r"(?:answer|Answer|ANSWER)\s*[:：]?\s*([A-Da-d])\b",
        r"(?:correct\s*(?:answer|option|choice)?\s*[:：]?\s*)([A-Da-d])\b",
        r"\b([A-Da-d])\s*(?:是|为)?\s*(?:正确|对|的|选项)",
        r"选\s*([A-Da-d])",
        r"([A-Da-d])\s*(?:\.|、|。)\s*$",  # 以选项结尾
    ]
    for pattern in explicit_patterns:
        m = re.search(pattern, cleaned, re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # 3) 取最后出现的单个大写 A-D
    standalone = re.findall(r"\b([A-D])\b", cleaned)
    if standalone:
        return standalone[-1]

    # 4) 取最后出现的单个字母 a-d
    standalone_lower = re.findall(r"\b([a-d])\b", cleaned)
    if standalone_lower:
        return standalone_lower[-1].upper()

    return ""


def extract_answer_position(text: str) -> int:
    """提取答案在原文中的位置（用于调试）。

    Returns:
        答案首字符在原文中的偏移量，-1表示未找到
    """
    if not text:
        return -1
    answer = extract_answer(text)
    if not answer:
        return -1
    return text.rfind(answer)

"""Finite, balanced topic pools for learning, revision and general questions."""
from collections import defaultdict
import random

from .data import query_key, record

CONCEPTS = (
    'Python列表', 'Python字典', 'Python生成器', 'Java接口', 'Java泛型', 'Java异常处理',
    'C语言指针', 'C++引用', 'JavaScript闭包', 'TypeScript类型', 'HTML语义标签', 'CSS盒模型',
    'HTTP协议', 'TCP连接', 'DNS解析', '网络子网', 'SQL连接查询', '数据库索引', '数据库事务',
    '关系范式', 'Redis缓存', '消息队列', '进程与线程', '操作系统调度', '虚拟内存', 'Linux权限',
    'Git分支', 'Docker容器', '二分查找', '递归算法', '动态规划', '哈希表', '二叉树', '图遍历',
    '概率分布', '条件概率', '线性代数矩阵', '梯度下降', '机器学习过拟合', '神经网络',
    '自然语言处理', 'Transformer注意力', 'RAG检索增强生成', '向量相似度',
)
CONCEPT_TASKS = ('基本含义', '主要用途', '工作原理', '常见例子', '优点与局限', '实际应用', '常见误区', '适用场景')
GENERAL_STYLES = ('请解释{core}。', '能否介绍{core}？', '我想了解{core}。', '请用简单的话说明{core}。',
                  '请举例讲解{core}。', '帮我理解{core}。', '可以详细说明{core}吗？', '请概括{core}。')
SUBJECTS = ('Python', 'Java', 'C语言', 'C++', 'Web前端', '计算机网络', '数据库', '操作系统', '数据结构',
            '算法', '机器学习', '人工智能', '自然语言处理', '大语言模型', '软件测试', 'Linux', 'Git',
            'Docker', '概率统计', '线性代数')
SCOPES = ('我上传的笔记', '本次上传的讲义', '我选中的知识库资料', '当前课程资料', '我的考试复习材料', '资料中的相关章节')
STUDY_TASKS = ('总结{subject}的考试重点', '解释{subject}的难点并给出原文依据', '整理{subject}的易错点',
               '比较{subject}中容易混淆的概念', '梳理{subject}的复习提纲', '说明{subject}题目的解题思路',
               '给出{subject}知识点的来源位置', '整理{subject}五题练习需要覆盖的知识点')
STUDY_STYLES = ('请{core}。', '能否{core}？', '我希望你{core}。', '麻烦{core}。',
                '请帮我{core}。', '可以{core}吗？', '备考时请{core}。', '学习时请{core}。')


def rule_samples(label_id, count, seed=42):
    if label_id not in (0, 1) or count < 0:
        raise ValueError('规则类别或数量不合法。')
    groups, seen = defaultdict(list), set()

    def add(query, group):
        key = query_key(query)
        if key not in seen:
            seen.add(key)
            groups[group].append(record(query, label_id, 'rule', group))

    if label_id == 0:
        for index, concept in enumerate(CONCEPTS):
            for task in CONCEPT_TASKS:
                for style in GENERAL_STYLES:
                    add(style.format(core=f'{concept}的{task}'), f'general:concept:{index}')
        for left in range(2, 37):
            for right in range(2, 37):
                add(f'请计算{left}加{right}的结果并说明计算步骤。', f'general:arithmetic:{left}')
        for language in ('Python', 'Java', 'JavaScript', 'C++'):
            for task in ('排序', '二分查找', '求和', '去重', '查找最大值', '字符串反转', '判断回文', '统计词频'):
                for style in GENERAL_STYLES:
                    add(style.format(core=f'{language}实现{task}的方法'), f'general:code:{language}:{task}')
    else:
        for index, subject in enumerate(SUBJECTS):
            for task in STUDY_TASKS:
                for scope in SCOPES:
                    for style in STUDY_STYLES:
                        add(style.format(core=f'根据{scope}，{task.format(subject=subject)}'), f'professional:subject:{index}')
    if count > len(seen):
        raise ValueError(f'规则候选仅有{len(seen)}条，不足以生成请求的{count}条。')
    rng = random.Random(seed + label_id)
    names = sorted(groups)
    rng.shuffle(names)
    for values in groups.values():
        rng.shuffle(values)
    result = []
    # Round-robin keeps a large arithmetic family from consuming the whole quota.
    while names and len(result) < count:
        remaining = []
        for name in names:
            if len(result) == count:
                break
            result.append(groups[name].pop())
            if groups[name]:
                remaining.append(name)
        names = remaining
    return result

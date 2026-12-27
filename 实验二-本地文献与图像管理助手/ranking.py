"""根据论文正文对检索结果与候选主题打分。"""
import re
from collections import defaultdict

import numpy as np

from encoders import encoder

TOPICS = {
    "计算机视觉": "computer vision, image recognition, image classification, object detection, segmentation, visual features, visual representations, vision backbone, visual pretraining",
    "自然语言处理": "natural language processing, text retrieval, machine translation, language model, question answering, sentence embeddings, semantic similarity, language understanding, text generation, LLM",
    "多模态学习": "multimodal, multi-modal, image-text, text-image, vision-language, language-image, language-vision, visual question answering, image captioning, visual language, cross-modal, images and text, image-text pairs, image caption, text prompts, visual grounding, natural language supervision",
    "生成模型": "generative model, image generation, video generation, image synthesis, video synthesis, diffusion, adversarial network, variational inference, latent variables, generative modeling, flow matching, normalizing flow, generative learning",
    "强化学习": "reinforcement learning, policy gradient, policy optimization, reward, policy learning, agent, action space, decision making, Q-learning",
    "具身智能": "embodied intelligence, robotics, robot manipulation, robot control, robot learning, embodied agent, vision-language-action, robot policy, mobile robot, robotic",
}

ALIASES = {"cv": "计算机视觉", "nlp": "自然语言处理", "rl": "强化学习",
           "多模态": "多模态学习", "生成式模型": "生成模型", "机器人": "具身智能"}

BACKGROUND = [
    "A research paper.",
    "Abstract. In this paper we propose a new approach to machine learning. We show that our model achieves strong performance across a range of benchmarks.",
    "A research paper about machine learning and artificial intelligence",
    "Abstract. We propose a new method and conduct experiments.",
    "Scientific papers on machine learning, artificial intelligence, deep neural networks and data science.",
]


def topic_vectors(topics):
    model = encoder("paper")
    keys = [ALIASES.get(name.lower(), name) for name in topics]
    groups = [TOPICS.get(key, key).split(", ") for key in keys]
    queries = ["Research papers about " + term for group in groups for term in group]
    vectors = model.encode(queries, query=True)
    blocks = np.split(vectors, np.cumsum([len(g) for g in groups])[:-1])
    centers = np.stack([b.mean(0) for b in blocks])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True).clip(min=1e-8)
    return centers, model.encode(BACKGROUND).mean(0), groups


def term_count(text, term):
    if re.search(r"[\u4e00-\u9fff]", term):
        return text.count(term.lower())
    phrase = re.sub(r"[^a-z0-9]+", " ", term.lower()).strip()
    return len(re.findall(r"\b" + re.escape(phrase) + r"s?\b", text)) if phrase else 0


def classify(rows, topics, vectors):
    # 减去通用学术文本的背景向量，限制重复出现的主题词对分数的影响。
    paper = np.stack([np.frombuffer(row[0], dtype="float32") for row in rows]).mean(0)
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", " ".join(row[1] for row in rows).lower())
    centers, background, groups = vectors
    hits = np.array([sum(term_count(text, term) for term in group) for group in groups])
    scores = centers @ (paper - background) + 0.02 * hits / (1 + hits)
    return topics[int(scores.argmax())]


# 跨语言检索时保留问题原文，并补充常用领域术语的英文表达。
TERMS = {
    "语言模型": "language modeling", "翻译": "machine translation", "自然语言": "natural language",
    "语义": "semantics", "句子": "sentence", "检索": "retrieval", "知识密集": "knowledge-intensive",
    "问答": "question answering", "双向": "bidirectional", "掩码": "masked", "预训练": "pre-training",
    "视觉": "visual", "视觉表示": "visual representations", "目标检测": "object detection",
    "图像分类": "image classification", "图像生成": "image generation", "图像分割": "image segmentation",
    "图像": "image", "残差": "residual", "扩散": "diffusion", "去噪": "denoising",
    "生成对抗": "generative adversarial", "对比学习": "contrastive learning",
    "零样本": "zero-shot", "端到端": "end-to-end", "近端": "proximal", "策略优化": "policy optimization",
    "强化学习": "reinforcement learning", "智能体": "agent", "动作": "action",
    "机器人": "robot", "监督": "supervision", "注意力": "attention", "神经网络": "neural networks"
}
COMMON_QUERIES = [
    "这个方法的主要思想是什么？", "这篇论文提出了什么问题？", "研究者如何验证实验结果？",
    "论文采用了哪些技术？", "相关研究有哪些进展？", "模型是如何实现的？",
    "论文中介绍了什么算法和结构？", "研究背景和结论是什么？",
]
REFERENCE = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b|arxiv|et al\.|proceedings|doi[.:]", re.I)


def paper_scores(query, rows, matrix):
    model = encoder("paper")
    terms = [term for key, term in TERMS.items() if key in query]
    prompts = [" ".join([query] + terms)]
    if re.search(r"[\u4e00-\u9fff]", query):
        prompts.extend(COMMON_QUERIES)
    queries = model.encode(prompts, query=True)
    direction = queries[0]
    if len(queries) > 1:
        # 减弱段落仅因含有中文问句而取得的高分。
        direction = direction - 0.6 * queries[1:].mean(0)
    scores = matrix @ direction
    opening = defaultdict(list)
    for i, (name, _, page, text, _) in enumerate(rows):
        if (page <= 2 and len(opening[name]) < 4) or not opening[name]:
            opening[name].append(scores[i])
        if len(REFERENCE.findall(text)) >= 4:
            scores[i] -= 0.06
    # 同时考察论文主题与局部证据，保留每篇得分最高的段落。
    summaries = {name: np.mean(vals) for name, vals in opening.items()}
    return (scores + np.array([summaries[row[0]] for row in rows])) / 2

"""Small authored bilingual fixture. Rankings are illustrative, not benchmark claims."""

from .data import write_jsonl

# qid, query, relevant, distractor, alternative
_EXAMPLES = [
    (
        "lr",
        "Why does a large learning rate make loss oscillate?",
        "An excessive learning rate can overshoot a minimum and make loss oscillate.",
        "A small learning rate can slow convergence.",
        "Too large a step can cause the loss to swing.",
    ),
    (
        "stop",
        "为什么不总是保存最后一轮的模型？",
        "最后一轮可能已经过拟合，可以按验证集指标保存最佳权重。",
        "测试集用于最终评估。",
        "早停会监控验证集并恢复最佳检查点。",
    ),
    (
        "cache",
        "How do I clear cache without deleting weights?",
        "Remove temporary cache entries but keep model weights.",
        "Delete model weights and purge the entire cache.",
        "Inspect cache size first.",
    ),
    (
        "gpu",
        "CUDA 12.1 环境如何选择安装包？",
        "对照驱动兼容性和框架安装表选择 CUDA 12.1 构建。",
        "适用于 CUDA 11.8 的安装指南。",
        "检查驱动版本和安装表。",
    ),
    (
        "cos",
        "What does cosine similarity compare?",
        "Cosine similarity compares vector directions.",
        "Euclidean distance depends on scale.",
        "Angles determine cosine similarity.",
    ),
    (
        "leak",
        "标准化时怎样避免数据泄漏？",
        "只用训练集拟合标准化器，再变换验证集。",
        "将完整数据集标准化后再划分。",
        "先划分，再只计算训练集的均值和方差。",
    ),
    (
        "batch",
        "How can I reduce memory without changing effective batch size?",
        "Accumulate gradients over multiple microbatches.",
        "Increase the microbatch size and disable accumulation.",
        "Monitor GPU memory.",
    ),
    (
        "drop",
        "Dropout 在评估时怎么关闭？",
        "对使用标准 Dropout 的模型调用 model.eval()。",
        "model.train() 会启用 Dropout。",
        "推理前切换为评估模式。",
    ),
]


def fixture(out):
    corpus, queries, baseline, candidate, hints = [], [], [], [], []
    for i, (key, query, pos, neg, alt) in enumerate(_EXAMPLES):
        a, b, c = (key + "-" + suffix for suffix in ("p", "n", "alt"))
        corpus.extend([{"id": a, "text": pos}, {"id": b, "text": neg}, {"id": c, "text": alt}])
        labels = {a: 3, b: 0}
        if i == 4:
            labels[c] = 2
        queries.append(dict(id=key, query=query, qrels=labels))
        before, after = [b, a, c], [a, c, b]
        if i == 0:
            before, after = [a, b, c], [c, a, b]
            hints.append(dict(id=key, doc_id=c))
        if i == 2:
            before, after = [a, b, c], [b, c, a]
        if i == 4:
            before, after = [c, a, b], [a, c, b]
        if i == 6:
            before, after = [b, c], [c, b]
        baseline.append(dict(id=key, ranking=before))
        candidate.append(dict(id=key, ranking=after))
    queries.append(dict(id="unknown", query="Where is the lunar launch schedule?", qrels={}))
    baseline.append(dict(id="unknown", ranking=["gpu-n"]))
    candidate.append(dict(id="unknown", ranking=[]))
    files = {
        "queries": queries,
        "corpus": corpus,
        "baseline": baseline,
        "candidate": candidate,
        "hints": hints,
        "reviews": [dict(id="lr", doc_id="lr-alt", grade=2)],
    }
    for name, records in files.items():
        write_jsonl(out / (name + ".jsonl"), records)

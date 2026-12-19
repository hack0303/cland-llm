# 文档召回评测 Demo（BM25 + bge-m3 向量 / RRF）

本目录是 cland-llm 侧的召回评测 demo；语料在 cland-doc 的 `docs/wiki/`（174 篇私有知识库文档），
gold set 见 `gold-v2.json`（100 问，问题不复述标题）。

## 环境 / 模型

- 本地 embedding：`/mnt/data/ai_workspace/models/models/BAAI--bge-m3/snapshots/master`
  （`sentence_transformers`，GPU1 实测 174 篇 + 100 问约 24s；比 ollama-embedding 11435 的长文本 batch 快且稳定）
- reranker（可选）：`/mnt/data/ai_workspace/models/bge-reranker-v2-m3`
- Python：系统 `python3`（已含 sentence-transformers / torch，当前实现可直接跑）

## 复跑

```bash
# 1) BM25 基线（不需要模型）
python3 doc-recall-eval.py \
  --root /home/alice/work/agentic/human/product-rd/cland-doc \
  --gold gold-v2.json

# 2) bge-m3 向量 + BM25 RRF
python3 doc-embed-eval.py \
  --root /home/alice/work/agentic/human/product-rd/cland-doc \
  --gold gold-v2.json \
  --model-path /mnt/data/ai_workspace/models/models/BAAI--bge-m3/snapshots/master \
  --model-tag bge-m3 --device cuda:1 \
  --cache /mnt/data/cland/_scratch/embed-bge-m3-cache.npz \
  --out demo-bge-m3-result.json
```

## 当前读数（174 篇 × 100 问）

| 方法 | R@1 | R@3 | R@5 | R@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25（词法） | 0.64 | 0.77 | 0.87 | 0.95 | 0.7307 |
| bge-m3 向量 | 0.66 | 0.84 | 0.89 | 0.95 | 0.7663 |
| BM25 + bge-m3 1:1 RRF | **0.72** | **0.90** | **0.96** | **0.99** | **0.8210** |

完整脚本（含 rerank / PageIndex 小试点 / gold-v2 生成记录）在 cland-doc：`scripts/doc-*.py`。
限制：文档级、未切 chunk；reranker 输入只给 500 字片段（效果未超过 bge-m3+RRF）；gold-v2 为 LLM 由正文生成的合成问题。

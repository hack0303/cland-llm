#!/usr/bin/env python3
"""doc-embed-eval —— 向量召回（bge-m3）与 BM25+向量 RRF 混合召回评测。

依赖：本地 sentence-transformers 模型（默认 bge-small-zh-v1.5，路径见 --model-path）。
说明：cland-llm 的 ollama bge-m3 服务在 11435（/api/embed），但当前 ollama runner 被占满/CPU 慢；
本轮先用同目录缓存的 BAAI/bge-small-zh-v1.5 做快速向量基线。
评测口径：gold-v2 100 问；文档文本 = 标题 + front-matter(summary/read_when) + 所有标题 + 正文（截断）。
方法：
  bm25       : 已有 lexical_bm25（词法基线）
  embed      : bge-m3 向量余弦排序
  hybrid_rrf : BM25 排名 + 向量排名 Reciprocal Rank Fusion (k=60)

用法：
  python3 scripts/doc-embed-eval.py [--root .] [--gold PATH] [--out PATH] [--cache PATH]
退出码：0 成功 · 1 红 · 2 不可判（服务/文件不可用）
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

MODEL = "bge-small-zh-v1.5"
MODEL_PATH = "/mnt/data/ai_workspace/models/models/BAAI--bge-small-zh-v1.5/snapshots/master"
HERE = Path(__file__).resolve().parent


def load_eval_mod():
    spec = importlib.util.spec_from_file_location("dre", HERE / "doc-recall-eval.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def embed(texts: list[str], model, batch: int = 16) -> np.ndarray:
    vecs = model.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def doc_text(path: Path) -> str:
    t = path.read_text(encoding="utf-8", errors="ignore")
    return t[:1500]


def metrics(ranks: list[int | None], ks=(1, 3, 5, 10)) -> dict:
    n = len(ranks)
    out = {f"Recall@{k}": round(sum(1 for r in ranks if r and r <= k) / n, 4) for k in ks}
    out["MRR@10"] = round(sum((1.0 / r) for r in ranks if r and r <= 10) / n, 4)
    out["miss@10"] = sum(1 for r in ranks if not r or r > 10)
    return out


def ranks_from_order(order: list[str], targets: list[str]) -> list[int | None]:
    pos = {p: i + 1 for i, p in enumerate(order)}
    return [pos.get(t) for t in targets]


def rrf_order(bm_order: list[str], em_order: list[str], k: int = 60) -> list[str]:
    score: dict[str, float] = {}
    for order in (bm_order, em_order):
        for i, p in enumerate(order, 1):
            score[p] = score.get(p, 0.0) + 1.0 / (k + i)
    return sorted(score, key=lambda p: (-score[p], p))


def selftest() -> int:
    ok = True

    def chk(label, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + label)
        ok = ok and cond

    order = rrf_order(["a", "b", "c"], ["b", "a", "d"])
    chk("RRF 把两路都靠前的 a/b 排前", order[:2] in (["a", "b"], ["b", "a"]))
    m = metrics([1, 2, 5, None])
    chk("metrics Recall@1/3/5/10 正确", m["Recall@1"] == 0.25 and m["Recall@3"] == 0.5 and m["Recall@10"] == 0.75)
    print("selftest: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--gold", default="docs/evidence/20261219-recall-eval/gold-v2.json")
    ap.add_argument("--out", default="docs/evidence/20261219-recall-eval/embed-hybrid-result.json")
    ap.add_argument("--cache", default="/mnt/data/cland/_scratch/embed-bge-small-cache.npz")
    ap.add_argument("--model-path", default=MODEL_PATH)
    ap.add_argument("--model-tag", default=MODEL)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    root = Path(args.root).resolve()
    gold_path = Path(args.gold) if Path(args.gold).is_absolute() else root / args.gold
    if not gold_path.is_file():
        print(f"不可判：gold 不存在 {gold_path}", file=sys.stderr)
        return 2
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    qs = gold["questions"]
    dre = load_eval_mod()
    docs = []
    for d in dre.CORPUS_DIRS:
        base = root / d
        if base.is_dir():
            for f in sorted(base.rglob("*.md")):
                docs.append(dre.doc_info(f, f.relative_to(root).as_posix()))
    if not docs:
        print("不可判：没有可评测文档", file=sys.stderr)
        return 2
    paths = [d["path"] for d in docs]
    from sentence_transformers import SentenceTransformer
    sm = SentenceTransformer(args.model_path, device=args.device)
    t0 = time.time()
    # document embeddings (cache optional; key by paths hash-ish)
    cache = Path(args.cache)
    doc_vecs = None
    if cache.is_file():
        try:
            z = np.load(cache, allow_pickle=False)
            if list(z["paths"]) == paths and z["model"].item() == args.model_tag:
                doc_vecs = z["vecs"]
        except Exception:
            doc_vecs = None
    if doc_vecs is None:
        texts = [doc_text(root / p) for p in paths]
        doc_vecs = embed(texts, sm)
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, vecs=doc_vecs, paths=np.array(paths), model=np.array(args.model_tag))
        except Exception:
            pass
    q_vecs = embed([q["q"] for q in qs], sm)
    # normalize
    doc_norm = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-9)
    q_norm = q_vecs / (np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-9)
    sims = q_norm @ doc_norm.T
    # BM25 full ranking
    bm = dre.BM25(docs, "lexical_bm25")
    targets = [q["target"] for q in qs]
    bm_ranks, em_ranks, hy_ranks = [], [], []
    per_q = []
    for i, q in enumerate(qs):
        bm_order = [d["path"] for _, d in bm.rank(q["q"])]
        em_order = [paths[j] for j in np.argsort(-sims[i])]
        hy_order = rrf_order(bm_order, em_order)
        rb = ranks_from_order(bm_order, [q["target"]])[0]
        re = ranks_from_order(em_order, [q["target"]])[0]
        rh = ranks_from_order(hy_order, [q["target"]])[0]
        bm_ranks.append(rb); em_ranks.append(re); hy_ranks.append(rh)
        per_q.append({"id": q["id"], "target": q["target"], "bm25": rb, "embed": re, "hybrid_rrf": rh})
    # weighted RRF 扫描（只用排名，可从已有 order 重算，这里简化基于全量 order）
    weighted = {}
    for w in (0.1, 0.2, 0.3, 0.5):
        wr = []
        for i, q in enumerate(qs):
            # 用已缓存的 sims/bm 重新构造 order
            bm_order = [d["path"] for _, d in bm.rank(q["q"])]
            em_order = [paths[j] for j in np.argsort(-sims[i])]
            sc = {}
            for order, wt in ((bm_order, 1.0), (em_order, w)):
                for j, p in enumerate(order, 1):
                    sc[p] = sc.get(p, 0.0) + wt / (60 + j)
            order = sorted(sc, key=lambda p: (-sc[p], p))
            wr.append(ranks_from_order(order, [q["target"]])[0])
        weighted[f"hybrid_rrf_w{w}"] = metrics(wr)
    res = {
        "created_at": "2026-12-19",
        "model": args.model_tag,
        "model_path": args.model_path,
        "corpus_size": len(docs),
        "n_questions": len(qs),
        "elapsed_s": round(time.time() - t0, 1),
        "bm25": metrics(bm_ranks),
        "embed": metrics(em_ranks),
        "hybrid_rrf": metrics(hy_ranks),
        "weighted_rrf": weighted,
        "bm25_ranks": bm_ranks,
        "embed_ranks": em_ranks,
        "hybrid_rrf_ranks": hy_ranks,
        "details": per_q,
    }
    out = Path(args.out) if Path(args.out).is_absolute() else root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("model", "corpus_size", "n_questions", "elapsed_s", "bm25", "embed", "hybrid_rrf", "weighted_rrf")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

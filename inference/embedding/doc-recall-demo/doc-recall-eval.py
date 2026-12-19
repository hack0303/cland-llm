#!/usr/bin/env python3
"""doc-recall-eval —— 文档召回评测（Recall@k / MRR / 导航跳数）。

口径（`docs/reports/20261219-文档召回评测-基线.md`）：
  corpus   = docs/wiki/base docs/wiki/software docs/wiki/protocol 下 *.md
  gold     = --gold 指向的 JSON（问题 → 目标文档；out_of_corpus 为语料外问题）
  method   = title_path（只按标题/路径检索，目录索引基线）
             lexical_bm25（标题+路径+front-matter+标题层级+正文 BM25，词法检索基线=类 grep/BM25，非向量 RAG）
  metrics  = Recall@1/3/5/10 · MRR · 语料外 top1 分数对照
  hops     = 从 docs/README.md 到目标的导航跳数：MOC 直接链接=1 · 仅目录清单提及=2 · 未提及=∞
             （不启多轮查询改写；检索侧多轮跳数记待验证）

用法：
  python3 scripts/doc-recall-eval.py [--root .] [--gold PATH] [--json]
  python3 scripts/doc-recall-eval.py --selftest
退出码：0 成功 · 1 红（gold 缺失目标等） · 2 用法错 / 不可判
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

CORPUS_DIRS = ("docs/wiki/base", "docs/wiki/software", "docs/wiki/protocol")
ASCII_RE = re.compile(r"[a-z0-9]+(?:[._+-][a-z0-9]+)*")
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    toks = ASCII_RE.findall(text)
    for seq in CJK_RE.findall(text):
        if len(seq) == 1:
            toks.append(seq)
        else:
            toks.extend(seq[i:i + 2] for i in range(len(seq) - 1))
    return toks


def doc_info(path: Path, rel: str) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    fm, body = "", text
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end > 0:
            fm, body = text[3:end], text[end + 4:]
    headings = "\n".join(re.findall(r"^#{1,6}\s+(.+)$", body, flags=re.M))
    title = path.stem
    h1 = re.search(r"^#\s+(.+)$", body, flags=re.M)
    if h1:
        title = h1.group(1).strip().strip("*").strip()
    return {
        "path": rel,
        "title": title,
        "title_path": tokenize(f"{path.stem} {rel}"),
        "lexical_bm25": tokenize(f"{title} {rel} {fm} {headings} {body}"),
    }


class BM25:
    def __init__(self, docs: list[dict], field: str, k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.field = field
        self.k1, self.b = k1, b
        self.tfs = [Counter(d[field]) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lens) / len(self.lens) if self.lens else 0.0
        self.idf: dict[str, float] = {}
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        for t, d in df.items():
            self.idf[t] = math.log(1 + (n - d + 0.5) / (d + 0.5))

    def rank(self, query: str) -> list[tuple[float, dict]]:
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            tf = self.tfs[i]
            dl = self.lens[i] or 1
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if not f:
                    continue
                s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], self.docs[x[1]]["path"]))
        return [(s, self.docs[i]) for s, i in scores]


def moc_links(root: Path) -> set[str]:
    readme = root / "docs" / "README.md"
    if not readme.is_file():
        return set()
    text = readme.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"^##\s+主题 MOC.*?$", text, flags=re.M)
    if not m:
        return set()
    rest = text[m.end():]
    nxt = re.search(r"^##\s+", rest, flags=re.M)
    sec = rest[:nxt.start()] if nxt else rest
    out = set()
    for mm in re.finditer(r"\]\(<([^>]+)>\)|\]\(([^ )]+)\)", sec):
        link = mm.group(1) or mm.group(2)
        if link.startswith("http"):
            continue
        p = (readme.parent / link).resolve()
        try:
            out.add(p.relative_to(root.resolve()).as_posix())
        except ValueError:
            pass
    return out


def readme_text(root: Path) -> str:
    p = root / "docs" / "README.md"
    return p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else ""


def evaluate(root: Path, gold: dict) -> tuple[int, list[str], dict]:
    docs = []
    for d in CORPUS_DIRS:
        base = root / d
        if base.is_dir():
            for f in sorted(base.rglob("*.md")):
                docs.append(doc_info(f, f.relative_to(root).as_posix()))
    if not docs:
        return 2, [f"不可判：{root} 下没有可评测文档"], {}
    by_path = {d["path"]: d for d in docs}
    red = []
    qs = gold.get("questions", [])
    for q in qs:
        if q["target"] not in by_path:
            red.append(f"gold 目标不存在：#{q['id']} {q['target']}")
    if red:
        return 1, red, {}

    models = {name: BM25(docs, name) for name in ("title_path", "lexical_bm25")}
    ks = (1, 3, 5, 10)
    results: dict = {"corpus_size": len(docs), "n_questions": len(qs), "methods": {}}
    for name, bm in models.items():
        hits = {k: 0 for k in ks}
        mrr = 0.0
        ranks = []
        for q in qs:
            ranked = bm.rank(q["q"])
            paths = [d["path"] for _, d in ranked]
            rank = paths.index(q["target"]) + 1 if q["target"] in paths else None
            ranks.append(rank)
            if rank:
                mrr += 1.0 / rank
                for k in ks:
                    if rank <= k:
                        hits[k] += 1
        results["methods"][name] = {
            "recall": {f"@{k}": round(hits[k] / len(qs), 4) for k in ks},
            "mrr": round(mrr / len(qs), 4),
            "miss": sum(1 for r in ranks if r is None),
        }
        results["methods"][name]["ranks"] = ranks

    # 语料外问题：只记录 top1 分数，供拒答阈值参考（本轮不设阈值）
    out_qs = gold.get("out_of_corpus", [])
    if out_qs:
        for name, bm in models.items():
            top1 = [bm.rank(q["q"])[0][0] for q in out_qs]
            in_top1 = [bm.rank(q["q"])[0][0] for q in qs]
            results["methods"][name]["out_of_corpus_top1_mean"] = round(sum(top1) / len(top1), 3)
            results["methods"][name]["in_corpus_top1_mean"] = round(sum(in_top1) / len(in_top1), 3)

    # 导航跳数：README MOC 直接链 = 1；README 其余正文提及 basename = 2；未提及 = ∞
    links = moc_links(root)
    readme = readme_text(root)
    moc_sec = ""
    m = re.search(r"^##\s+主题 MOC.*?$", readme, flags=re.M)
    if m:
        rest = readme[m.end():]
        nxt = re.search(r"^##\s+", rest, flags=re.M)
        moc_sec = rest[:nxt.start()] if nxt else rest
    readme_non_moc = readme.replace(moc_sec, "")
    hop_counts = {"1": 0, "2": 0, "unreachable": 0}
    hop_details = []
    for q in qs:
        tgt = q["target"]
        stem = Path(tgt).stem
        if tgt in links:
            hop = 1
        elif stem.lower() in readme_non_moc.lower():
            hop = 2
        else:
            hop = None
        if hop is None:
            hop_counts["unreachable"] += 1
        else:
            hop_counts[str(hop)] += 1
        hop_details.append({"id": q["id"], "target": tgt, "hop": hop})
    results["hops"] = {
        "counts": hop_counts,
        "avg_reachable": round(
            sum(h["hop"] for h in hop_details if h["hop"]) /
            max(1, sum(1 for h in hop_details if h["hop"])), 3),
        "moc_direct_links": len(links),
        "details": hop_details,
    }
    return 0, [], results


def selftest() -> int:
    td = Path(tempfile.mkdtemp(prefix="doc-recall-eval-selftest-"))
    ok = True

    def chk(label: str, cond: bool) -> None:
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + label)
        ok = ok and cond

    try:
        (td / "docs" / "wiki" / "base").mkdir(parents=True)
        (td / "docs" / "wiki" / "base" / "alpha.md").write_text("# Alpha 第一性原理\n内容 alpha\n", encoding="utf-8")
        (td / "docs" / "wiki" / "base" / "beta.md").write_text("# Beta 部署\n内容 beta\n", encoding="utf-8")
        (td / "docs").mkdir(parents=True, exist_ok=True)
        (td / "docs" / "README.md").write_text(
            "# idx\n## 主题 MOC\n[Alpha](<wiki/base/alpha.md>)\n## 其他\n- Beta\n", encoding="utf-8")
        gold = {"questions": [{"id": 1, "q": "第一性原理", "target": "docs/wiki/base/alpha.md"},
                              {"id": 2, "q": "部署", "target": "docs/wiki/base/beta.md"}],
                "out_of_corpus": [{"id": "O1", "q": "无关问题"}]}
        rc, red, res = evaluate(td, gold)
        chk(f"正控 可评测: rc={rc}（期望 0）", rc == 0 and not red)
        chk("正控 Recall@1=1.0", res["methods"]["lexical_bm25"]["recall"]["@1"] == 1.0)
        chk("正控 跳数: alpha=1 跳 / beta=2 跳",
            {h["target"]: h["hop"] for h in res["hops"]["details"]} == {"docs/wiki/base/alpha.md": 1, "docs/wiki/base/beta.md": 2})
        bad_gold = {"questions": [{"id": 1, "q": "x", "target": "docs/wiki/base/nope.md"}]}
        rc, red, _ = evaluate(td, bad_gold)
        chk(f"负控 gold 目标不存在: rc={rc} 红={bool(red)}（期望 1/True）", rc == 1 and bool(red))
        empty = td / "empty"
        empty.mkdir()
        rc, red, _ = evaluate(empty, gold)
        chk(f"负控 空语料不可判: rc={rc}（期望 2）", rc == 2)
        print("selftest: " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="文档召回评测（Recall@k / MRR / 导航跳数）")
    ap.add_argument("--root", default=".")
    ap.add_argument("--gold", default="docs/evidence/20261219-recall-eval/gold.json")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    root = Path(args.root).expanduser().resolve()
    gold_path = Path(args.gold)
    if not gold_path.is_absolute():
        gold_path = root / gold_path
    if not gold_path.is_file():
        print(f"不可判：gold 不存在 {gold_path}", file=sys.stderr)
        return 2
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    rc, red, res = evaluate(root, gold)
    if args.json:
        print(json.dumps({"rc": rc, "red": red, "results": res}, ensure_ascii=False, indent=2))
    else:
        print(f"ROOT {root} · corpus={res.get('corpus_size')} · questions={res.get('n_questions')}")
        for name, m in res.get("methods", {}).items():
            r = m["recall"]
            print(f"{name}: Recall@1={r['@1']} @3={r['@3']} @5={r['@5']} @10={r['@10']} MRR={m['mrr']} miss={m['miss']}")
            if "out_of_corpus_top1_mean" in m:
                print(f"  top1_score: in={m['in_corpus_top1_mean']} out={m['out_of_corpus_top1_mean']}")
        h = res.get("hops", {})
        print(f"hops: counts={h.get('counts')} avg_reachable={h.get('avg_reachable')} moc_direct_links={h.get('moc_direct_links')}")
        for r in red:
            print(f"RED {r}")
        print("RESULT " + ("PASS" if rc == 0 else "FAIL" if rc == 1 else "CANNOT_JUDGE"))
    return rc


if __name__ == "__main__":
    sys.exit(main())

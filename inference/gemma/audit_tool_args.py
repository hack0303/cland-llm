#!/usr/bin/env python3
"""复算 #1339 的「参数层失败」样本：修后能不能解析、有没有丢内容、截断会不会静默通过。

用法：
    python3 audit_tool_args.py <session 根目录> [<再一个> ...]   # 真实样本
    python3 audit_tool_args.py --selftest                       # 负控自证（不读真实数据）

口径（写死）：
- 分母 = 出现过的 `toolCall` 条数；分子 = 其中带 `argumentsError` 的条数（与
  `base/cland-data@scripts/session-toolcall-audit.py` 同口径，两份读数可直接对账）；
- 「原值」= 落盘 `Received arguments:` 原文里该字段分隔符之间的字节；长度差按
  `|payload 字节数 - 原值字节数| / 原值字节数` 计（≤5% 判过）；
- 「逐字节来自原文」= payload 是该字段归一化原文的子串（归一化 = 去掉模型自己加的
  `\\"` / `\\'` / `` \\` `` 转义）—— 防「解析器凭空编造内容」；
- 只读 session jsonl，不改任何产物；解析失败也 rc=0（读数化）。

退出码：0 正常（含仍有失败样本的情况，读数要报出去）；2 参数错误。
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from tool_args import ArgsParseError, parse_tool_arguments_ex

LEN_TOLERANCE = 0.05
_ESCAPABLE = "\"'`"


def script_version() -> str:
    """读数由哪个版本的脚本产生（没有版本号的读数不可复算）。"""
    import subprocess

    try:
        here = Path(__file__).resolve()
        sha = subprocess.run(["git", "-C", str(here.parent), "log", "-1", "--format=%H",
                              "--", str(here)], capture_output=True, text=True, timeout=10,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here.parent), "status", "--porcelain",
                                "--", str(here)], capture_output=True, text=True,
                               timeout=10).stdout.strip()
    except Exception:
        return "未知"
    return (sha + ("+dirty" if dirty else "")) if sha else "未知"


def unescape_like(text: str) -> str:
    """去掉模型自己加的 `\\"` `\\'` `` \\` `` 转义（其它反斜杠是源码内容，不动）。"""
    out = []
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text) and text[i + 1] in _ESCAPABLE:
            out.append(text[i + 1])
            i += 2
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def iter_samples(roots: list[Path]):
    """产出 (session 标签, toolCalls 数, [样本 dict])；样本只取 argumentsError。"""
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*.jsonl"))
        for f in files:
            if "/repo/" in str(f) or f.parent.name != "sessions":
                continue
            calls, samples = 0, []
            base = root.parent if root.name == "sessions" else root
            armdir = f.parent.parent
            arm = armdir.relative_to(base) if armdir.is_relative_to(base) else Path(armdir.name)
            for line in f.read_text(errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") != "message":
                    continue
                for c in ev["message"].get("content") or []:
                    if c.get("type") != "toolCall":
                        continue
                    calls += 1
                    err = c.get("argumentsError")
                    if not err:
                        continue
                    raw = err.split("Received arguments:", 1)[1].strip() \
                        if "Received arguments:" in err else ""
                    samples.append({
                        "arm": str(arm), "ts": ev.get("timestamp"), "tool": c.get("name"),
                        "err_head": err.splitlines()[0], "raw": raw,
                    })
            yield str(arm), calls, samples


def check_sample(s: dict) -> dict:
    """对一条样本跑 严格 -> 宽松，返回读数（不改任何东西）。"""
    raw = s["raw"]
    norm = unescape_like(raw)
    row = {"arm": s["arm"], "tool": s["tool"], "raw_bytes": len(raw),
           "mode": None, "error": None, "leniency": {}, "payload_bytes": 0,
           "serialized_bytes": 0,
           "len_diff_max": 0.0, "from_source": True, "keys": []}
    if not raw:
        row["error"] = "empty"
        return row
    for lenient in (False, True):
        try:
            obj, info = parse_tool_arguments_ex(raw, lenient=lenient)
        except ArgsParseError as e:
            row["error"] = f"{e.reason}: {e.detail}"
            continue
        row["mode"] = "lenient" if lenient else "strict"
        row["error"] = None
        row["leniency"] = {k: v for k, v in info.items() if v}
        row["keys"] = list(obj)
        strings = _walk_strings(obj)
        row["payload_bytes"] = sum(len(v) for v in strings)
        # 「原值」的独立量法：把解析结果重新序列化，跟落盘原文比字节数。
        # 只差 JSON 的引号/花括号/转义开销；若解析器吞了内容，这个差值会爆掉。
        row["serialized_bytes"] = len(json.dumps(obj, ensure_ascii=False))
        if raw:
            # 方向很重要：重新序列化只会「变大」（值里的 `"` 要转义成 `\"`），
            # 真正要防的是**变小**（= 解析器吞了内容）。判据：不低于 -5%。
            row["len_diff_max"] = (row["serialized_bytes"] - len(raw)) / len(raw)
        for v in strings:
            if v not in norm:
                row["from_source"] = False
        return row
    return row


def _walk_strings(obj) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_walk_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_walk_strings(v))
    return out


def report(rows: list[dict], calls: int, samples: list[dict]) -> int:
    print(f"脚本版本: {script_version()}")
    ok_strict = sum(1 for r in rows if r["mode"] == "strict")
    ok_lenient = sum(1 for r in rows if r["mode"] == "lenient")
    still = [r for r in rows if r["mode"] is None]
    by_tool = Counter(r["tool"] for r in rows)
    print(f"分母: toolCalls={calls} argumentsError={len(rows)}"
          f"（{100.0 * len(rows) / calls if calls else 0:.0f}%） 按工具={dict(by_tool)}")
    print(f"修后: 严格解析 {ok_strict}/{len(rows)} · 宽松解析 {ok_lenient}/{len(rows)}"
          f" · 仍失败 {len(still)}/{len(rows)}")
    print(f"宽松项使用次数: {dict(Counter(k for r in rows for k, v in r['leniency'].items() if v))}")
    ratios = [r["len_diff_max"] for r in rows if r["mode"]]
    loss = [r for r in rows if r["mode"] and r["len_diff_max"] < -LEN_TOLERANCE]
    print(f"逐字节来自原文: {sum(1 for r in rows if r['from_source'])}/{len(rows)}"
          f" · 序列化/原文 字节比: "
          f"{min(ratios) * 100:+.1f}%..{max(ratios) * 100:+.1f}%"
          f"（>0 = 只多了 JSON 转义；丢内容会变负）"
          f" · 丢内容(低于 -{LEN_TOLERANCE:.0%}): {len(loss)}/{len(rows)}")
    if still:
        print("\n仍失败（按原因）: " + str(dict(Counter(r["error"].split(":")[0] for r in still))))
        for r in still:
            print(f"  · {r['tool']:5s} raw={r['raw_bytes']:6d}B {r['error'][:70]}")
    print("\n逐条:")
    for r in rows:
        tag = {"strict": "OK  ", "lenient": "OK~ ", None: "FAIL"}[r["mode"]]
        extra = ",".join(k for k in r["leniency"]) or "-"
        print(f"  {tag} {r['tool']:5s} raw={r['raw_bytes']:6d}B payload={r['payload_bytes']:6d}B "
              f"比={r['len_diff_max'] * 100:+5.1f}% "
              f"宽松={extra:24s} keys={r['keys']} {r['arm'][:34]}")
    print("\n口径: 层① 分母=toolCall·分子=argumentsError（同 session-toolcall-audit.py）;"
          " 「原值」=Received arguments 里该字段分隔符间的字节; 长度差=|payload-原值|/原值")
    return 0


def selftest() -> int:
    """负控：自造 3 条（合法 / 引号未转义 / 截断），必须 2 过 1 明确失败。"""
    import tempfile

    ok = True
    good = {"type": "message", "message": {"content": [
        {"type": "toolCall", "name": "bash", "arguments": {"command": "ls"}}]}}
    mangled = {"type": "message", "message": {"content": [
        {"type": "toolCall", "name": "bash", "arguments": {}, "argumentsError":
         'Expected \',\' or \'}\' after property value in JSON at position 43\n\n'
         'Received arguments:\n{"command":"echo "hi" && ls"}'}]}}
    truncated = {"type": "message", "message": {"content": [
        {"type": "toolCall", "name": "bash", "arguments": {}, "argumentsError":
         'Unterminated string starting at\n\nReceived arguments:\n{"command":"cat <<EOF\nabc'}]}}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "arm" / "sessions"
        d.mkdir(parents=True)
        (d / "a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False)
                                             for x in (good, mangled, truncated)) + "\n")
        calls = 0
        rows: list[dict] = []
        for _, c, samples in iter_samples([Path(td)]):
            calls = c
            rows = [check_sample(s) for s in samples]
        ok &= calls == 3 and len(rows) == 2
        ok &= rows[0]["mode"] is not None and rows[0]["from_source"]
        ok &= rows[1]["mode"] is None and rows[1]["error"].startswith("unterminated")
        print("selftest:", "PASS" if ok else "FAIL")
        print(f"  toolCalls={calls} samples={len(rows)} "
              f"mangled={rows[0]['mode']} truncated={rows[1]['error'] or 'PASSED(不该)'}")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    if argv[0] == "--selftest":
        return selftest()
    roots = [Path(a) for a in argv]
    calls = 0
    rows: list[dict] = []
    for _, c, samples in iter_samples(roots):
        calls += c
        rows.extend(check_sample(s) for s in samples)
    return report(rows, calls, samples=None)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

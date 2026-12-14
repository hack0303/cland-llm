"""Gemma DSL / 半 JSON 工具参数解析器（Gitea base/cland-crawler#1339）。

为什么有这个模块
----------------
垫片原来用正则把模型输出的工具参数「洗」成 JSON：

    clean = args_raw.replace('<|"|>', '"').replace('<|""|>', '"')
    clean = re.sub(r'(?<!")(\\b\\w+\\b)(?=\\s*:)', r'"\\1"', clean)
    if not clean.startswith('{'): clean = "{" + clean + "}"

这条链有三个硬伤，实测（ablation 11 个 session）31/124 = 25% 的工具调用参数
不是合法 JSON，其中 bash 21 / edit 10：

1. **不转义**：`<|"|>` 是分隔符，但模型在值里也会直接写 `"`（Python 代码里到处
   都是）。把分隔符换成 `"` 之后，值里的 `"` 没有任何转义 ⇒ JSON 提前收尾。
2. **全局加引号**：`re.sub` 会把值内部任何 `word:` 也当成 key 加引号，
   `try:` / `else:` / `open(a.file)` 这类代码被改写成语义不同的东西。
3. **只补 `{` 不补 `}`**：正则 `\\{(.*?)\\}` 已经把外层花括号吃掉；模型若自己输出
   了 JSON 风格的双花括号 `{{...}}`，补前缀后恰好少一个 `}`。

所以这里改成**结构化解析**：按 DSL 的词法扫，值原样取出（不做全局替换），
最后用 `json.dumps` 生成合法 JSON。解析不出就抛 `ArgsParseError`，
**绝不静默补全**（截断的参数必须报错，见 #1339 关闭条件 2）。

支持的输入形态（同一套解析器，都不需要先「洗」）
------------------------------------------------
- 原生 DSL：`command:<|"|>ls -R<|"|>`（值用 `<|"|>` 包起来）
- 半 JSON：`{"command":"ls -R"}`（模型自己输出的 JSON 风格）
- 已被旧垫片洗坏的信封：`{"command":"    ap.add_argument("--x", ...`（值内引号未转义）
- 裸 key:value：`edits:[{newText:...,oldText:...}],path:...`

值内部的语义（实测自 31 条落盘样本）
------------------------------------
- 值里出现的 `"` 与 `<|"|>` 都是**字面量**（除非它是「结束分隔符」，见下）
- 模型会转义 `\\"` `\\'` `` \\` ``，这三个按字面还原；其它反斜杠（`\\n` `\\t` `\\\\`）
  **原样保留**——它们是源码的一部分（如 `line.rstrip("\\n")`），若按 JSON 反转义会毁代码
- 结束分隔符判定：候选分隔符后面（跳过空白）必须是 `,` `}` `]` 或文本结束；
  否则它是值内容。歧义时（如 `foo("a", "b")`）靠回溯找到能让整体解析成功的那个。

出参一律是 `dict`；`dumps()` 返回 `json.dumps(..., ensure_ascii=False)`。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

QUOTE_TOKEN = '<|"|>'
_WS = " \t\r\n"
_VALUE_STOP = ",}]"          # 值（裸标量）在这些字符处结束
_ESCAPABLE = "\"'`"          # 模型会转义的字符；其余反斜杠保留
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")


class ArgsParseError(ValueError):
    """参数解析失败。`reason` 是给机检用的稳定枚举，`detail` 给人看。

    reason 取值：
      empty        空参数
      unterminated 字符串/容器没有收尾（典型：模型输出被 max_tokens 砍断）
      syntax       结构不成立（缺冒号、key 非法、值位置出现非法字符……）
      ambiguous    回溯预算用尽仍无唯一解
      not_object   解析成功但不是对象
    """

    def __init__(self, reason: str, detail: str = "", *, text: str = "", pos: int = 0):
        self.reason = reason
        self.detail = detail
        self.text = text
        self.pos = pos
        super().__init__(f"{reason}: {detail}" + (f" (pos={pos})" if pos else ""))


class _Budget(Exception):
    pass


class _Parser:
    """回溯式递归下降解析器（生成器产出所有可行解，调用方取第一个完整解）。"""

    def __init__(self, text: str, budget: int = 400_000, allow_eof_close: bool = True,
                 lenient: bool = False):
        self.t = text
        self.n = len(text)
        self.left = budget
        # 旧垫片只给参数补 `{` 不补 `}`（见模块头 #3），被它洗过的参数天然缺外层收尾。
        # 允许「值本身已正常收尾、只是在 EOF 处缺 `}`」——这是补信封，不是补内容。
        # 值在山半截断（字符串没有结束分隔符）仍然报 unterminated。
        self.allow_eof_close = allow_eof_close
        # 宽松模式：只给「已被旧垫片洗过的历史样本」做兼容，默认关闭。
        # 每次用了宽松都记到 info 里（不静默）：eof_closed / alt_quote / reopened / trailing_bytes
        self.lenient = lenient
        self.eof_closed = False
        self.alt_quote = False
        self.reopened = False
        self.trailing_bytes = 0
        self._last_info: Optional[Dict[str, Any]] = None
        self.unterminated = False

    # ---- 基础设施 ----
    def _tick(self) -> None:
        self.left -= 1
        if self.left < 0:
            raise _Budget()

    def _ws(self, i: int) -> int:
        t, n = self.t, self.n
        while i < n and t[i] in _WS:
            self._tick()
            i += 1
        return i

    def _is_quote(self, i: int) -> bool:
        return self.t.startswith(QUOTE_TOKEN, i)

    # ---- 顶层 ----
    def parse(self) -> Dict[str, Any]:
        i = self._ws(0)
        if i >= self.n:
            raise ArgsParseError("empty", "参数为空", text=self.t)
        if self.t[i] == "{":
            gen = self._obj(i + 1, "}")
        else:
            gen = self._obj(i, None)  # 裸 key:value（DSL 原生形态）
        best: Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]] = None
        try:
            for val, end in gen:
                tail = self._ws(end)
                info = {"eof_closed": self.eof_closed, "alt_quote": self.alt_quote,
                        "reopened": self.reopened, "trailing_bytes": 0}
                if tail == self.n:
                    if not self.lenient:
                        return val  # 严格模式：必须整段吃完
                    cost = self._cost(val, alt=self.alt_quote, eof=self.eof_closed)
                    if cost == 0:
                        return val
                    if best is None or cost < best[0]:
                        best = (cost, val, info)
                    continue
                if not self.lenient:
                    continue
                # 宽松 1：模型把外层 `}` 提前写了，后面又用 `,"key":...` 续写
                # （中间可能夹着多余的 `]`/`}`，实测 1/31：`"}]}],"path":...`）
                k = tail
                while k < self.n and self.t[k] in "]}":
                    k += 1
                if k < self.n and self.t[k] == ",":
                    for merged, e2 in self._obj_acc(k, None, val):
                        if self._ws(e2) == self.n:
                            info2 = dict(info, reopened=True, trailing_bytes=0)
                            cost = 2 + self._cost(merged, alt=self.alt_quote, eof=False)
                            if best is None or cost < best[0]:
                                best = (cost, merged, info2)
                            break
                # 宽松 2：对象已完整，尾部跟着模型自导自演的垃圾（工具结果/下一个调用）
                dropped = self.n - tail
                cost = 10 + dropped + self._cost(val, alt=self.alt_quote, eof=self.eof_closed)
                if best is None or cost < best[0]:
                    best = (cost, val, dict(info, trailing_bytes=dropped))
        except _Budget:
            raise ArgsParseError("ambiguous", "参数歧义过多（超过回溯预算）", text=self.t, pos=i)
        if best is not None:
            self._last_info = best[2]
            return best[1]
        if self.t[i] == "{" or self.unterminated:
            raise ArgsParseError("unterminated", "字符串/对象没有收尾（疑似输出被截断）",
                                 text=self.t, pos=i)
        raise ArgsParseError("syntax", "无法把参数解析成对象", text=self.t, pos=i)

    # ---- 候选排序 ----
    _PROTOCOL_TOKENS = ("<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>",
                        "<|channel>", "<channel|>")

    def _cost(self, val: Dict[str, Any], *, alt: bool, eof: bool) -> int:
        """给一个宽松候选打分（越小越好）。只看「有没有把不该并进来的东西吞进来」。

        - 值里出现协议控制符（`<|tool_call>` / `<|tool_response>` …）⇒ 肯定吞错了：
          这些 token 不可能合法出现在工具参数里（实测：模型在参数尾巴里自导自演工具结果）
        - 用了反引号做分隔符 ⇒ 强证据（源码里的反引号会被模型转义成 `\\``）
        - 缺外层 `}` / 续写：轻微罚分
        """
        cost = 0
        if any(tok in json.dumps(val, ensure_ascii=False) for tok in self._PROTOCOL_TOKENS):
            cost += 1_000_000
        if alt:
            cost -= 10_000
        if eof:
            cost += 100
        return cost

    # ---- 对象 ----
    def _obj(self, i: int, closing: Optional[str]) -> Iterator[Tuple[Dict[str, Any], int]]:
        yield from self._obj_acc(i, closing, {})

    def _obj_acc(self, i: int, closing: Optional[str],
                 acc: Dict[str, Any]) -> Iterator[Tuple[Dict[str, Any], int]]:
        self._tick()
        i = self._ws(i)
        t, n = self.t, self.n
        if i >= n:
            if closing is None:
                yield (dict(acc), i)
            return
        if closing is not None and t[i] == closing:
            yield (dict(acc), i + 1)
            return
        if not acc and closing is not None and t[i] == "{":
            # 模型偶尔自己输出 JSON 风格 `{{...}}`（旧代码在这一层少补一个 `}`）
            for inner, j in self._obj(i + 1, "}"):
                j = self._ws(j)
                if j < n and t[j] == closing:
                    yield (inner, j + 1)
            return
        if acc:
            # 非首个键之前必须有逗号
            if t[i] != ",":
                return
            i = self._ws(i + 1)
        key = self._key(i)
        if key is None:
            return
        key, i = key
        i = self._ws(i)
        if i >= n or t[i] != ":":
            return
        for val, j in self._value(i + 1):
            acc2 = dict(acc)
            acc2[key] = val
            j = self._ws(j)
            if j < n and t[j] == ",":
                # 把逗号留给下一层判断（_obj_acc 自己会吃掉它），否则会双重消费
                yield from self._obj_acc(j, closing, acc2)
            elif closing is None:
                if j >= n:
                    yield (acc2, j)
                elif t[j] in "}]":
                    # 裸 body 走到多余的结束符：当作它到此为止（由上层继续/判尾）
                    yield (acc2, j + 1)
            elif j < n and t[j] == closing:
                yield (acc2, j + 1)
            elif j >= n and self.allow_eof_close:
                # 值已完整收尾，缺的只是外层 `}`（旧垫片的信封缺口）
                self.eof_closed = True
                yield (acc2, j)

    def _key(self, i: int) -> Optional[Tuple[str, int]]:
        """读一个 key：扫到 `:` 为止（容忍 `"key` / `key` / `"key"` / `<|"|>key<|"|>`）。"""
        t, n = self.t, self.n
        j = i
        while j < n:
            self._tick()
            c = t[j]
            if c == ":":
                break
            if c in "{}[],":
                return None
            j += 1
        else:
            return None
        raw = t[i:j].strip()
        for tok in (QUOTE_TOKEN, '"', "`"):
            raw = raw.replace(tok, "")
        raw = raw.strip()
        if not _KEY_RE.match(raw):
            return None
        return raw, j

    # ---- 数组 ----
    def _arr(self, i: int) -> Iterator[Tuple[List[Any], int]]:
        yield from self._arr_acc(i, [])

    def _arr_acc(self, i: int, acc: List[Any]) -> Iterator[Tuple[List[Any], int]]:
        self._tick()
        i = self._ws(i)
        t, n = self.t, self.n
        if i < n and t[i] == "]":
            yield (list(acc), i + 1)
            return
        if acc:
            if i >= n or t[i] != ",":
                return
            i = self._ws(i + 1)
        for val, j in self._value(i):
            j2 = self._ws(j)
            if j2 < n and t[j2] == ",":
                yield from self._arr_acc(j2, acc + [val])
            elif j2 < n and t[j2] == "]":
                yield (acc + [val], j2 + 1)

    # ---- 值 ----
    def _value(self, i: int) -> Iterator[Tuple[Any, int]]:
        self._tick()
        i = self._ws(i)
        t, n = self.t, self.n
        if i >= n:
            return
        c = t[i]
        if c == "{":
            yield from self._obj(i + 1, "}")
        elif c == "[":
            yield from self._arr(i + 1)
        elif self._is_quote(i):
            yield from self._string(i, QUOTE_TOKEN)
        elif c == '"':
            yield from self._string(i, '"')
        elif c == "`" and self.lenient:
            self.alt_quote = True
            yield from self._string(i, "`")
        else:
            j = i
            while j < n and t[j] not in _VALUE_STOP:
                self._tick()
                j += 1
            yield (self._scalar(t[i:j].strip()), j)

    @staticmethod
    def _scalar(raw: str) -> Any:
        low = raw.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low == "null":
            return None
        if raw == "":
            return ""
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            return raw

    # ---- 字符串 ----
    def _string(self, i: int, tok: str) -> Iterator[Tuple[str, int]]:
        start = i + len(tok)
        t = self.t
        pos = start
        while True:
            self._tick()
            k = t.find(tok, pos)
            if k < 0:
                self.unterminated = True  # 字符串没有结束分隔符（截断）
                return
            nxt = self._ws(k + len(tok))
            if nxt >= self.n or t[nxt] in _VALUE_STOP:
                yield (self._decode(t[start:k]), k + len(tok))
            pos = k + len(tok)
            if self.lenient and tok != "`":
                # 宽松：模型偶尔用反引号当分隔符（实测 1/31）
                while True:
                    kb = t.find("`", pos)
                    if kb < 0:
                        break
                    nb = self._ws(kb + 1)
                    if nb >= self.n or t[nb] in _VALUE_STOP:
                        self.alt_quote = True
                        yield (self._decode(t[start:kb]), kb + 1)
                    pos = kb + 1

    @staticmethod
    def _decode(raw: str) -> str:
        """把原文值还原成「模型想写的那段文本」。

        只还原模型自己加的转义（`\\"` `\\'` `` \\` ``）；其它反斜杠是源码内容，保留。
        """
        if "\\" not in raw and QUOTE_TOKEN not in raw:
            return raw
        out: List[str] = []
        i, n = 0, len(raw)
        while i < n:
            if raw.startswith(QUOTE_TOKEN, i):
                out.append('"')
                i += len(QUOTE_TOKEN)
                continue
            c = raw[i]
            if c == "\\" and i + 1 < n and raw[i + 1] in _ESCAPABLE:
                out.append(raw[i + 1])
                i += 2
                continue
            out.append(c)
            i += 1
        return "".join(out)


# ---------------------------------------------------------------- 对外 API

def parse_tool_arguments(text: str) -> Dict[str, Any]:
    """把模型输出的工具参数原文解析成 dict；失败抛 ArgsParseError（不静默补全）。"""
    return _Parser(text).parse()


def parse_tool_arguments_ex(text: str, *, lenient: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """同 `parse_tool_arguments`，额外返回诊断信息（审计用，不进 arguments）。

    info 字段（每个都是「用了哪种宽松」的显式计数，不静默）：
      eof_closed      原文缺外层 `}`，值本身完整（旧垫片只补 `{` 不补 `}`）
      alt_quote       把反引号当成了字符串分隔符
      reopened        外层 `}` 提前闭合后用 `,"key":...` 续写，已合并
      trailing_bytes  对象已完整，尾部还有 N 字节模型垃圾被忽略
    """
    p = _Parser(text, lenient=lenient)
    obj = p.parse()
    info = getattr(p, "_last_info", None) or {
        "eof_closed": p.eof_closed, "alt_quote": p.alt_quote,
        "reopened": p.reopened, "trailing_bytes": p.trailing_bytes}
    return obj, info


def dumps(text: str) -> str:
    """解析并生成 OpenAI `tool_calls[].function.arguments` 需要的 JSON 字符串。

    解析失败时**原样返回**（`ensure_ascii=False` 无关紧要），让客户端按非法 JSON
    报错并把原文回给模型——垫片不替模型「补全」，见 #1339 关闭条件 2。
    """
    return json.dumps(parse_tool_arguments(text), ensure_ascii=False)


def try_dumps(text: str) -> Tuple[str, Optional[ArgsParseError]]:
    """同 `dumps`，但把失败原因一并返回（调用方用于服务端日志/审计）。"""
    try:
        return dumps(text), None
    except ArgsParseError as e:
        return text, e


# ---------------------------------------------------------------- DSL 提取

_TOOL_START = re.compile(r"<\|tool_call>\s*call:([\w\-]+)\s*")
_TOOL_END = "<tool_call|>"


def _find_string_close(text: str, i: int = 0) -> Optional[int]:
    """从 i 起找 `<|"|>` 字符串的结束分隔符位置（用「后面必须是结构符」判定）。"""
    n = len(text)
    pos = i
    while True:
        k = text.find(QUOTE_TOKEN, pos)
        if k < 0:
            return None
        nxt = k + len(QUOTE_TOKEN)
        while nxt < n and text[nxt] in _WS:
            nxt += 1
        if nxt >= n or text[nxt] in _VALUE_STOP:
            return k
        pos = k + len(QUOTE_TOKEN)


def _scan_braced(text: str, i: int) -> Tuple[str, int, bool]:
    """从 `{`（位置 i）扫到配对的 `}`，跳过 `<|"|>` 字符串里的花括号。

    出参 (内层原文, 结束位置, 是否闭合)。不闭合 = 模型输出被截断，
    调用方必须让它失败可见（#1339 关闭条件 2），不许静默补全。
    """
    n = len(text)
    depth = 0
    j = i
    while j < n:
        if text.startswith(QUOTE_TOKEN, j):
            k = _find_string_close(text, j + len(QUOTE_TOKEN))
            if k is None:
                return text[i + 1:], n, False
            j = k + len(QUOTE_TOKEN)
            continue
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j], j + 1, True
        j += 1
    return text[i + 1:], n, False


def split_tool_calls(content: str) -> List[Dict[str, Any]]:
    """从模型正文里抽出所有 `<|tool_call>call:name{...}`。

    出参每项：`{"name", "args_raw", "complete"}`。`complete=False` 表示花括号没闭合
    （输出被截断）——仍然返回，让参数层明确报错，而不是把整段当正文吞掉。
    """
    out: List[Dict[str, Any]] = []
    for m in _TOOL_START.finditer(content):
        i = m.end()
        if i < len(content) and content[i] == "{":
            inner, end, complete = _scan_braced(content, i)
        else:
            j = content.find(_TOOL_END, i)
            complete = j >= 0
            inner = content[i:j] if complete else content[i:]
            end = (j + len(_TOOL_END)) if complete else len(content)
        out.append({"name": m.group(1), "args_raw": inner,
                    "complete": complete, "start": m.start(), "end": end})
    return out

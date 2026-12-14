#!/usr/bin/env python3
"""tool_args 的单元测试（不需要 GPU/模型，`python3 test_tool_args.py` 直接跑）。

照 #1339 的关闭条件组织：
- 正控：源码含引号/反斜杠/反引号时，参数必须解析出与原值逐字节相同的 payload；
- 负控：截断的参数必须**报错**，不许静默补全（`parse` 抛异常、`split_tool_calls` 标 complete=False）。
"""
from __future__ import annotations

import json
import unittest

from tool_args import (ArgsParseError, dumps, parse_tool_arguments,
                        parse_tool_arguments_ex, split_tool_calls, try_dumps)

Q = '<|"|>'


class TestRawDsl(unittest.TestCase):
    """原生 DSL（模型真实输出形态）。"""

    def test_simple(self):
        self.assertEqual(parse_tool_arguments(f"command:{Q}ls -R{Q}"), {"command": "ls -R"})

    def test_number_and_bool(self):
        got = parse_tool_arguments(f"limit:3,all:true,name:{Q}x{Q}")
        self.assertEqual(got, {"limit": 3, "all": True, "name": "x"})

    def test_nested_list_of_objects(self):
        raw = (f"edits:[{{newText:{Q}a{Q},oldText:{Q}b{Q}}}],"
               f"path:{Q}f.py{Q}")
        self.assertEqual(parse_tool_arguments(raw),
                         {"edits": [{"newText": "a", "oldText": "b"}], "path": "f.py"})

    def test_value_keeps_braces_and_colons(self):
        """值里的 `{}` `:` 不能影响结构（旧正则的三个硬伤之一）。"""
        code = 'per_task = {"a": 1}\ntry:\n    x = 1\nexcept ValueError as e:\n    pass'
        got = parse_tool_arguments(f"command:{Q}cat <<EOF > x.py\n{code}\nEOF{Q}")
        self.assertEqual(got["command"], f"cat <<EOF > x.py\n{code}\nEOF")

    def test_literal_quotes_inside_value(self):
        """#1339 主病灶：值里直接写 `"`（Python 代码），不能提前结束字符串。"""
        code = 'ap.add_argument("--boot-grace-min", type=int)'
        got = parse_tool_arguments(f"command:{Q}echo {code}{Q}")
        self.assertEqual(got["command"], f"echo {code}")

    def test_nested_quote_token_is_literal(self):
        """值里出现 `<|"|>`（模型用它表示字面引号）时不得当成结束分隔符。"""
        raw = f"newText:{Q}print({Q}hi{Q}){Q}"
        self.assertEqual(parse_tool_arguments(raw), {"newText": 'print("hi")'})

    def test_quote_followed_by_comma_in_code(self):
        """`foo("a", "b")`：中间的 `"` 后面是逗号，靠回溯选对真正的结束符。"""
        raw = f"command:{Q}foo(\"a\", \"b\"){Q}"
        self.assertEqual(parse_tool_arguments(raw), {"command": 'foo("a", "b")'})

    def test_model_escapes_quotes_and_backticks(self):
        """模型会转义 `\\"` 和 `` \\` ``；这两个要还原，否则代码里会多出反斜杠。"""
        raw = f"command:{Q}printf \\\"\\\"\\\"doc\\\"\\\"\\\"\\n echo \\`ls\\`{Q}"
        self.assertEqual(parse_tool_arguments(raw)["command"],
                         'printf """doc"""\\n echo `ls`')

    def test_backslash_is_preserved(self):
        """`\\n` `\\t` `\\\\t` 是源码内容，必须原样保留（按 JSON 反转义会毁代码）。"""
        code = 'line.rstrip("\\n").replace("\\\\t", "\\t")'
        got = parse_tool_arguments(f"newText:{Q}{code}{Q}")
        self.assertEqual(got["newText"], code)

    def test_json_style_double_braces(self):
        """模型偶尔自己输出 JSON 风格 `{{...}}`：旧代码会少一个 `}`。"""
        raw = '{"command":"ls -R"}'
        self.assertEqual(parse_tool_arguments(raw), {"command": "ls -R"})
        self.assertEqual(parse_tool_arguments(f"{{{raw}}}"), {"command": "ls -R"})

    def test_output_is_valid_json(self):
        raw = f"edits:[{{newText:{Q}ap.add_argument(\"--x\"){Q}}}],path:{Q}a.py{Q}"
        text = dumps(raw)
        self.assertEqual(json.loads(text)["edits"][0]["newText"],
                         'ap.add_argument("--x")')


class TestLenientLegacy(unittest.TestCase):
    """被旧垫片洗过的历史形态（缺外层 `}` / 反引号 / 外层提前闭合）。"""

    def test_missing_outer_brace(self):
        # 旧垫片只补 `{` 不补 `}`：实测 23/31 是这种
        raw = '{"command":"cat <<EOF > x\necho "hi"\nEOF\n"'
        obj, info = parse_tool_arguments_ex(raw)
        self.assertEqual(obj["command"], 'cat <<EOF > x\necho "hi"\nEOF\n')
        self.assertTrue(info["eof_closed"])

    def test_lenient_not_default(self):
        # 严格模式只容忍「缺外层 `}`」这一种信封缺口；其余宽松项（续写/反引号/尾部垃圾）默认关闭
        obj, info = parse_tool_arguments_ex('{"command":"abc"')
        self.assertEqual(obj, {"command": "abc"})
        self.assertTrue(info["eof_closed"])
        self.assertFalse(info["reopened"] or info["alt_quote"] or info["trailing_bytes"])

    def test_reopened_after_early_close(self):
        raw = '{"edits":[{"newText":"a"}]},"path":"f.py"}'
        obj, info = parse_tool_arguments_ex(raw, lenient=True)
        self.assertEqual(obj, {"edits": [{"newText": "a"}], "path": "f.py"})
        self.assertTrue(info["reopened"])


class TestNegativeControls(unittest.TestCase):
    """关闭条件 2：截断必须明确报错，不许静默补全。"""

    def test_truncated_string(self):
        raw = f"command:{Q}cat <<EOF > x.py\nprint(1)\n" + "x" * 200
        with self.assertRaises(ArgsParseError) as cm:
            parse_tool_arguments(raw)
        self.assertEqual(cm.exception.reason, "unterminated")

    def test_truncated_after_value(self):
        with self.assertRaises(ArgsParseError):
            parse_tool_arguments('{"command":"ls","pa')

    def test_empty(self):
        with self.assertRaises(ArgsParseError) as cm:
            parse_tool_arguments("   ")
        self.assertEqual(cm.exception.reason, "empty")

    def test_try_dumps_returns_original_on_failure(self):
        raw = f"command:{Q}unterminated"
        text, err = try_dumps(raw)
        self.assertEqual(text, raw)      # 原文回传，不补全
        self.assertIsNotNone(err)

    def test_split_tool_calls_marks_truncated(self):
        content = f"<|tool_call>call:bash{{command:{Q}ls -R{Q}"
        calls = split_tool_calls(content)
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0]["complete"])

    def test_split_tool_calls_complete(self):
        content = f'<|tool_call>call:bash{{command:{Q}ls -R{Q}}}<tool_call|>'
        calls = split_tool_calls(content)
        self.assertEqual(calls[0]["name"], "bash")
        self.assertTrue(calls[0]["complete"])
        self.assertEqual(parse_tool_arguments(calls[0]["args_raw"]), {"command": "ls -R"})

    def test_split_skips_braces_inside_strings(self):
        content = f'<|tool_call>call:bash{{command:{Q}echo {{}} {Q}}}<tool_call|>'
        calls = split_tool_calls(content)
        self.assertEqual(parse_tool_arguments(calls[0]["args_raw"]), {"command": "echo {} "})

    def test_multiple_calls(self):
        content = (f'<|tool_call>call:a{{x:{Q}1{Q}}}<tool_call|>'
                   f'<|tool_call>call:b{{y:{Q}2{Q}}}<tool_call|>')
        calls = split_tool_calls(content)
        self.assertEqual([c["name"] for c in calls], ["a", "b"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

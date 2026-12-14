import json
import os
import re
import time
import uuid
import threading
import itertools
from typing import Dict, Any, List, Optional, Tuple
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

# 本机固定只用 1 号 P40（单卡 24GB 装得下：16GB 权重 + 16K KV ~3GB + 缓冲 ≈ 20GB）。
# GPU0 常驻 OCR 服务，按 C-Land 分卡并行惯例 gemma 独占 GPU1（免 PCIe 卡间同步，decode 更快）。
# 如需临时改卡/临时双卡：启动前显式 export CUDA_VISIBLE_DEVICES=... 即可覆盖 setdefault。
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

from llama_cpp import Llama

from tool_args import ArgsParseError, parse_tool_arguments_ex, split_tool_calls

# --- 0. 单模型垫片（single-model shim）的契约常量 ---
# 本进程只加载下面这一个 GGUF，没有多模型路由能力。OpenAI 客户端都会带 model 字段，
# 历史调用方用过 gemma4 / gemma-4 / gemma-4-26b 等别名 ⇒ 全部映射到本进程唯一模型。
# 未知 model 一律 404 model_not_found（改前是静默 200，客户端打错模型名也发现不了；
# 见 Gitea base/cland-crawler#766）。
MODEL_PATH = "/mnt/data/ai_workspace/models/gemma-4-26B-A4B-it-UD-Q4_K_M/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"

# 响应里回写的规范 id（不再是 gguf 绝对路径）
SERVED_MODEL_ID = os.environ.get("GEMMA4_SERVED_MODEL_ID", "gemma-4-26b-a4b")

_MODEL_ALIASES = {
    SERVED_MODEL_ID,
    "gemma4",
    "gemma-4",
    "gemma-4-26b",
    "gemma-4-26b-a4b",
    "gemma-4-26b-a4b-it-ud-q4_k_m",
    os.path.basename(MODEL_PATH),
    os.path.splitext(os.path.basename(MODEL_PATH))[0],
    MODEL_PATH,
}
# 兜底：新增调用方若用了别的别名，可用 GEMMA4_MODEL_ALIASES="a,b" 追加，无需改代码
_MODEL_ALIASES |= {
    a.strip() for a in os.environ.get("GEMMA4_MODEL_ALIASES", "").split(",") if a.strip()
}
_MODEL_ALIASES_LC = {a.lower() for a in _MODEL_ALIASES}


def is_known_model(name: str) -> bool:
    """判断请求里的 model 是否属于本进程唯一模型的别名表（大小写不敏感）。

    入参: name —— 请求体里的 model 字符串。
    出参: 命中别名表返回 True；空串由调用方视为"未指定"，不在此判定。
    """
    return name.strip().lower() in _MODEL_ALIASES_LC


# --- 1. 初始化模型 ---
# 模板适配：llama-cpp-python >= 0.3.20 会自动使用 GGUF 内嵌的官方 chat_template
# （Jinja2ChatFormatter），不再需要手写 GEMMA_4_JINJA。
# n_ctx 注意：131072 的 KV cache 约 32GB（f16），P40 24GB 装不下，实测 16384 稳妥。
llm = Llama(
    model_path=MODEL_PATH,
    n_gpu_layers=-1,
    n_ctx=16384,
    flash_attn=True,
    verbose=False,
)

# --- 2. 协议转换层（引擎不做 Gemma DSL -> OpenAI JSON 的解析，这里补上） ---

def normalize_tool_args(args_raw: str, req: str = "") -> str:
    """DSL/半 JSON 工具参数 -> OpenAI `arguments` 字段（合法 JSON 字符串）。

    改前（#1339）：这里是三步正则——把分隔符 `<|"|>` 换成 `"`、给裸 key 补引号、
    缺 `{` 补 `{`。它既不转义值里的 `"`、又把值内部的 `word:` 当 key 改写、
    还只补 `{` 不补 `}`；实测 31/124 = 25% 的工具调用因此不是合法 JSON
    （bash 21 / edit 10），源码含引号/反斜杠时必挂。

    现在两条路：
      1) 严格解析（原生 DSL / 模型自己写的 JSON 都吃）—— 成功后 `json.dumps` 出合法 JSON；
      2) 严格失败时用**宽松**兼容层（只面对被旧垫片洗过的历史形态：缺外层 `}`、
         反引号当分隔符、外层括号提前闭合），用了哪种宽松都会打日志，不静默；
      3) 两条都失败 ⇒ **原样回传**原文，让客户端按非法 JSON 报错并把原文回给模型。
         截断的参数绝不补全（#1339 关闭条件 2）。
    """
    err: Optional[ArgsParseError] = None
    for lenient in (False, True):
        try:
            obj, info = parse_tool_arguments_ex(args_raw, lenient=lenient)
        except ArgsParseError as e:
            err = e
            continue
        used = [k for k, v in info.items() if v]
        if used or lenient:
            print(f"[args-parse]{req} {'lenient' if lenient else 'strict'} "
                  f"len={len(args_raw)} 宽松项={used or '-'}", flush=True)
        return json.dumps(obj, ensure_ascii=False)
    print(f"[args-parse]{req} FAIL reason={err.reason} pos={err.pos} len={len(args_raw)} "
          f"detail={err.detail}", flush=True)
    return args_raw


def parse_gemma_content(content: str, req: str = "") -> Tuple[str, List[Dict], str]:
    """把 Gemma 原生 DSL 文本拆成 (thought, tool_calls, clean_text)"""
    # 提取思考内容 <|channel>thought...<channel|>
    thought = ""
    thought_match = re.search(r"<\|channel>thought\n?(.*?)(?:\n?<channel\|>|$)", content, re.DOTALL)
    if thought_match:
        thought = thought_match.group(1).strip()

    # 提取工具调用：按花括号配对扫（不再用 `\{(.*?)\}`——它会把模型自己写的
    # JSON 风格 `{{...}}` 的外层吃掉，也会把截断的调用整段丢弃）
    tool_calls = []
    spans: List[Tuple[int, int]] = []
    for i, call in enumerate(split_tool_calls(content)):
        name, args_raw = call["name"], call["args_raw"]
        if not call["complete"]:
            print(f"[args-parse]{req} TRUNCATED tool={name} len={len(args_raw)} "
                  f"（花括号未闭合，参数按原文回传）", flush=True)
        tool_calls.append({
            "id": f"call_{i}_{name}",
            "type": "function",
            "function": {"name": name, "arguments": normalize_tool_args(args_raw, req)},
        })
        spans.append((call["start"], call["end"]))

    # 清洗正文：去掉 thought / tool_call 片段 / 边界标签
    clean = re.sub(r"<\|channel>thought.*?(?:<channel\|>|$)", "", content, flags=re.DOTALL)
    for s, e in reversed(spans):
        clean = clean[:s] + clean[e:]
    clean = re.sub(r"<\|tool_call>.*?<tool_call\|>", "", clean, flags=re.DOTALL)
    clean = re.sub(r"<\|tool_call>.*$", "", clean, flags=re.DOTALL)
    clean = re.sub(r"<\|tool_response>.*?(?:<tool_response\|>|$)", "", clean, flags=re.DOTALL)
    for tag in ["<|turn>", "<turn|>", "<bos>", "<eos>", "<|channel>", "<channel|>", "<|tool_response>", "<tool_response|>"]:
        clean = clean.replace(tag, "")
    clean = clean.strip()

    # OpenAI 语义：有工具调用时正文应为空（tool_calls 与 content 互斥）
    if tool_calls:
        clean = ""

    return thought, tool_calls, clean


def to_openai_response(r: Dict[str, Any], thought: str, tool_calls: List[Dict], clean: str) -> Dict[str, Any]:
    """组装 OpenAI 格式响应"""
    message = {"role": "assistant", "content": clean if clean else None}
    if thought:
        message["reasoning_content"] = thought
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": r.get("id", "chatcmpl-gemma"),
        "object": "chat.completion",
        "created": r.get("created"),
        "model": SERVED_MODEL_ID,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        "usage": r.get("usage", {}),
    }


# --- 3. API 服务 ---

app = FastAPI(title="Gemma-4 OpenAI Converter")

_counter = itertools.count(1)

THOUGHT_CLOSED = re.compile(r"<\|channel>thought\n?(.*?)\n?<channel\|>", re.DOTALL)


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _make_tool_call(call: Dict[str, Any], idx: int, req: str = "") -> dict:
    name, args_raw = call["name"], call["args_raw"]
    if not call.get("complete", True):
        print(f"[args-parse]{req} TRUNCATED tool={name} len={len(args_raw)} "
              f"（流式结束时花括号未闭合，参数按原文回传）", flush=True)
    return {
        "id": f"call_{idx}_{name}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": normalize_tool_args(args_raw, req),
        },
    }


async def stream_generator(kwargs: Dict[str, Any], chunk_meta: Dict[str, Any], req: str = ""):
    """流式输出：缓冲跨 token 的 DSL，完整时转换；thought 转 reasoning_content；
    工具调用 DSL 一旦出现即暂停下发普通文本，防止标签泄漏，匹配后物理截断。

    chunk_meta 携带 OpenAI chunk 必填的 id/object/created/model（改前缺失，
    与非流式响应不对称；见 Gitea base/cland-crawler#766），每帧都带上。
    """
    buffer = ""
    tool_idx = 0

    def frame(payload: Dict[str, Any]) -> str:
        """组装一帧 SSE：chunk_meta 打底 + 本帧内容。"""
        return sse({**chunk_meta, **payload})

    for chunk in llm.create_chat_completion(**kwargs):
        choices = chunk.get("choices") or []
        if not choices:
            # usage 等尾包透传
            yield frame(chunk)
            continue
        token = (choices[0].get("delta") or {}).get("content") or ""
        buffer += token

        # 1) 完整工具调用 -> OpenAI tool_calls delta，物理截断
        calls = split_tool_calls(buffer)
        if calls and calls[0]["complete"]:
            tc = _make_tool_call(calls[0], tool_idx, req)
            tool_idx += 1
            yield frame({"choices": [{"delta": {"content": None, "tool_calls": [tc]},
                                   "finish_reason": "tool_calls"}]})
            yield "data: [DONE]\n\n"
            return

        # 2) 完整 thought 块 -> reasoning_content delta
        tm = THOUGHT_CLOSED.search(buffer)
        if tm:
            t = tm.group(1).strip()
            if t:
                yield frame({"choices": [{"delta": {"reasoning_content": t},
                                       "finish_reason": None}]})
            buffer = buffer[tm.end():]

        # 3) 工具调用 DSL 进行中：暂停下发，等闭合匹配
        if "<|tool_call" in buffer:
            continue

        # 4) 下发安全前缀（暂缓尾部未闭合的标签）
        safe_len = len(buffer)
        li = buffer.rfind("<")
        if li != -1 and ">" not in buffer[li:]:
            safe_len = li
        safe = buffer[:safe_len]
        if safe:
            yield frame({"choices": [{"delta": {"content": safe},
                                   "finish_reason": None}]})
        buffer = buffer[safe_len:]

    # 收尾：流结束时还停在工具调用里 ⇒ 参数被截断，也要作为 tool_call 发出去
    # （让参数层明确报错；吞成正文等于静默失败，见 #1339 关闭条件 2）
    tail_calls = split_tool_calls(buffer)
    if tail_calls:
        tc = _make_tool_call(tail_calls[0], tool_idx, req)
        yield frame({"choices": [{"delta": {"content": None, "tool_calls": [tc]},
                               "finish_reason": "tool_calls"}]})
        yield "data: [DONE]\n\n"
        return

    # 剩余无标签文本 + stop
    clean = buffer.replace("<|channel>", "").replace("<channel|>", "").strip()
    if clean:
        yield frame({"choices": [{"delta": {"content": clean}, "finish_reason": None}]})
    yield frame({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_endpoint(request: Request):
    _req_id = next(_counter)
    _t0 = time.time()
    body = await request.json()
    messages = body.get("messages", [])
    tools = body.get("tools")  # 透传给模板渲染，让模型知道可用工具
    requested_model = (body.get("model") or "").strip()
    print(f"[req#{_req_id}] ENTER thr={threading.current_thread().name} "
          f"stream={bool(body.get('stream'))} max_tokens={body.get('max_tokens')} "
          f"model={requested_model or '<unset>'}", flush=True)

    # 单模型垫片也要守 OpenAI 语义：未知模型报错，而不是静默跑本机模型
    if requested_model and not is_known_model(requested_model):
        print(f"[req#{_req_id}] REJECT model={requested_model!r} 不在别名表 "
              f"{sorted(_MODEL_ALIASES_LC)}", flush=True)
        return JSONResponse(
            status_code=404,
            content={"error": {
                "message": f"The model `{requested_model}` does not exist. "
                           f"This endpoint serves a single model: `{SERVED_MODEL_ID}`.",
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }},
        )

    kwargs: Dict[str, Any] = dict(
        messages=messages,
        max_tokens=body.get("max_tokens", 4096),
        temperature=body.get("temperature", 0.7),
    )
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = body.get("tool_choice", "auto")
        # 物理截断：模型输出 tool_call 后立即停止，防止它自导自演工具结果
        kwargs["stop"] = ["<|tool_response|>", "<tool_response|>"]

    if body.get("stream"):
        kwargs["stream"] = True
        chunk_meta = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": SERVED_MODEL_ID,
        }
        return StreamingResponse(stream_generator(kwargs, chunk_meta, f"#{_req_id}"),
                                 media_type="text/event-stream")

    r = llm.create_chat_completion(**kwargs)
    print(f"[req#{_req_id}] DONE  thr={threading.current_thread().name} total={time.time()-_t0:.2f}s "
          f"p={r.get('usage',{}).get('prompt_tokens')} c={r.get('usage',{}).get('completion_tokens')}", flush=True)

    content = r["choices"][0]["message"].get("content") or ""
    thought, tool_calls, clean = parse_gemma_content(content, f"#{_req_id}")
    return to_openai_response(r, thought, tool_calls, clean)


if __name__ == "__main__":
    import uvicorn
    # http="h11"：httptools 解析器在遇到 `Upgrade: h2c`（明文 HTTP/2 升级，Reactor Netty/AgentScope 会发）
    # 时会丢请求体 ⇒ 端点收到空 body ⇒ JSONDecodeError → 500。
    # 实测对照（同一 app、同一 body）：
    #   httptools + Upgrade:h2c → body 为空
    #   h11      + Upgrade:h2c → body 完整
    # 本服务是「本机小请求 + 流式」，h11 的解析开销可忽略。
    uvicorn.run(app, host="0.0.0.0", port=10303, http="h11")

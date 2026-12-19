"""SparkTalk's local Gemma 4 OpenAI adapter. One event loop owns the CUDA engine."""

import asyncio
import base64
import io
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path

from aiohttp import web
from jinja2.sandbox import ImmutableSandboxedEnvironment
from PIL import Image

MODEL = "gemma-4-31b-it-exl3"
CONTEXT = 65536
TARGET = Path(os.environ.get("GEMMA_TARGET", "/models/target"))
ASSISTANT = Path(os.environ.get("GEMMA_ASSISTANT", "/models/assistant"))
CALL = "<|tool_call>"
END_CALL = "<tool_call|>"
THINK = "<|channel>thought\n"
END_THINK = "<channel|>"
QUOTE = '<|"|>'


def parse_call(text, index, allowed):
    name, sep, tail = text.strip().removeprefix("call:").partition("{")
    if not sep or name not in allowed:
        raise ValueError("unexpected tool name")
    # Gemma surrounds strings with special tokens and emits unquoted object keys.
    parts = ("{" + tail).split(QUOTE)
    if len(parts) % 2 == 0:
        raise ValueError("incomplete tool argument")
    for i, value in enumerate(parts):
        if i % 2:
            parts[i] = json.dumps(value, ensure_ascii=False)
        else:
            parts[i] = re.sub(r"([{,]\s*)([\w.-]+)\s*:", r'\1"\2":', value)
    args = json.loads("".join(parts))
    return {
        "index": index,
        "id": "call_" + uuid.uuid4().hex[:16],
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def prepare(body):
    messages = []
    images = []
    names = {}
    for source in body["messages"]:
        msg = dict(source)
        role = msg["role"]
        if role == "tool":
            if not messages or messages[-1]["role"] != "assistant":
                raise ValueError("tool result without assistant")
            name = names.get(msg.get("tool_call_id")) or msg.get("name")
            if not name:
                raise ValueError("unknown tool call")
            messages[-1].setdefault("tool_responses", []).append(
                {"name": name, "response": msg["content"]}
            )
            continue
        if role not in ("system", "developer", "assistant", "user"):
            raise ValueError("unsupported role")
        for call in msg.get("tool_calls") or []:
            fn = call["function"]
            names[call.get("id")] = fn["name"]
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"] or "{}")
        if isinstance(msg.get("content"), list):
            parts = []
            for part in msg["content"]:
                if part["type"] == "text":
                    parts.append(part)
                    continue
                if part["type"] != "image_url" or len(images) >= 8:
                    raise ValueError("expected text or up to 8 inline images")
                url = part["image_url"]["url"]
                if not url.startswith("data:image/") or ";base64," not in url:
                    raise ValueError("only inline base64 image URLs are accepted")
                with Image.open(
                    io.BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))
                ) as im:
                    if im.width * im.height > 24000000:
                        raise ValueError("image too large")
                    images.append(im.convert("RGB"))
                parts.append({"type": "image"})
            msg["content"] = parts
        messages.append(msg)
    if not messages:
        raise ValueError("empty messages")
    return messages, images


class Engine:
    def __init__(self):
        from exllamav3 import AsyncGenerator, Cache, Config, Model, Tokenizer

        cfg = Config.from_directory(str(TARGET))
        model = Model.from_config(cfg)
        draft = Model.from_config(Config.from_directory(str(ASSISTANT)))
        cache = Cache(model, max_num_tokens=CONTEXT, max_batch_size=4, max_history=9)
        dc = Cache(draft, max_num_tokens=CONTEXT, max_batch_size=4, max_history=9)
        model.load(
            device="cuda:0", max_batch_size=4, max_chunk_size=2048, draft_model=draft
        )
        self.tok = Tokenizer(cfg)
        self.vision = Model.from_config(cfg, component="vision")
        self.vision.load(device="cuda:0")
        self.generator = AsyncGenerator(
            model=model,
            cache=cache,
            tokenizer=self.tok,
            draft_model=draft,
            draft_cache=dc,
            num_draft_tokens=9,
            max_batch_size=4,
            max_chunk_size=2048,
            dynamic_draft_tokens=False,
            record_draft_stats=True,
        )
        self.template = ImmutableSandboxedEnvironment().from_string(
            (TARGET / "chat_template.jinja").read_text()
        )
        self.slots = asyncio.Semaphore(4)

    def job(self, body):
        from exllamav3 import AsyncJob, ComboSampler, LLGuidanceFilter

        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            raise ValueError("messages must be a list")
        messages, images = prepare(body)
        options = body.get("chat_template_kwargs") or {}
        thinking = options.get(
            "enable_thinking", body.get("enable_thinking", body.get("thinking", False))
        )
        if isinstance(thinking, dict):
            thinking = thinking.get("type") == "enabled"
        tools = [] if body.get("tool_choice") == "none" else body.get("tools") or []
        allowed = {v["function"]["name"] for v in tools}
        filters = []
        fmt = body.get("response_format") or {}
        if fmt.get("type") in ("json_schema", "json_object"):
            schema = (
                fmt["json_schema"]["schema"]
                if fmt["type"] == "json_schema"
                else {"type": "object"}
            )
            filters = [
                LLGuidanceFilter(self.tok, json_schema=schema, eos_after_completed=True)
            ]
            thinking = False
        prompt = self.template.render(
            messages=messages,
            tools=tools,
            enable_thinking=thinking,
            add_generation_prompt=True,
            bos_token="<bos>",
        )
        if prompt.count("<|image|>") != len(images):
            raise ValueError("image placeholder count mismatch")
        embeddings = []
        for im in images:
            emb = self.vision.get_image_embeddings(tokenizer=self.tok, image=im)
            prompt = prompt.replace("<|image|>", emb.text_alias, 1)
            embeddings.append(emb)
        ids = self.tok.encode(
            prompt, encode_special_tokens=True, embeddings=embeddings or None
        )
        length = ids.shape[-1]
        limit = min(
            int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096),
            CONTEXT - length - 16,
        )
        if limit <= 0:
            raise ValueError("context length exceeded")
        sampler = ComboSampler(
            temperature=float(body.get("temperature", 0)),
            top_p=float(body.get("top_p", 1)),
            top_k=int(body.get("top_k", 0)),
            rep_p=float(body.get("repetition_penalty", 1)),
            freq_p=float(body.get("frequency_penalty", 0)),
            pres_p=float(body.get("presence_penalty", 0)),
        )
        stop = body.get("stop") or []
        budget = int((body.get("custom_params") or {}).get("thinking_budget", 0))
        if budget < 0:
            raise ValueError("negative thinking budget")
        job = AsyncJob(
            self.generator,
            input_ids=ids,
            max_new_tokens=limit,
            sampler=sampler,
            stop_conditions=[1, 106, 50] + ([stop] if isinstance(stop, str) else stop),
            embeddings=embeddings or None,
            decode_special_tokens=True,
            filters=filters or None,
            seed=body.get("seed"),
        )
        return job, length, allowed, budget if thinking else 0


async def generate(job, length, allowed, budget):
    mode = "text"
    buf = ""
    calls = 0
    reasoning = 0
    async for event in job:
        if event.get("stage") != "streaming":
            continue
        buf += event.get("text", "")
        if mode == "thinking" and "token_ids" in event:
            reasoning += event["token_ids"].numel()
            if budget and reasoning >= budget and END_THINK not in buf:
                # A forced closing token alone can leave the model continuing a
                # partial thought in its answer. Restart with thinking disabled.
                yield {"restart": reasoning}
                return
        while buf:
            markers = {"thinking": [END_THINK], "call": [END_CALL]}.get(
                mode, [THINK, CALL]
            )
            matches = [(buf.index(x), x) for x in markers if x in buf]
            if not matches:
                if mode == "call":
                    break
                cut = len(buf)
                if not event["eos"]:
                    for x in markers:
                        for n in range(1, min(len(buf) + 1, len(x))):
                            if buf.endswith(x[:n]):
                                cut = min(cut, len(buf) - n)
                if cut:
                    yield {
                        "reasoning_content" if mode == "thinking" else "content": buf[
                            :cut
                        ]
                    }
                    buf = buf[cut:]
                break
            pos, marker = min(matches)
            before, buf = buf[:pos], buf[pos + len(marker) :]
            if mode == "call":
                yield {"tool_calls": [parse_call(before, calls, allowed)]}
                calls += 1
            elif before:
                yield {"reasoning_content" if mode == "thinking" else "content": before}
            mode = {THINK: "thinking", CALL: "call"}.get(marker, "text")
        if event["eos"]:
            if mode == "call":
                raise ValueError("truncated tool call")
            n = event["new_tokens"]
            usage = {
                "prompt_tokens": length,
                "completion_tokens": n,
                "total_tokens": length + n,
                "prompt_tokens_details": {
                    "cached_tokens": event.get("cached_tokens", 0)
                },
                "completion_tokens_details": {
                    "reasoning_tokens": reasoning,
                    "accepted_prediction_tokens": event.get("accepted_draft_tokens", 0),
                    "rejected_prediction_tokens": event.get("rejected_draft_tokens", 0),
                },
            }
            finish = "length" if event.get("eos_reason") == "max_new_tokens" else "stop"
            yield {"finish": "tool_calls" if calls else finish, "usage": usage}


async def chat(request):
    engine = request.app["engine"]
    async with engine.slots:
        stream = None
        job = None
        try:
            body = await request.json()
            job, length, allowed, budget = engine.job(body)
            meta = {
                "model": MODEL,
                "created": int(time.time()),
                "id": "chatcmpl-" + uuid.uuid4().hex,
            }
            message = {"role": "assistant", "content": ""}

            async def send(delta, finish=None, usage=None):
                obj = dict(
                    meta,
                    object="chat.completion.chunk",
                    choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
                )
                if usage:
                    obj.update(choices=[], usage=usage)
                await stream.write(
                    ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
                )

            if body.get("stream"):
                stream = web.StreamResponse(
                    headers={
                        "Content-Type": "text/event-stream",
                        "Cache-Control": "no-cache",
                    }
                )
                await stream.prepare(request)
                await send({"role": "assistant"})
            spent = 0
            while True:
                async for delta in generate(job, length, allowed, budget):
                    if "restart" in delta:
                        spent = delta["restart"]
                        await job.cancel()
                        cap = int(
                            body.get("max_completion_tokens")
                            or body.get("max_tokens")
                            or 4096
                        )
                        body.update(
                            chat_template_kwargs={"enable_thinking": False},
                            max_completion_tokens=max(1, cap - spent),
                        )
                        job, length, allowed, budget = engine.job(body)
                        break
                    if "finish" in delta:
                        finish, usage = delta["finish"], delta["usage"]
                        if spent:
                            usage["completion_tokens_details"]["reasoning_tokens"] += (
                                spent
                            )
                            usage["completion_tokens"] += spent
                            usage["total_tokens"] += spent
                        if stream is not None:
                            await send({}, finish)
                            if (body.get("stream_options") or {}).get("include_usage"):
                                await send({}, usage=usage)
                            await stream.write(b"data: [DONE]\n\n")
                            return stream
                        return web.json_response(
                            dict(
                                meta,
                                object="chat.completion",
                                usage=usage,
                                choices=[
                                    {
                                        "index": 0,
                                        "message": message,
                                        "finish_reason": finish,
                                    }
                                ],
                            )
                        )
                    if stream is not None:
                        await send(delta)
                    elif "tool_calls" in delta:
                        for call in delta["tool_calls"]:
                            call.pop("index")
                            message.setdefault("tool_calls", []).append(call)
                    else:
                        for k, v in delta.items():
                            message[k] = message.get(k, "") + v
                else:
                    raise RuntimeError("generator ended without a finish event")
        except (ConnectionResetError, asyncio.CancelledError):
            raise
        except Exception as exc:
            logging.exception("completion failed")
            status = (
                400
                if isinstance(exc, (ValueError, KeyError, TypeError, OSError))
                else 500
            )
            err = {
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error"
                    if status == 400
                    else "server_error",
                }
            }
            if stream is not None:
                await stream.write(
                    ("data: " + json.dumps(err) + "\n\ndata: [DONE]\n\n").encode()
                )
                return stream
            return web.json_response(err, status=status)
        finally:
            if job is not None and job.job in engine.generator.jobs:
                await job.cancel()


async def app():
    api = web.Application(client_max_size=48 * 1024**2)
    api["engine"] = Engine()

    async def health(request):
        ok = not api["engine"].generator.iteration_task.done()
        return web.json_response(
            {"status": "ok" if ok else "error"}, status=200 if ok else 503
        )

    async def models(request):
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": MODEL,
                        "object": "model",
                        "owned_by": "local",
                        "max_model_len": CONTEXT,
                    }
                ],
            }
        )

    async def shutdown(app):
        await app["engine"].generator.close()

    api.router.add_get("/health", health)
    api.router.add_get("/v1/models", models)
    api.router.add_post("/v1/chat/completions", chat)
    api.on_shutdown.append(shutdown)
    return api


if __name__ == "__main__":
    web.run_app(app(), host="0.0.0.0", port=8000, handler_cancellation=True)

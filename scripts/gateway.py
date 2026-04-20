#!/usr/bin/env python3
"""
Anthropic-to-OpenAI proxy gateway.
Converts Claude Code's v1/messages (Anthropic format) requests
to upstream v1/chat/completions (OpenAI format) requests.
"""

import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import web, ClientSession, ClientTimeout


class RequestLogger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, entry_type: str, data: dict):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": entry_type,
            **data,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class AnthropicToOpenAIConverter:
    @staticmethod
    def convert_request(body: dict, model_name: str) -> dict:
        messages = []

        if body.get("system"):
            system_content = body["system"]
            if isinstance(system_content, list):
                text_parts = []
                for block in system_content:
                    if block.get("type") == "text":
                        text_parts.append(block["text"])
                    elif block.get("type") == "thinking":
                        pass
                system_text = "\n".join(text_parts)
            else:
                system_text = str(system_content)
            messages.append({"role": "system", "content": system_text})

        for msg in body.get("messages", []):
            converted = AnthropicToOpenAIConverter._convert_message(msg)
            messages.append(converted)

        openai_body = {
            "model": model_name,
            "messages": messages,
            "stream": body.get("stream", False),
            "max_tokens": body.get("max_tokens", 4096),
            "temperature": body.get("temperature", 1.0),
            "top_p": body.get("top_p", 1.0),
        }

        if body.get("tools"):
            openai_body["tools"] = [
                AnthropicToOpenAIConverter._convert_tool(t) for t in body["tools"]
            ]

        if body.get("tool_choice"):
            openai_body["tool_choice"] = AnthropicToOpenAIConverter._convert_tool_choice(
                body["tool_choice"]
            )

        if body.get("stream", False):
            openai_body["stream_options"] = {"include_usage": True}

        return openai_body

    @staticmethod
    def _convert_message(msg: dict) -> dict:
        role = msg["role"]
        content = msg.get("content", "")

        if isinstance(content, str):
            return {"role": role, "content": content}

        if isinstance(content, list):
            text_parts = []
            tool_calls = []

            for block in content:
                btype = block.get("type", "")
                if btype == "text":
                    text_parts.append(block["text"])
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    })
                elif btype == "tool_result":
                    tool_result_content = block.get("content", "")
                    if isinstance(tool_result_content, list):
                        text_parts_inner = []
                        for sub in tool_result_content:
                            if sub.get("type") == "text":
                                text_parts_inner.append(sub["text"])
                        tool_result_text = "\n".join(text_parts_inner)
                    else:
                        tool_result_text = str(tool_result_content)
                    return {
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", ""),
                        "content": tool_result_text,
                    }
                elif btype == "thinking":
                    text_parts.append(block.get("thinking", ""))

            if not tool_calls:
                return {"role": role, "content": "\n".join(text_parts) if text_parts else ""}

            result = {"role": "assistant"}
            if text_parts:
                result["content"] = "\n".join(text_parts)
            else:
                result["content"] = None
            if tool_calls:
                result["tool_calls"] = tool_calls
            return result

        return {"role": role, "content": content}

    @staticmethod
    def _convert_tool(tool: dict) -> dict:
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
            },
        }

    @staticmethod
    def _convert_tool_choice(choice: dict):
        ctype = choice.get("type", "auto")
        if ctype == "auto":
            return "auto"
        elif ctype == "any":
            return "required"
        elif ctype == "tool":
            return {
                "type": "function",
                "function": {"name": choice.get("name", "")},
            }
        return "auto"


class StreamResponseConverter:
    def __init__(self):
        self.content_blocks = []
        self.tool_call_args = {}
        self.block_started = {}
        self.model = ""

    def _event(self, event_type: str, data: dict) -> str:
        return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"

    def _message_start(self, model: str) -> str:
        self.model = model
        return self._event("message_start", {
            "type": "message_start",
            "message": {
                "id": f"msg_{int(time.time()*1000)}",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        })

    def _content_block_start(self, index: int, block_type: str, extra: dict = None) -> str:
        self.content_blocks.append({"index": index, "type": block_type})
        self.block_started[index] = True

        content_block = {"type": block_type}
        if block_type == "text":
            content_block["text"] = ""
        elif block_type == "tool_use":
            extra = extra or {}
            content_block["id"] = extra.get("id", "")
            content_block["name"] = extra.get("name", "")
            content_block["input"] = {}

        return self._event("content_block_start", {
            "type": "content_block_start",
            "index": index,
            "content_block": content_block,
        })

    def _content_block_delta(self, index: int, delta_type: str, text: str = "", partial_json: str = "") -> str:
        delta = {"type": delta_type}
        if delta_type == "text_delta":
            delta["text"] = text
        elif delta_type == "input_json_delta":
            delta["partial_json"] = partial_json
        elif delta_type == "thinking_delta":
            delta["thinking"] = text

        return self._event("content_block_delta", {
            "type": "content_block_delta",
            "index": index,
            "delta": delta,
        })

    def _content_block_stop(self, index: int) -> str:
        return self._event("content_block_stop", {
            "type": "content_block_stop",
            "index": index,
        })

    def _message_delta(self, stop_reason: str, output_tokens: int) -> str:
        return self._event("message_delta", {
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": None,
            },
            "usage": {"output_tokens": output_tokens},
        })

    def _message_stop(self) -> str:
        return self._event("message_stop", {
            "type": "message_stop",
        })

    def process_openai_chunk(self, chunk: dict) -> list[str]:
        events = []
        choices = chunk.get("choices", [])
        if not choices:
            return events

        choice = choices[0]
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        if not self.block_started and delta.get("role"):
            events.append(self._message_start(self.model))

        if delta.get("content"):
            text_idx = 0
            if text_idx not in self.block_started:
                events.append(self._content_block_start(text_idx, "text"))

            events.append(self._content_block_delta(
                text_idx, "text_delta", text=delta["content"]
            ))

        if delta.get("reasoning_content"):
            text_idx = 0
            if text_idx not in self.block_started:
                events.append(self._content_block_start(text_idx, "text"))
            events.append(self._content_block_delta(
                text_idx, "thinking_delta", text=delta["reasoning_content"]
            ))

        if delta.get("tool_calls"):
            for tc in delta["tool_calls"]:
                tc_index = tc.get("index", 0)
                block_index = 1 + tc_index

                if block_index not in self.block_started:
                    tc_info = {
                        "id": tc.get("id", ""),
                        "name": tc.get("function", {}).get("name", ""),
                    }
                    events.append(self._content_block_start(block_index, "tool_use", extra=tc_info))
                    self.tool_call_args[tc_index] = ""

                func_args = tc.get("function", {}).get("arguments", "")
                if func_args:
                    self.tool_call_args[tc_index] = self.tool_call_args.get(tc_index, "") + func_args
                    events.append(self._content_block_delta(
                        block_index, "input_json_delta", partial_json=func_args
                    ))

        if finish_reason:
            for i in range(len(self.content_blocks) - 1, -1, -1):
                events.append(self._content_block_stop(self.content_blocks[i]["index"]))

            stop_reason_map = {
                "stop": "end_turn",
                "tool_calls": "tool_use",
                "length": "max_tokens",
                "content_filter": "stop_sequence",
            }
            stop_reason = stop_reason_map.get(finish_reason, "end_turn")

            usage = chunk.get("usage", {}) or {}
            output_tokens = usage.get("completion_tokens", 0)

            events.append(self._message_delta(stop_reason, output_tokens))
            events.append(self._message_stop())

        return events


class NonStreamResponseConverter:
    @staticmethod
    def convert(openai_response: dict) -> dict:
        choice = openai_response.get("choices", [{}])[0]
        message = choice.get("message", {})
        finish_reason = choice.get("finish_reason", "stop")

        content_blocks = []

        if message.get("content"):
            content_blocks.append({
                "type": "text",
                "text": message["content"],
            })

        if message.get("tool_calls"):
            for tc in message["tool_calls"]:
                func = tc.get("function", {})
                try:
                    input_obj = json.loads(func.get("arguments", "{}"))
                except json.JSONDecodeError:
                    input_obj = {}
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": func.get("name", ""),
                    "input": input_obj,
                })

        if not content_blocks:
            content_blocks.append({"type": "text", "text": ""})

        stop_reason_map = {
            "stop": "end_turn",
            "tool_calls": "tool_use",
            "length": "max_tokens",
        }
        stop_reason = stop_reason_map.get(finish_reason, "end_turn")

        usage = openai_response.get("usage", {}) or {}

        return {
            "id": f"msg_{openai_response.get('id', 'unknown')}",
            "type": "message",
            "role": "assistant",
            "content": content_blocks,
            "model": openai_response.get("model", ""),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
        }


class GatewayApp:
    def __init__(self, port: int = 8082, log_path: Path = None):
        self.port = port
        self.log_path = log_path or Path("gateway_org_log.jsonl")
        self.logger = RequestLogger(self.log_path)
        self.upstream_base_url = ""
        self.upstream_api_key = ""
        self.model_name = "qwen3.6-plus"
        self.session = None

    async def initialize(self):
        settings_path = Path(".claude/settings.local.json")
        if settings_path.exists():
            with open(settings_path) as f:
                settings = json.load(f)
            env = settings.get("env", {})
            self.upstream_base_url = env.get(
                "ANTHROPIC_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode"
            )
            self.upstream_api_key = env.get("ANTHROPIC_AUTH_TOKEN", "")
            self.model_name = settings.get("model", "qwen3.6-plus")
        else:
            raise RuntimeError("Cannot find .claude/settings.local.json")

        self.session = ClientSession(timeout=ClientTimeout(total=600))

    async def handle_health(self, request):
        return web.json_response({
            "status": "ok",
            "upstream": self.upstream_base_url,
            "model": self.model_name,
        })

    async def handle_messages(self, request):
        body = await request.json()
        is_streaming = body.get("stream", False)

        self.logger.log("request", {
            "endpoint": str(request.url),
            "body": body,
        })

        converter = AnthropicToOpenAIConverter()
        openai_body = converter.convert_request(body, self.model_name)

        # Build upstream URL for OpenAI chat completions
        base = self.upstream_base_url.rstrip("/")
        from urllib.parse import urlparse
        parsed = urlparse(base)
        origin = f"{parsed.scheme}://{parsed.netloc}"

        if "/apps/anthropic" in base or base.endswith("/anthropic"):
            # Dashscope Anthropic-compatible proxy -> OpenAI endpoint
            upstream_url = f"{origin}/compatible-mode/v1/chat/completions"
        elif "compatible-mode" in base:
            upstream_url = f"{base}/chat/completions"
        else:
            upstream_url = f"{base}/v1/chat/completions"

        upstream_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.upstream_api_key}",
        }

        try:
            async with self.session.post(
                upstream_url,
                headers=upstream_headers,
                json=openai_body,
            ) as upstream_resp:
                if upstream_resp.status != 200:
                    error_body = await upstream_resp.text()
                    self.logger.log("response", {
                        "status": upstream_resp.status,
                        "error": error_body,
                    })
                    return web.json_response({
                        "error": {
                            "type": "upstream_error",
                            "message": error_body,
                            "status_code": upstream_resp.status,
                        }
                    }, status=upstream_resp.status)

                if is_streaming:
                    return await self._handle_streaming_response(upstream_resp, request)
                else:
                    return await self._handle_non_streaming_response(upstream_resp)
        except Exception as e:
            error_msg = str(e)
            if "Cannot write to closing transport" in error_msg or "Cannot write to closed transport" in error_msg:
                raise
            self.logger.log("error", {"error": error_msg})
            try:
                return web.json_response({
                    "error": {"type": "upstream_error", "message": error_msg},
                }, status=502)
            except Exception:
                raise

    async def _handle_streaming_response(self, upstream_resp, request):
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await response.prepare(request)

        stream_converter = StreamResponseConverter()
        stream_converter.model = self.model_name

        response_chunks = []
        client_disconnected = False
        async for line_bytes in upstream_resp.content:
            line = line_bytes.decode("utf-8", errors="replace")
            stripped = line.strip()

            if stripped.startswith("data: "):
                data_str = stripped[6:]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    response_chunks.append(chunk)
                    events = stream_converter.process_openai_chunk(chunk)
                    try:
                        for event in events:
                            await response.write(event.encode("utf-8"))
                    except (ConnectionResetError, OSError):
                        client_disconnected = True
                        break
                except json.JSONDecodeError:
                    continue

        if not client_disconnected:
            try:
                await response.write_eof()
            except (ConnectionResetError, OSError):
                client_disconnected = True

        if client_disconnected:
            return response

        self.logger.log("response", {
            "type": "streaming",
            "chunks": len(response_chunks),
            "content_blocks": stream_converter.content_blocks,
        })
        return response

    async def _handle_non_streaming_response(self, upstream_resp):
        try:
            openai_response = await upstream_resp.json()
            self.logger.log("response", {"body": openai_response})
            converted = NonStreamResponseConverter().convert(openai_response)
            return web.json_response(converted)
        except (ConnectionResetError, OSError):
            # Client disconnected before response was ready - expected when
            # Claude Code cancels a request after receiving a paired response.
            return None

    def build_app(self):
        app = web.Application()
        app.router.add_get("/health", self.handle_health)
        app.router.add_post("/v1/messages", self.handle_messages)
        return app

    async def run(self):
        await self.initialize()
        app = self.build_app()
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.port)
        await site.start()
        print(f"Gateway running on http://0.0.0.0:{self.port}")
        print(f"Upstream: {self.upstream_base_url}")
        print(f"Model: {self.model_name}")

        try:
            while True:
                await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await runner.cleanup()
            if self.session:
                await self.session.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Anthropic-to-OpenAI proxy gateway")
    parser.add_argument("--port", type=int, default=8082, help="Port to listen on")
    parser.add_argument("--log-dir", type=str, default=None, help="Directory for log files")
    args = parser.parse_args()

    log_path = None
    if args.log_dir:
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)
        log_path = Path(args.log_dir) / "gateway_org_log.jsonl"

    gateway = GatewayApp(port=args.port, log_path=log_path)
    asyncio.run(gateway.run())


if __name__ == "__main__":
    main()

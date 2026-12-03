import json
import os
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

from anthropic import Anthropic
from openai import APIError, OpenAI

from . import agent


def parse_arguments(raw: str) -> agent.Arguments:
    value = json.loads(raw) if raw else {}
    if not isinstance(value, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return value


def anthropic_messages(messages: Sequence[agent.Message]) -> list[dict]:
    converted = []
    for message in messages:
        if message["role"] == "user":
            converted.append({"role": "user", "content": message["content"]})
        elif message["role"] == "assistant":
            content = [
                block if block["type"] == "text" else {
                    "type": "tool_use",
                    "id": block["id"],
                    "name": block["name"],
                    "input": block["arguments"],
                }
                for block in message["content"]
            ]
            converted.append({"role": "assistant", "content": content})
        else:
            result = {
                "type": "tool_result",
                "tool_use_id": message["toolCallId"],
                "content": message["content"],
                "is_error": message["isError"],
            }
            if converted and converted[-1]["role"] == "user" and isinstance(
                converted[-1]["content"], list
            ):
                converted[-1]["content"].append(result)
            else:
                converted.append({"role": "user", "content": [result]})
    return converted


@dataclass
class AnthropicProvider:
    client: Anthropic
    name: str = "anthropic"
    default_model: str = "claude-sonnet-5"

    def stream(
        self, messages: Sequence[agent.Message], model: str, system: str | None,
        tools: Sequence[agent.Tool],
    ) -> Iterator[agent.TextDelta | agent.StreamDone]:
        options = {"system": system} if system is not None else {}
        with self.client.messages.stream(
            model=model,
            max_tokens=4096,
            messages=anthropic_messages(messages),
            tools=[
                {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
                for tool in tools
            ],
            **options,
        ) as stream:
            for event in stream:
                if event.type == "content_block_delta" and event.delta.type == "text_delta":
                    yield {"type": "text_delta", "delta": event.delta.text}
            final = stream.get_final_message()

        content: list[agent.TextBlock | agent.ToolCall] = []
        for block in final.content:
            if block.type == "text":
                content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                if not isinstance(block.input, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                content.append({
                    "type": "toolCall", "id": block.id, "name": block.name, "arguments": block.input,
                })
        stop_reason: agent.StopReason = "stop"
        if final.stop_reason == "tool_use":
            stop_reason = "toolUse"
        elif final.stop_reason == "max_tokens":
            stop_reason = "length"
        yield {
            "type": "done",
            "message": {
                "role": "assistant",
                "content": content,
                "usage": {"input": final.usage.input_tokens, "output": final.usage.output_tokens},
                "stopReason": stop_reason,
            },
        }


def openai_messages(messages: Sequence[agent.Message], system: str | None) -> list[dict]:
    converted = [{"role": "system", "content": system}] if system else []
    for message in messages:
        if message["role"] == "user":
            converted.append({"role": "user", "content": message["content"]})
        elif message["role"] == "assistant":
            text = "".join(block["text"] for block in message["content"] if block["type"] == "text")
            reply = {"role": "assistant", "content": text or None}
            calls = [
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {"name": block["name"], "arguments": json.dumps(block["arguments"])},
                }
                for block in message["content"]
                if block["type"] == "toolCall"
            ]
            if calls:
                reply["tool_calls"] = calls
            converted.append(reply)
        else:
            converted.append({
                "role": "tool", "tool_call_id": message["toolCallId"], "content": message["content"],
            })
    return converted


@dataclass
class PendingCall:
    id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass
class OpenAICompatibleProvider:
    client: OpenAI
    name: str
    default_model: str

    def stream(
        self, messages: Sequence[agent.Message], model: str, system: str | None,
        tools: Sequence[agent.Tool],
    ) -> Iterator[agent.TextDelta | agent.StreamDone]:
        try:
            yield from self._stream(messages, model, system, tools)
        except APIError as error:
            invalid_call = (
                error.code == "tool_use_failed"
                or "tool call validation failed" in error.message.lower()
            )
            if self.name != "groq" or not tools or not invalid_call:
                raise

            required = [
                f"{tool.name}: {', '.join(tool.parameters['required'])}"
                for tool in tools
                if tool.parameters.get("required")
            ]
            correction = (
                "The previous response contained an invalid tool call and was discarded. "
                "Continue the user's request from the messages below. "
                "Send a valid JSON object with every required argument for any tool you call."
            )
            if required:
                correction += " Required arguments: " + "; ".join(required) + "."
            retry_system = f"{system}\n\n{correction}" if system else correction
            yield from self._stream(messages, model, retry_system, tools)

    def _stream(
        self, messages: Sequence[agent.Message], model: str, system: str | None,
        tools: Sequence[agent.Tool],
    ) -> Iterator[agent.TextDelta | agent.StreamDone]:
        options = {}
        if tools:
            options["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ]

        text: list[str] = []
        calls: dict[int, PendingCall] = {}
        input_tokens = output_tokens = 0
        stop_reason: agent.StopReason = "stop"
        with self.client.chat.completions.create(
            model=model,
            messages=openai_messages(messages, system),
            stream=True,
            stream_options={"include_usage": True},
            **options,
        ) as stream:
            for chunk in stream:
                if chunk.usage:
                    input_tokens = chunk.usage.prompt_tokens
                    output_tokens = chunk.usage.completion_tokens
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.content:
                    text.append(choice.delta.content)
                    yield {"type": "text_delta", "delta": choice.delta.content}
                for delta in choice.delta.tool_calls or ():
                    call = calls.setdefault(delta.index, PendingCall())
                    if delta.id:
                        call.id = delta.id
                    if delta.function:
                        call.name += delta.function.name or ""
                        call.arguments += delta.function.arguments or ""
                if choice.finish_reason == "tool_calls":
                    stop_reason = "toolUse"
                elif choice.finish_reason == "length":
                    stop_reason = "length"

        content: list[agent.TextBlock | agent.ToolCall] = (
            [{"type": "text", "text": "".join(text)}] if text else []
        )
        for index, call in sorted(calls.items()):
            content.append({
                "type": "toolCall",
                "id": call.id or f"call_{index}",
                "name": call.name,
                "arguments": parse_arguments(call.arguments),
            })
        yield {
            "type": "done",
            "message": {
                "role": "assistant",
                "content": content,
                "usage": {"input": input_tokens, "output": output_tokens},
                "stopReason": "toolUse" if calls else stop_reason,
            },
        }


OPENAI_COMPATIBLE = {
    "anthropic-openai": ("https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY", "claude-sonnet-5"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "qwen/qwen3.8-27b"),
}
PROVIDER_MODELS = {
    "fake": "fake-scripted",
    "anthropic": "claude-sonnet-5",
    **{name: options[2] for name, options in OPENAI_COMPATIBLE.items()},
}
PROVIDER_NAMES = tuple(PROVIDER_MODELS)


def get_provider(name: str) -> agent.Provider:
    if name == "fake":
        return FakeProvider([
            {
                "role": "assistant", "usage": {"input": 0, "output": 0}, "stopReason": "toolUse",
                "content": [{
                    "type": "toolCall", "id": "demo-list", "name": "ls", "arguments": {"maxDepth": 1},
                }],
            },
            {
                "role": "assistant", "usage": {"input": 0, "output": 0}, "stopReason": "stop",
                "content": [{"type": "text", "text": "I ran the directory listing using the scripted provider."}],
            },
        ])
    if name == "anthropic":
        return AnthropicProvider(Anthropic())
    if name in OPENAI_COMPATIBLE:
        url, key_name, model = OPENAI_COMPATIBLE[name]
        key = os.environ.get(key_name)
        if not key:
            raise ValueError(f"{key_name} is required for {name}")
        return OpenAICompatibleProvider(OpenAI(base_url=url, api_key=key), name, model)
    raise ValueError(f"Unknown provider: {name}")


class FakeProvider:
    """Replay one scripted assistant message per turn. Use a fresh instance per run."""

    name = "fake"
    default_model = PROVIDER_MODELS["fake"]

    def __init__(self, replies: Iterable[agent.AssistantMessage]) -> None:
        self.replies = iter(replies)

    def stream(
        self, messages: Sequence[agent.Message], model: str, system: str | None,
        tools: Sequence[agent.Tool],
    ) -> Iterator[agent.TextDelta | agent.StreamDone]:
        reply = next(self.replies, None)
        if reply is None:
            raise RuntimeError("Fake provider ran out of scripted replies")
        for block in reply["content"]:
            if block["type"] == "text":
                yield {"type": "text_delta", "delta": block["text"]}
        yield {"type": "done", "message": reply}

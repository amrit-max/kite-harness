from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import re
from typing import Callable, Literal, Protocol, TypedDict

from .credentials import Redactor


Arguments = dict[str, object]
StopReason = Literal["stop", "length", "toolUse"]


class Usage(TypedDict):
    input: int
    output: int


class TextBlock(TypedDict):
    type: Literal["text"]
    text: str


class ToolCall(TypedDict):
    type: Literal["toolCall"]
    id: str
    name: str
    arguments: Arguments


class UserMessage(TypedDict):
    role: Literal["user"]
    content: str


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: list[TextBlock | ToolCall]
    usage: Usage
    stopReason: StopReason


class ToolMessage(TypedDict):
    role: Literal["toolResult"]
    toolCallId: str
    toolName: str
    content: str
    isError: bool


Message = UserMessage | AssistantMessage | ToolMessage


class TextDelta(TypedDict):
    type: Literal["text_delta"]
    delta: str


class StreamDone(TypedDict):
    type: Literal["done"]
    message: AssistantMessage


class TextEvent(TypedDict):
    type: Literal["text"]
    delta: str


class ToolStart(TypedDict):
    type: Literal["tool_start"]
    call: ToolCall


class ToolEnd(TypedDict):
    type: Literal["tool_end"]
    call: ToolCall
    result: str
    isError: bool


class TurnEnd(TypedDict):
    type: Literal["turn_end"]
    message: AssistantMessage


class MessageEvent(TypedDict):
    type: Literal["message"]
    message: Message


AgentEvent = TextEvent | ToolStart | ToolEnd | TurnEnd | MessageEvent


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, object]
    execute: Callable[[Arguments], str | ToolResult]


class Provider(Protocol):
    name: str
    default_model: str

    def stream(
        self,
        messages: Sequence[Message],
        model: str,
        system: str | None,
        tools: Sequence[Tool],
    ) -> Iterator[TextDelta | StreamDone]: ...


def run_agent(
    provider: Provider,
    messages: list[Message],
    tools: Sequence[Tool],
    *,
    model: str | None = None,
    system: str | None = None,
    max_turns: int = 20,
) -> Iterator[AgentEvent]:
    """Run one request, appending generated messages and yielding CLI/UI events."""
    redactor = Redactor()
    messages[:] = redactor.data(messages)
    active_model = provider.default_model if model is None else model
    tool_by_name = {tool.name: tool for tool in tools}
    for _ in range(max_turns):
        assistant = None
        pending = ""
        for event in provider.stream(messages, active_model, system, tools):
            if event["type"] == "text_delta":
                pending += event["delta"]
                # Keep an unfinished word together so split credential tokens can be redacted.
                suffix = re.search(r"\S+\Z", pending)
                end = suffix.start() if suffix else len(pending)
                if end:
                    yield {"type": "text", "delta": redactor.text(pending[:end])}
                    pending = pending[end:]
            else:
                assistant = redactor.data(event["message"])
        if pending:
            yield {"type": "text", "delta": redactor.text(pending)}

        if assistant is None:
            raise RuntimeError("Provider stream ended without an assistant message")
        messages.append(assistant)
        yield {"type": "message", "message": assistant}
        yield {"type": "turn_end", "message": assistant}
        if assistant["stopReason"] != "toolUse":
            return

        for call in assistant["content"]:
            if call["type"] != "toolCall":
                continue
            yield {"type": "tool_start", "call": call}
            try:
                tool = tool_by_name.get(call["name"])
                if tool is None:
                    raise ValueError(f"Unknown tool: {call['name']}")
                output = tool.execute(call["arguments"])
                result = ToolResult(output) if isinstance(output, str) else output
            except Exception as error:
                result = ToolResult(f"Error {error}", is_error=True)
            content = redactor.text(result.content)
            yield {
                "type": "tool_end",
                "call": call,
                "result": content,
                "isError": result.is_error,
            }
            message: ToolMessage = {
                "role": "toolResult",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "content": content,
                "isError": result.is_error,
            }
            messages.append(message)
            yield {"type": "message", "message": message}

    raise RuntimeError(f"Stopped after {max_turns} turns")

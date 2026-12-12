"""OpenAI Responses and legacy Chat Completions clients for research workers.

The SDK reads OPENAI_API_KEY from the environment (never from files or
arguments). Every call returns token usage so the campaign can charge it to
the inference ledger. ScriptedLLM replays canned responses for offline tests.
"""

import json
import time
from dataclasses import dataclass, field

from .protocol import (
    TERRA_COMPACT_AT,
    TERRA_CONTEXT,
    TERRA_MAX_OUTPUT,
    TERRA_STANDARD_INPUT,
    model_effort,
)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text from the model


@dataclass
class Reply:
    content: str | None
    tool_calls: list
    usage: dict = field(default_factory=dict)
    raw_message: dict = field(default_factory=dict)  # assistant message to append to history


class LLMError(RuntimeError):
    def __init__(self, message, *, compaction=None):
        super().__init__(message)
        self.compaction = compaction


class _OpenAIClient:
    def __init__(
        self,
        model: str,
        reasoning_effort: str | None = None,
        max_completion_tokens: int = 32000,
        max_retries: int = 4,
        timeout_s: float = 600.0,
    ):
        from openai import OpenAI

        self.client = OpenAI(max_retries=max_retries, timeout=timeout_s)  # key from OPENAI_API_KEY
        self.model = model
        self.reasoning_effort = model_effort(model, reasoning_effort)
        self.max_completion_tokens = max_completion_tokens


class _ResponseMessage(dict):
    """Keep native output on this turn for replay. Only the public dict goes to the JSON transcript."""

    def __init__(self, response, calls, compacted_input=None):
        super().__init__(role="assistant", content=response.output_text or None)
        self.compacted_input = compacted_input
        self.output_items = response.output
        if calls:
            self["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in calls
            ]


def _usage(model, u, start, status):
    return {
        "model": model,
        "prompt_tokens": u.input_tokens,
        "completion_tokens": u.output_tokens,
        "cached_tokens": getattr(u.input_tokens_details, "cached_tokens", 0) or 0,
        "reasoning_tokens": getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0,
        "seconds": time.time() - start,
        "finish_reason": status,
    }


class OpenAIResponses(_OpenAIClient):
    def __init__(
        self,
        model,
        reasoning_effort=None,
        max_completion_tokens=TERRA_MAX_OUTPUT,
        max_retries=4,
        timeout_s=600.0,
        *,
        reasoning_context=TERRA_CONTEXT,
        compact_threshold=TERRA_COMPACT_AT,
    ):
        super().__init__(model, reasoning_effort, max_completion_tokens, max_retries, timeout_s)
        self.reasoning_context = reasoning_context
        self.compact_threshold = compact_threshold

    def _prepare(self, messages, tools, tool_choice):
        # A client can be shared by concurrent jobs. All replay state belongs
        # to the messages in this one job, never to the client.
        inputs = []
        last_turn = 0
        for message in messages:
            if isinstance(message, _ResponseMessage):
                if message.compacted_input is not None:
                    inputs = list(message.compacted_input)
                last_turn = len(inputs)
                inputs.extend(message.output_items)
            elif message["role"] == "tool":
                inputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": message["tool_call_id"],
                        "output": message["content"],
                    }
                )
            else:
                inputs.append(message)
        kwargs = {"model": self.model, "input": inputs}
        if tools:
            # Optional fields such as ablations must stay optional. Worker validates the schema.
            kwargs.update(
                tools=[dict(type="function", strict=False, **t["function"]) for t in tools],
                tool_choice=tool_choice,
                parallel_tool_calls=False,
            )
        reasoning = {
            k: v for k, v in (("effort", self.reasoning_effort), ("context", self.reasoning_context)) if v
        }
        if reasoning:
            kwargs["reasoning"] = reasoning
        return kwargs, last_turn

    def _compact(self, request, last_turn):
        if self.compact_threshold is None:
            return None
        count = self.client.responses.input_tokens.count
        before = count(**request).input_tokens
        if before < self.compact_threshold:
            return None
        # A long completion can jump across the price boundary in one step.
        # Compact the previously counted window in that case, keeping the
        # latest model output and its tool results together as a fresh suffix.
        items = request["input"]
        split = len(items) if before <= TERRA_STANDARD_INPUT else last_turn
        if not split:
            raise LLMError("Initial input exceeds 272,000 tokens with no prior conversation to compact")
        params = {k: request[k] for k in ("model", "tools", "reasoning") if k in request}
        start = time.time()
        result = self.client.responses.compact(input=items[:split], **params)
        if not result.usage:
            raise LLMError("Compaction returned no usage")
        usage = _usage(self.model, result.usage, start, "compaction")
        usage["before_tokens"] = before
        try:
            # Keep the entire returned window, including retained messages.
            # The SDK may type retained user input as assistant output.
            window = result.model_dump(mode="json", exclude_unset=True, warnings=False)["output"]
            if not any(item.get("type") == "compaction" and item.get("encrypted_content") for item in window):
                raise ValueError("no encrypted compaction item")
            request["input"] = window + items[split:]
            usage["after_tokens"] = count(**request).input_tokens
            if usage["after_tokens"] > TERRA_STANDARD_INPUT:
                raise ValueError("compacted input still exceeds 272,000 tokens")
        except Exception as e:
            raise LLMError(f"Compaction failed: {e}", compaction=usage) from e
        return usage

    def chat(self, messages, tools=None, tool_choice="required") -> Reply:
        kwargs, last_turn = self._prepare(messages, tools, tool_choice)
        compact = None
        try:
            compact = self._compact(kwargs, last_turn)
            t0 = time.time()
            resp = self.client.responses.create(
                **kwargs,
                max_output_tokens=self.max_completion_tokens,
                store=False,
                include=["reasoning.encrypted_content"],
            )
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(f"{type(e).__name__}: {e}", compaction=compact) from e
        if resp.error or resp.usage is None:
            raise LLMError(f"Responses API returned {resp.error or 'no usage'}", compaction=compact)
        calls = [
            ToolCall(item.call_id, item.name, item.arguments)
            for item in resp.output
            if item.type == "function_call" and getattr(item, "status", None) in (None, "completed")
        ]
        usage = _usage(resp.model, resp.usage, t0, resp.status)
        usage["reasoning_context"] = getattr(resp.reasoning, "context", None)
        if resp.status == "incomplete":
            usage["incomplete_reason"] = getattr(resp.incomplete_details, "reason", None)
        if compact:
            usage["compaction"] = compact
        raw = _ResponseMessage(resp, calls, kwargs["input"] if compact else None)
        return Reply(resp.output_text or None, calls, usage, raw)


class OpenAIChat(_OpenAIClient):
    def chat(self, messages, tools=None, tool_choice="required") -> Reply:
        kwargs = {"model": self.model, "messages": messages, "max_completion_tokens": self.max_completion_tokens}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
            kwargs["parallel_tool_calls"] = False
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        t0 = time.time()
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as e:  # surface API failures as a single type
            raise LLMError(f"{type(e).__name__}: {e}") from e
        msg = resp.choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments or "{}") for tc in (msg.tool_calls or [])]
        u = resp.usage
        details = getattr(u, "prompt_tokens_details", None)
        cdetails = getattr(u, "completion_tokens_details", None)
        usage = {
            "model": resp.model,
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "cached_tokens": getattr(details, "cached_tokens", 0) or 0,
            "reasoning_tokens": getattr(cdetails, "reasoning_tokens", 0) or 0,
            "seconds": time.time() - t0,
            "finish_reason": resp.choices[0].finish_reason,
        }
        raw = {"role": "assistant", "content": msg.content}
        if calls:
            raw["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in calls
            ]
        return Reply(msg.content, calls, usage, raw)


class ScriptedLLM:
    """Offline stand-in. `script` is a callable (messages, tools) -> (tool_name, args_dict)
    or a list of (tool_name, args_dict) consumed in order."""

    def __init__(self, script, model="scripted"):
        self.script = script
        self.model = model
        self.calls = 0

    def chat(self, messages, tools=None, tool_choice="required") -> Reply:
        if callable(self.script):
            name, args = self.script(messages, tools)
        else:
            name, args = self.script[self.calls]
        self.calls += 1
        call = ToolCall(f"call_{self.calls}", name, json.dumps(args))
        raw = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": call.id, "type": "function", "function": {"name": name, "arguments": call.arguments}}
            ],
        }
        usage = {
            "model": self.model,
            "prompt_tokens": sum(len(str(m.get("content") or "")) for m in messages) // 4,
            "completion_tokens": len(call.arguments) // 4,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "seconds": 0.0,
            "finish_reason": "tool_calls",
        }
        return Reply(None, [call], usage, raw)

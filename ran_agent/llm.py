"""Minimal OpenAI-compatible transport; no provider SDK required."""
from dataclasses import dataclass, field
from typing import Protocol
import json
import os
import re
import requests

DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"


@dataclass
class AssistantMessage:
    content: str = ""
    tool_calls: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    reasoning: str = ""


class ChatModel(Protocol):
    def chat(self, messages, tools) -> AssistantMessage: ...


def parse_message(message, usage=None):
    content = message.get("content") or ""
    thoughts = re.findall(r"<think>(.*?)</think>", content, flags=re.S)
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    calls = message.get("tool_calls") or []
    if not calls:
        for index, raw in enumerate(re.findall(r"<tool_call>(.*?)</tool_call>", content, flags=re.S)):
            try:
                data = json.loads(raw)
                function = data.get("function", data)
                calls.append({"id": f"text_{index}", "type": "function", "function": function})
            except (ValueError, AttributeError):
                pass
        if calls:
            content = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.S).strip()
    normalized = []
    for i, call in enumerate(calls):
        function = dict(call["function"])
        if not isinstance(function.get("arguments", {}), str):
            function["arguments"] = json.dumps(function.get("arguments", {}))
        normalized.append({"id": call.get("id", f"call_{i}"), "type": "function", "function": function})
    return AssistantMessage(content, normalized, usage or {}, "\n".join(thoughts + [message.get("reasoning_content") or ""]).strip())


class OpenAICompatibleModel:
    def __init__(self, base_url=None, api_key=None, model=DEFAULT_MODEL, timeout=120):
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://router.huggingface.co/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN")
        self.model, self.timeout = model, timeout

    def chat(self, messages, tools):
        payload = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = requests.post(self.base_url+"/chat/completions", json=payload, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        return parse_message(data["choices"][0]["message"], data.get("usage", {}))


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def chat(self, messages, tools):
        response = next(self.responses)
        return response if isinstance(response, AssistantMessage) else parse_message(response)

"""OpenAI-compatible chat transport."""

from dataclasses import dataclass
import json
import time
from urllib.parse import urlsplit

from .http import JSONClient


class InputTooLarge(ValueError):
    pass


@dataclass
class Reply:
    text: str
    model: str
    usage: dict
    elapsed_s: float
    native_reasoning_chars: int = 0
    finish_reason: str | None = None
    reasoning_format: str = "none"


def visible_content(message, enable_thinking):
    """Separate native reasoning from visible output, including <think> prefill framing.

    Some servers include the assistant's opening <think> in the template rather
    than the returned content, and return a reasoning prefix ending in </think>.
    Explicit provider reasoning fields take precedence and preserve the visible
    response when it contains reasoning tags.
    """
    reasoning_chars = sum(len(message[k]) for k in ("reasoning_content", "reasoning")
                          if isinstance(message.get(k), str))
    framing = "native_field" if reasoning_chars else "none"
    text = message.get("content")
    if enable_thinking is not False and not reasoning_chars and isinstance(text, str):
        stripped = text.lstrip()
        if "</think>" in text and not stripped.startswith(("{", "[", "<answer>")):
            native, text = text.split("</think>", 1)
            reasoning_chars = len(native.removeprefix("<think>"))
            framing = "content_think_prefix"
            text = text.lstrip()
            # A few compatible decoders emit duplicate closing prefill markers.
            while text.startswith("</think>"):
                text = text[len("</think>"):].lstrip()
    return text, reasoning_chars, framing


class ChatModel:
    def __init__(self, settings):
        self.settings = settings
        headers = {"Authorization":"Bearer " + settings.api_key} if settings.api_key else None
        self.http = JSONClient(settings.base_url, timeout=settings.timeout, headers=headers)

    def close(self):
        self.http.close()

    def complete(self, stage, system, payload):
        content = json.dumps(payload,ensure_ascii=False,allow_nan=False)
        if len(system)+len(content) > self.settings.max_input_chars:
            raise InputTooLarge("Model input exceeds POI_MAX_INPUT_CHARS; no evidence was silently truncated")
        body = {"model":self.settings.model_for_stage(stage),"temperature":self.settings.temperature,
                "max_tokens":self.settings.max_tokens_for_stage(stage),"stream":False,
                "messages":[{"role":"system","content":system},{"role":"user","content":content}]}
        if self.settings.enable_thinking is not None:
            if urlsplit(self.settings.base_url).hostname == "api.deepseek.com":
                # Use the provider-specific thinking parameter when targeting DeepSeek's API.
                body["thinking"] = {"type":"enabled" if self.settings.enable_thinking else "disabled"}
            else:
                body["chat_template_kwargs"] = {"enable_thinking":self.settings.enable_thinking}
        started = time.monotonic()
        response = self.http.request("POST","chat/completions",body=body)
        choices = response.get("choices") or []
        if not choices:
            raise ValueError("Chat service returned no choices")
        choice = choices[0]
        message = choice.get("message", {})
        text, reasoning_chars, framing = visible_content(message, self.settings.enable_thinking)
        if choice.get("finish_reason") == "length":
            raise ValueError(f"{stage} output reached its max_tokens={body['max_tokens']} "
                             f"(native_reasoning_chars={reasoning_chars}); increase POI_{stage.upper()}_MAX_TOKENS")
        if not isinstance(text,str) or not text.strip():
            raise ValueError(f"{stage} returned empty visible content")
        return Reply(text.strip(), response.get("model",body["model"]), response.get("usage",{}),
                     round(time.monotonic()-started,3), reasoning_chars, choice.get("finish_reason"), framing)

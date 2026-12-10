"""Credential-holding Gemini HTTP transports (OpenRouter and Google) without prompt logic."""
from __future__ import annotations

import json
import os
import stat
import urllib.request

from . import request as gemini_request

OPENROUTER_MODEL = "google/gemini-4-neon"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
GOOGLE_MODEL = "gemini-4-neon"
GOOGLE_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
# Legacy alias retained for concise imports targeting the default OpenRouter transport.
MODEL = OPENROUTER_MODEL


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def load_key(path=None):
    """Read an operator-selected private key file, or the supervisor environment.

    Never discover credentials in agent bundles or persist them in trial state.
    """
    if path is None:
        return os.environ.get("OPENROUTER_API_KEY") or None
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("OpenRouter key file must be a private, owner-readable regular file")
        key = stream.read(16385).strip()
    if not key or len(key) > 16384 or any(c.isspace() for c in key):
        raise ValueError("Invalid OpenRouter key file")
    return key


class _HttpGeminiRouter:
    model: str = ""
    endpoint: str = ""
    provider_label: str = "Provider"

    def __init__(self, key: str, *, send=None):
        if not key:
            raise ValueError("OPENROUTER_API_KEY is required")
        self._key = key
        self._send = send or self._http

    def _http(self, payload):
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=60) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError(f"{self.provider_label} response exceeds 2 MiB")
        return json.loads(raw)

    def _parse_response(self, response, reservation):
        if response.get("model") != self.model:
            raise ValueError(f"{self.provider_label} returned an unexpected model")
        usage = response.get("usage", {})
        tokens = usage.get("total_tokens")
        if type(tokens) is not int or not 0 <= tokens <= reservation:
            raise ValueError(f"Missing or excessive {self.provider_label} usage; reservation retained")
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError(f"Invalid {self.provider_label} choices")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ValueError(f"Invalid {self.provider_label} message")
        return message, choices[0].get("finish_reason"), usage, tokens


class GeminiRouter(_HttpGeminiRouter):
    """OpenRouter Gemini transport with provider-enforced max_price and billed USD reporting."""

    model = OPENROUTER_MODEL
    endpoint = OPENROUTER_ENDPOINT
    provider_label = "Provider"

    def prepare(self, arguments):
        return gemini_request.prepare(arguments, model=self.model)

    def execute(self, payload, reservation):
        message, finish_reason, usage, tokens = self._parse_response(self._send(payload), reservation)
        # The response is data for the controller, never host code or actions.
        return {
            "model": self.model,
            "message": message,
            "finish_reason": finish_reason,
            "usage": usage,
            "cost_usd": usage.get("cost"),
        }, tokens


class GoogleGeminiRouter(_HttpGeminiRouter):
    """Google Gemini OpenAI-compatible transport.

    Google does not return billed USD here. The harness retains its full cost reservation;
    that reservation is an accounting estimate, not a provider-enforced price ceiling.
    """

    model = GOOGLE_MODEL
    endpoint = GOOGLE_ENDPOINT
    provider_label = "Google"

    def prepare(self, arguments):
        if "reasoning" in arguments:
            raise ValueError("Google transport does not accept OpenRouter reasoning fields")
        payload, reservation = gemini_request.prepare(arguments, model=self.model)
        payload.pop("provider", None)
        return payload, reservation

    def execute(self, payload, reservation):
        message, finish_reason, usage, tokens = self._parse_response(self._send(payload), reservation)
        return {
            "model": self.model,
            "provider": "google",
            "message": message,
            "finish_reason": finish_reason,
            "usage": usage,
            "cost_usd": None,
            "cost_note": "Google billed USD unavailable; full reservation retained",
        }, tokens


def make_router(provider: str, key: str, *, send=None) -> _HttpGeminiRouter:
    if provider == "google":
        return GoogleGeminiRouter(key, send=send)
    if provider == "openrouter":
        return GeminiRouter(key, send=send)
    raise ValueError(f"Unsupported Gemini provider: {provider!r}")

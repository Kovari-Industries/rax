"""Credential-holding OpenRouter router, with no task/perception prompt logic."""
from __future__ import annotations

import json
import os
import stat
import urllib.request

from . import request

MODEL = "google/gemini-4-neon"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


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


class GeminiRouter:
    def __init__(self, key: str, *, send=None):
        if not key:
            raise ValueError("OPENROUTER_API_KEY is required")
        self._key = key
        self._send = send or self._http

    def _http(self, payload):
        request = urllib.request.Request(ENDPOINT, data=json.dumps(payload).encode(), headers={
            "Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
        })
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        with urllib.request.build_opener(NoRedirect).open(request, timeout=60) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("Provider response too large")
        return json.loads(raw)


    def prepare(self, arguments):
        return request.prepare(arguments, model=MODEL)

    def execute(self, payload, reservation):
        response = self._send(payload)
        if response.get("model") != MODEL:
            raise ValueError("Provider returned an unexpected model")
        usage = response.get("usage", {})
        tokens = usage.get("total_tokens")
        if type(tokens) is not int or not 0 <= tokens <= reservation:
            raise ValueError("Missing or excessive provider usage; reservation retained")
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("Invalid provider choices")
        message = choices[0].get("message", {})
        if not isinstance(message, dict):
            raise ValueError('Invalid provider message')
        # The response is data for the controller, never host code or actions.
        return {"model": MODEL, "message": message, "finish_reason": choices[0].get("finish_reason"),
                "usage": usage, "cost_usd": usage.get("cost")}, tokens

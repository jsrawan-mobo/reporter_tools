"""One way to ask any LLM for JSON, so models can be swapped and compared.

    from llm import get_llm
    llm = get_llm("ollama:llama3.1:8b")        # or "ollama:qwen2.5:7b", "gemini:<model>", "openai:<model>", "none"
    answer = llm.json(system, prompt, schema)   # -> dict that matches the JSON schema

Local (Ollama) models run on this computer: nothing leaves it. Gemini and OpenAI send the prompt, which
contains interview transcripts, to Google / OpenAI: get approval before using them on interview data.
Keys come from the environment (.env, never committed): GEMINI_API_KEY (or GOOGLE_API_KEY), OPENAI_API_KEY.
Ollama's address: OLLAMA_HOST (default http://localhost:11434; from Docker: http://host.docker.internal:11434).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from dataclasses import dataclass, field

import requests

try:  # API keys from .env in the repo root (git-ignored); variables already set win
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
except ImportError:
    pass

LOCAL = ("ollama", "none")


@dataclass
class Usage:
    calls: int = 0
    failures: int = 0          # calls that never returned valid JSON
    retries: int = 0
    seconds: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class LLM:
    """Base class. Subclasses implement _call(system, prompt, schema) -> (text, tokens_in, tokens_out)."""
    model: str = ""
    provider: str = ""
    temperature: float = 0.0
    usage: Usage = field(default_factory=Usage)

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}" if self.model else self.provider

    @property
    def local(self) -> bool:
        return self.provider in LOCAL

    def json(self, system: str, prompt: str, schema: dict, tries: int = 2) -> dict | None:
        """The model's answer as a dict, or None if it never gave valid JSON with the required keys."""
        for attempt in range(tries):
            started = time.time()
            try:
                text, t_in, t_out = self._call(system, prompt, schema)
            except requests.RequestException as exc:
                text, t_in, t_out = f"<error {exc}>", 0, 0
            self.usage.calls += 1
            self.usage.seconds += time.time() - started
            self.usage.tokens_in += t_in
            self.usage.tokens_out += t_out
            data = _parse(text)
            if isinstance(data, dict) and all(k in data for k in schema.get("required", [])):
                return data
            if attempt + 1 < tries:
                self.usage.retries += 1
        self.usage.failures += 1
        return None

    def _call(self, system: str, prompt: str, schema: dict) -> tuple[str, int, int]:
        raise NotImplementedError


def _parse(text: str):
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except ValueError:
                return None
    return None


class Ollama(LLM):
    def __init__(self, model: str, **kw):
        super().__init__(model=model, provider="ollama", **kw)
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host

    def _call(self, system, prompt, schema):
        r = requests.post(f"{self.host}/api/chat", timeout=600, json={
            "model": self.model, "stream": False, "format": schema,
            "options": {"temperature": self.temperature, "seed": 7, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        })
        r.raise_for_status()
        d = r.json()
        return d["message"]["content"], d.get("prompt_eval_count", 0), d.get("eval_count", 0)


class OpenAI(LLM):
    def __init__(self, model: str, **kw):
        super().__init__(model=model, provider="openai", **kw)
        from openai import OpenAI as Client

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY (in .env) to use OpenAI models.")
        self.client = Client()

    def _call(self, system, prompt, schema):
        r = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature,
            response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": _strict(schema), "strict": True}},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        u = r.usage
        return r.choices[0].message.content, getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)


class Gemini(LLM):
    def __init__(self, model: str, **kw):
        super().__init__(model=model, provider="gemini", **kw)
        from google import genai

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (in .env) to use Gemini models.")
        self.client = genai.Client(api_key=key)

    def _call(self, system, prompt, schema):
        from google.genai import types

        r = self.client.models.generate_content(
            model=self.model, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=self.temperature,
                                               response_mime_type="application/json", response_json_schema=schema),
        )
        u = r.usage_metadata
        return r.text, getattr(u, "prompt_token_count", 0) or 0, getattr(u, "candidates_token_count", 0) or 0


class NoLLM(LLM):
    """The placeholder: no model. Callers use similarity order and simple rules instead."""

    def __init__(self, **kw):
        super().__init__(model="", provider="none", **kw)

    def json(self, system, prompt, schema, tries=2):
        return None


def _strict(schema: dict) -> dict:
    """OpenAI strict mode: every object lists all its properties as required and allows no others."""
    s = dict(schema)
    if s.get("type") == "object":
        s["properties"] = {k: _strict(v) for k, v in s.get("properties", {}).items()}
        s["required"] = list(s["properties"])
        s["additionalProperties"] = False
    if s.get("type") == "array" and "items" in s:
        s["items"] = _strict(s["items"])
    for k in ("minimum", "maximum"):
        s.pop(k, None)
    return s


def get_llm(spec: str, **kw) -> LLM:
    """'none' | 'ollama:<model>' | 'gemini:<model>' | 'openai:<model>'."""
    provider, _, model = spec.partition(":")
    provider = provider.lower().strip()
    if provider == "none":
        return NoLLM(**kw)
    if not model:
        raise ValueError(f"Name the model too, e.g. ollama:llama3.1:8b (got {spec!r})")
    if provider == "ollama":
        return Ollama(model, **kw)
    if provider == "openai":
        return OpenAI(model, **kw)
    if provider == "gemini":
        return Gemini(model, **kw)
    raise ValueError(f"Unknown LLM provider {provider!r}: use none, ollama, gemini or openai")


def Reranker(model: str = "Xenova/ms-marco-MiniLM-L-12-v2"):
    """The search reranker (src/embeddings/reranker.py), for comparisons next to the LLMs."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "embeddings"))
    from reranker import Reranker as _Reranker

    return _Reranker(model)

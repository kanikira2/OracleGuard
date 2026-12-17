"""Model clients. Every call is logged (prompt, response, model, settings) to a JSONL file and cached,
so a pilot can be resumed, audited and released as data.

provider "openai"    : any OpenAI-compatible endpoint (Ollama http://localhost:11434/v1, LM Studio,
                       vLLM, OpenAI). API key read from the environment variable named in the config.
provider "anthropic" : Anthropic Messages API (key in ANTHROPIC_API_KEY or the named variable).
provider "fake"      : deterministic stand-in used ONLY by the kit's self-tests. Results produced with it
                       are marked as fixtures and are refused by the paper builder.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import requests


class LLM:
    def __init__(self, cfg: dict, log_path: str):
        self.cfg = cfg
        self.provider = cfg["provider"]
        self.model = cfg["model"]
        self.log_path = log_path
        self.cache = {}
        if os.path.exists(log_path):
            for line in open(log_path, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec["response"]
                except (ValueError, KeyError):
                    pass
        if self.provider == "fake":
            from .fake_llm import FakeModel
            self.fake = FakeModel(seed=cfg.get("seed", 0))

    def _key(self, messages, temperature, sample):
        h = hashlib.sha256(json.dumps([self.provider, self.model, messages, temperature, sample],
                                      sort_keys=True).encode()).hexdigest()
        return h

    def complete(self, messages: list[dict], temperature: float, sample: int = 0, meta: dict | None = None) -> str:
        key = self._key(messages, temperature, sample)
        if key in self.cache:
            return self.cache[key]
        t0 = time.time()
        if self.provider == "fake":
            text = self.fake.respond(messages, meta or {}, sample)
        elif self.provider == "openai":
            text = self._openai(messages, temperature, sample)
        elif self.provider == "anthropic":
            text = self._anthropic(messages, temperature)
        else:
            raise ValueError(f"unknown provider {self.provider}")
        rec = dict(key=key, provider=self.provider, model=self.model, temperature=temperature, sample=sample,
                   messages=messages, response=text, seconds=round(time.time() - t0, 2),
                   timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.cache[key] = text
        return text

    def _openai(self, messages, temperature, sample):
        base = self.cfg.get("base_url", "http://localhost:11434/v1").rstrip("/")
        key_env = self.cfg.get("api_key_env")
        headers = {"Content-Type": "application/json"}
        if key_env and os.environ.get(key_env):
            headers["Authorization"] = f"Bearer {os.environ[key_env]}"
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "max_tokens": self.cfg.get("max_tokens", 3000)}
        if self.cfg.get("send_seed", True):
            body["seed"] = 1000 + sample
        for attempt in range(5):
            r = requests.post(f"{base}/chat/completions", headers=headers, json=body,
                              timeout=self.cfg.get("timeout", 600))
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            if r.status_code in (429, 500, 502, 503) and attempt < 4:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"model endpoint returned {r.status_code}: {r.text[:300]}")

    def _anthropic(self, messages, temperature):
        key = os.environ.get(self.cfg.get("api_key_env") or "ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("set ANTHROPIC_API_KEY (or the variable named in api_key_env)")
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [m for m in messages if m["role"] != "system"]
        body = {"model": self.model, "max_tokens": self.cfg.get("max_tokens", 3000), "temperature": temperature,
                "system": system, "messages": msgs}
        for attempt in range(5):
            r = requests.post("https://api.anthropic.com/v1/messages", json=body, timeout=self.cfg.get("timeout", 600),
                              headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                       "content-type": "application/json"})
            if r.status_code == 200:
                return "".join(c.get("text", "") for c in r.json().get("content", []))
            if r.status_code in (429, 500, 529) and attempt < 4:
                time.sleep(10 * (attempt + 1))
                continue
            raise RuntimeError(f"Anthropic API returned {r.status_code}: {r.text[:300]}")

# core/llm_client.py
import time
import random
from pathlib import Path
from typing import Callable
from dotenv import load_dotenv
import anthropic
from anthropic.types import Message, Usage

from core.db import CallDB, DB_PATH

load_dotenv()

RETRYABLE = (
    anthropic.APIConnectionError,  # Network
    anthropic.RateLimitError,  # 429
    anthropic.InternalServerError,  # 5xx
)


class LLMClient:
    """Simple Anthropic LLM client with retry and logging to SQLite database."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        project: str = "phase0",
        max_retries: int = 4,
        db_path: Path | str = DB_PATH,
    ) -> None:
        # max_retries=0, deal with retry on our own
        # ANTHROPIC_API_KEY environment is automatically loaded by the SDK from .env
        self.client = anthropic.Anthropic(max_retries=0)
        self.model = model
        self.project = project
        self.max_retries = max_retries
        self.db = CallDB(db_path)

    def _log(
        self,
        *,
        usage: Usage | None = None,
        latency_ms: int,
        streamed: bool,
        ok: bool,
        error: str | None = None,
    ) -> float:
        return self.db.log(
            project=self.project,
            model=self.model,
            usage=usage,
            latency_ms=latency_ms,
            streamed=streamed,
            ok=ok,
            error=error,
        )

    def _with_retry(
        self, call_fn: Callable[[], tuple[Message, Usage]], *, streamed: bool
    ) -> Message:
        attempt, t0 = 0, time.time()
        while True:
            try:
                result, usage = call_fn()
                self._log(
                    usage=usage,
                    latency_ms=int((time.time() - t0) * 1000),
                    streamed=streamed,
                    ok=True,
                )
                return result
            except RETRYABLE as e:
                attempt += 1
                if attempt > self.max_retries:
                    self._log(
                        latency_ms=int((time.time() - t0) * 1000),
                        streamed=streamed,
                        ok=False,
                        error=repr(e),
                    )
                    raise
                backoff = min(2**attempt + random.random(), 30)
                print(
                    f"[retry {attempt}/{self.max_retries}] {type(e).__name__}; "
                    f"sleeping {backoff:.1f}s"
                )
                time.sleep(backoff)

    def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        tools: list | None = None,
        max_tokens: int = 1024,
    ) -> Message:
        def _call():
            kw = dict(model=self.model, max_tokens=max_tokens, messages=messages)
            if system:
                kw["system"] = system
            if tools:
                kw["tools"] = tools
            resp = self.client.messages.create(**kw)
            return resp, resp.usage

        return self._with_retry(_call, streamed=False)

    def stream(
        self, messages: list[dict], system: str | None = None, max_tokens: int = 1024
    ) -> Message:
        def _call():
            kw = dict(model=self.model, max_tokens=max_tokens, messages=messages)
            if system:
                kw["system"] = system
            with self.client.messages.stream(**kw) as s:
                for text in s.text_stream:
                    print(text, end="", flush=True)
                print()
                final = s.get_final_message()
            return final, final.usage

        return self._with_retry(_call, streamed=True)


if __name__ == "__main__":
    c = LLMClient(project="phase0-smoke")
    r = c.complete([{"role": "user", "content": "Say hi in 5 words."}])
    print(r.content[0].text)
    c.stream([{"role": "user", "content": "Count to 5, one number per line."}])

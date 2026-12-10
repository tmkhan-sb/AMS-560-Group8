"""Google Gemini REST API client with thread-safe wall-clock rate limiting and 429 exponential backoff."""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Set

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_RPM = 14.0
DEFAULT_RPD = 500
DEFAULT_MIN_INTERVAL_S = 4.3  # >= 60 / 14s to stay safely under 15 RPM Free Tier limit


class GeminiLLMBackend:
    """Thread-safe Gemini backend enforcing >= 4.3s between requests and exponential backoff on HTTP 429."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        rpm: float = DEFAULT_RPM,
        rpd: int = DEFAULT_RPD,
        min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
        max_retries: int = 6,
        base_backoff_s: float = 5.0,
        max_backoff_s: float = 65.0,
        timeout: float = 60.0,
        skip_warmup: bool = False,
        **_: Any,
    ) -> None:
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        if not resolved_key:
            raise RuntimeError(
                "Set GEMINI_API_KEY (or pass --gemini-api-key) to use the Gemini backend."
            )

        self.api_key: str = resolved_key
        self.model: str = (
            (model or os.environ.get("GEMINI_MODEL") or os.environ.get("GEMINI_FLASH_MODEL") or DEFAULT_GEMINI_MODEL)
            .strip()
        )
        self.provider: str = "gemini"
        self.base_url: str = GEMINI_API_BASE_URL
        self.root_url: str = GEMINI_API_BASE_URL

        self.rpm: float = max(1.0, float(rpm))
        self.rpd: int = max(1, int(rpd))
        self.min_interval_s: float = max(DEFAULT_MIN_INTERVAL_S, float(min_interval_s), 60.0 / self.rpm)
        self.max_retries: int = max(0, int(max_retries))
        self.base_backoff_s: float = max(1.0, float(base_backoff_s))
        self.max_backoff_s: float = max(self.base_backoff_s, float(max_backoff_s))
        self.timeout: float = float(timeout)

        self._rate_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._next_allowed_time: float = (
            time.monotonic() + self.min_interval_s if skip_warmup else 0.0
        )

        self.call_count: int = 0
        self.success_count: int = 0
        self.error_count: int = 0

    def _acquire_rate_limit_slot(self) -> None:
        """Reserve the next wall-clock execution slot separated by at least `min_interval_s` (>= 4.3s)."""
        with self._rate_lock:
            now = time.monotonic()
            if self._next_allowed_time <= 0.0:
                wait_s = 0.0
                self._next_allowed_time = now + self.min_interval_s
            elif now < self._next_allowed_time:
                wait_s = self._next_allowed_time - now
                self._next_allowed_time += self.min_interval_s
            else:
                wait_s = 0.0
                self._next_allowed_time = now + self.min_interval_s

        if wait_s > 0.0:
            time.sleep(wait_s)

    def _push_rate_limit_cooldown(self, cooldown_s: float) -> None:
        """Push the next allowed request timestamp forward after a 429 or transient server error."""
        with self._rate_lock:
            target = time.monotonic() + max(0.0, cooldown_s) + self.min_interval_s
            if target > self._next_allowed_time:
                self._next_allowed_time = target

    @staticmethod
    def _parse_retry_after(headers: Any) -> Optional[float]:
        if headers is None:
            return None
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if not raw:
            return None
        try:
            val = float(str(raw).strip())
            return val if val > 0.0 else None
        except ValueError:
            return None

    def _endpoint_url(self) -> str:
        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        encoded_key = urllib.parse.quote(self.api_key, safe="")
        return f"{self.base_url}/{model_path}:generateContent?key={encoded_key}"

    @staticmethod
    def _extract_response_text(payload: Dict[str, Any]) -> str:
        candidates = payload.get("candidates") or []
        if not candidates:
            block_reason = (payload.get("promptFeedback") or {}).get("blockReason")
            if block_reason:
                raise RuntimeError(f"Gemini blocked prompt (blockReason={block_reason})")
            raise RuntimeError(f"Gemini returned no candidates: {json.dumps(payload)[:300]}")

        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        texts = [str(p["text"]) for p in parts if isinstance(p, dict) and "text" in p]
        if not texts:
            finish_reason = candidates[0].get("finishReason")
            raise RuntimeError(f"Gemini returned empty text parts (finishReason={finish_reason})")
        return "".join(texts).strip()

    def _generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> str:
        """Execute a rate-limited Gemini generateContent call with exponential backoff on HTTP 429."""
        gen_config: Dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_tokens),
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        body: Dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": str(prompt)}],
                }
            ],
            "generationConfig": gen_config,
        }
        if system_prompt and str(system_prompt).strip():
            body["systemInstruction"] = {
                "parts": [{"text": str(system_prompt).strip()}]
            }

        encoded_body = json.dumps(body).encode("utf-8")
        url = self._endpoint_url()

        with self._stats_lock:
            self.call_count += 1

        self._acquire_rate_limit_slot()

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=encoded_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw_bytes = resp.read()
                parsed = json.loads(raw_bytes.decode("utf-8"))
                text = self._extract_response_text(parsed)
                with self._stats_lock:
                    self.success_count += 1
                return text

            except urllib.error.HTTPError as exc:
                status = int(getattr(exc, "code", 0) or 0)
                err_detail = ""
                try:
                    err_detail = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    err_detail = str(exc)

                retryable = status in (429, 500, 502, 503, 504)
                last_exc = RuntimeError(f"Gemini HTTP {status}: {err_detail[:400]}")

                if not retryable or attempt >= self.max_retries:
                    break

                retry_after = self._parse_retry_after(getattr(exc, "headers", None))
                exp_delay = min(self.max_backoff_s, self.base_backoff_s * (2 ** attempt))
                jitter = random.uniform(0.0, 0.5)
                backoff_s = max(exp_delay + jitter, retry_after or 0.0)
                self._push_rate_limit_cooldown(backoff_s)
                print(
                    f"[LLM WARNING] Gemini HTTP {status} (attempt {attempt + 1}/{self.max_retries + 1}); "
                    f"retrying in {backoff_s:.2f}s...",
                    flush=True,
                )
                time.sleep(backoff_s)

            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_exc = RuntimeError(f"Gemini network error: {exc!r}")
                if attempt >= self.max_retries:
                    break
                backoff_s = min(self.max_backoff_s, self.base_backoff_s * (2 ** attempt)) + random.uniform(0.0, 0.5)
                self._push_rate_limit_cooldown(backoff_s)
                print(
                    f"[LLM WARNING] Gemini connection error (attempt {attempt + 1}/{self.max_retries + 1}); "
                    f"retrying in {backoff_s:.2f}s...",
                    flush=True,
                )
                time.sleep(backoff_s)

            except Exception as exc:
                last_exc = exc
                break

        with self._stats_lock:
            self.error_count += 1
        assert last_exc is not None
        raise last_exc

    def warmup(self) -> str:
        """Verify connectivity and prime the wall-clock rate limiter."""
        print(
            f"[LLM] Warming up Gemini model '{self.model}' "
            f"(pacing={self.rpm:.0f} RPM, min_delay={self.min_interval_s:.2f}s, cap={self.rpd} RPD)...",
            flush=True,
        )
        reply = self._generate_text(
            "Reply with the single word READY.",
            temperature=0.0,
            max_tokens=16,
            json_mode=False,
        )
        clean_reply = reply.strip().splitlines()[0] if reply.strip() else "READY"
        print(f"[LLM] Gemini ready! Model='{self.model}' | Reply='{clean_reply}'", flush=True)
        return clean_reply

    def _call(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
        **_: Any,
    ) -> str:
        """Primary extraction/parsing entry point used by EventIngestor."""
        return self._generate_text(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    def chat(self, prompt: str, **kwargs: Any) -> str:
        return self._call(prompt, **kwargs)

    def generate(self, prompt: str, **kwargs: Any) -> str:
        return self._call(prompt, **kwargs)

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **_: Any,
    ) -> str:
        """Storyline/event completion entry point used by EventStreamGenerator."""
        return self._generate_text(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
        )

    def write_report(
        self,
        event_desc: str,
        source_type: str,
        mention: Optional[Set[str]] = None,
        fields: Optional[Dict[str, Any]] = None,
        error: str = "",
        **_: Any,
    ) -> str:
        """Render a single synthetic report message for EventStreamGenerator."""
        mention_list = sorted(str(m) for m in (mention or set()))
        fields_dict = dict(fields or {})
        prompt = (
            "Write a single realistic NYC incident/event report message.\n"
            f"- Source channel: {source_type}\n"
            f"- Event description: {event_desc}\n"
            f"- Fields to mention: {json.dumps(mention_list)}\n"
            f"- Structured details: {json.dumps(fields_dict, default=str)}\n"
        )
        if error:
            prompt += f"- Noise/error perturbation to reflect naturally: {error}\n"
        if source_type == "twitter":
            prompt += "- Keep it under 260 characters in casual social-media style.\n"
        prompt += "Return ONLY the report text with no quotes or markdown."

        text = self._generate_text(
            prompt=prompt,
            temperature=0.7,
            max_tokens=256,
            json_mode=False,
        )
        return text.strip().strip('"')

    def write_reports_batch(self, specs: List[Dict[str, Any]]) -> Dict[str, str]:
        """Render an entire simulated time window of report specs in a single Gemini API call."""
        if not specs:
            return {}

        compact_specs: List[Dict[str, Any]] = []
        for spec in specs:
            compact_specs.append(
                {
                    "id": str(spec["id"]),
                    "source_type": str(spec.get("source_type") or "twitter"),
                    "event_desc": str(spec.get("event_desc") or ""),
                    "mention": sorted(str(m) for m in (spec.get("mention") or [])),
                    "fields": dict(spec.get("fields") or {}),
                    "error": str(spec.get("error") or ""),
                }
            )

        prompt = (
            "Generate realistic NYC event/crowd/transit report texts for each item below.\n"
            "Rules:\n"
            "1. Return a single JSON object mapping each item's 'id' string to its generated report text.\n"
            "2. Match the tone of 'source_type' (twitter <= 260 chars, news = brief headline/blurb, "
            "feed = concise ops alert, trusted = official transit advisory).\n"
            "3. Include the attributes listed in 'mention' using the values in 'fields'.\n"
            "4. If 'error' is non-empty, naturally reflect that inaccuracy or noise.\n\n"
            f"Items:\n{json.dumps(compact_specs, default=str)}"
        )

        raw = self._generate_text(
            prompt=prompt,
            temperature=0.7,
            max_tokens=min(8192, max(512, 160 * len(compact_specs))),
            json_mode=True,
        )

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from write_reports_batch, got {type(parsed).__name__}")

        return {str(k): str(v).strip() for k, v in parsed.items() if v is not None}
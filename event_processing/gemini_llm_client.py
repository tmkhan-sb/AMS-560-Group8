"""Google Gemini REST API client matching the RemoteColabLLMBackend interface with batching and rate limits."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import os
import random
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Set
import urllib.error
import urllib.request

try:
    from remote_llm_client import _parse_json_lenient
except ImportError:
    from event_processing.remote_llm_client import _parse_json_lenient

GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    raw = header_val.strip()
    try:
        return max(0.1, float(raw))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.1, delta)
    except Exception:
        return None


class GeminiLLMBackend:
    """Drop-in replacement for RemoteColabLLMBackend backed by Google's Gemini API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: int = 3,
        rpm_limit: Optional[float] = None,
        max_daily_requests: Optional[int] = None,
    ):
        self.provider = "gemini"
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not self.api_key:
            raise RuntimeError(
                "Set GEMINI_API_KEY (or pass --gemini-api-key) to use the Gemini backend."
            )

        clean_model = (
            model
            or os.environ.get("GEMINI_MODEL")
            or os.environ.get("GEMINI_FLASH_MODEL")
            or DEFAULT_GEMINI_MODEL
        ).strip()
        if clean_model.startswith("models/"):
            clean_model = clean_model[len("models/") :]
        self.model: str = clean_model

        self.root_url = GEMINI_API_ROOT
        self.base_url = f"{GEMINI_API_ROOT}/models/{self.model}:generateContent"
        env_timeout = os.environ.get("REMOTE_LLM_TIMEOUT")
        self.timeout = float(timeout if timeout is not None else (env_timeout or 90.0))
        self.max_retries = max(0, int(max_retries))

        # Free-tier pacing defaults for gemini-3.5-flash-lite: 15 RPM, 500 RPD.
        # Set GEMINI_RPM_LIMIT=0 or GEMINI_RPD_LIMIT=0 on paid tiers to disable throttling.
        env_rpm = os.environ.get("GEMINI_RPM_LIMIT")
        effective_rpm = float(rpm_limit if rpm_limit is not None else (env_rpm if env_rpm is not None else 15.0))
        self.rpm_limit: float = max(0.0, effective_rpm)
        self._min_request_interval_s: float = (60.0 / self.rpm_limit) if self.rpm_limit > 0.0 else 0.0

        env_rpd = os.environ.get("GEMINI_RPD_LIMIT")
        effective_rpd = int(max_daily_requests if max_daily_requests is not None else (env_rpd if env_rpd is not None else 500))
        self.max_daily_requests: int = max(0, effective_rpd)

        self._rate_lock = threading.Lock()
        self._last_request_mono: float = 0.0

        self._count_lock = threading.Lock()
        self.call_count = 0
        self.success_count = 0
        self.error_count = 0
        self.last_error: Optional[str] = None

    def _pace_and_check_quota(self) -> None:
        """Enforce RPM request spacing and stop cleanly if the daily request cap is reached."""
        with self._count_lock:
            if self.max_daily_requests > 0 and self.call_count >= self.max_daily_requests:
                raise RuntimeError(
                    f"Gemini daily request cap reached ({self.call_count}/{self.max_daily_requests} RPD). "
                    "Increase batch_min or set GEMINI_RPD_LIMIT=0 if on a paid tier."
                )
            self.call_count += 1

        if self._min_request_interval_s > 0.0:
            with self._rate_lock:
                now = time.monotonic()
                wait_s = self._min_request_interval_s - (now - self._last_request_mono)
                if wait_s > 0.0:
                    time.sleep(wait_s)
                self._last_request_mono = time.monotonic()

    def _post_generate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "x-goog-api-key": self.api_key,
                "User-Agent": "EventPipeline/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _extract_reply_text(data: Dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            raise RuntimeError(f"Gemini returned no candidates (promptFeedback={feedback!r})")
        first = candidates[0]
        parts = (first.get("content") or {}).get("parts") or []
        text_chunks = [
            str(p["text"])
            for p in parts
            if isinstance(p, dict) and "text" in p and not p.get("thought", False)
        ]
        reply = "".join(text_chunks).strip()
        if not reply:
            finish = first.get("finishReason")
            raise RuntimeError(f"Gemini returned empty text parts (finishReason={finish!r})")
        return reply

    def _generate_text(
        self,
        system: str,
        user: str,
        max_tokens: int = 256,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str:
        self._pace_and_check_quota()

        model_low = self.model.lower()
        effective_max_tokens = max(int(max_tokens), 64)
        gen_cfg: Dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": effective_max_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        # Minimize thinking overhead so maxOutputTokens goes to actual JSON/text output.
        if "2.5" in model_low and "flash" in model_low:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        elif "3." in model_low or "3-" in model_low:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "minimal"}

        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }

        for attempt in range(self.max_retries + 1):
            try:
                data = self._post_generate(payload)
                reply = self._extract_reply_text(data)
                with self._count_lock:
                    self.success_count += 1
                return reply
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                self.last_error = f"HTTP {exc.code}: {body[:250]}"
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = _parse_retry_after(
                        exc.headers.get("Retry-After") if exc.headers else None
                    )
                    wait_s = (
                        retry_after
                        if retry_after is not None
                        else min(30.0, 2 ** (attempt + 1)) + random.random()
                    )
                    time.sleep(wait_s)
                    with self._rate_lock:
                        self._last_request_mono = time.monotonic()
                    continue
                break
            except (TimeoutError, socket.timeout, urllib.error.URLError, Exception) as exc:
                self.last_error = repr(exc)
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                break

        with self._count_lock:
            self.error_count += 1
            err_n = self.error_count
        if err_n <= 3:
            print(f"[LLM ERROR #{err_n}] {self.last_error}", flush=True)
        raise RuntimeError(self.last_error or "Gemini LLM request failed")

    def warmup(self) -> None:
        """Send one short request at startup to verify the API key and model."""
        print(
            f"[LLM] Warming up Gemini model '{self.model}' "
            f"(pacing={self.rpm_limit:g} RPM, cap={self.max_daily_requests or 'unlimited'} RPD)...",
            flush=True,
        )
        reply = self._generate_text(
            "Reply with only the word READY.", "Ping", max_tokens=16, temperature=0.0
        )
        print(f"[LLM] Gemini ready! Model='{self.model}' | Reply='{reply}'", flush=True)

    # ---- Interface for EventIngestor (_llm_json calls backend._call) ----
    def _call(
        self,
        system_or_prompt: str,
        user: Optional[str] = None,
        schema: Optional[dict] = None,
        max_tokens: int = 512,
    ) -> dict:
        if user is None:
            system = "Return strictly valid JSON only."
            prompt = system_or_prompt
        elif schema is None:
            system = "Return strictly valid JSON only."
            prompt = (
                f"{system_or_prompt}\nReturn strictly valid JSON matching this schema: {json.dumps(user)}"
                if isinstance(user, dict)
                else f"{system_or_prompt}\n\n{user}"
            )
        else:
            system = (
                f"{system_or_prompt}\nReturn strictly valid JSON matching this schema: "
                f"{json.dumps(schema, separators=(',', ':'))}"
            )
            prompt = user

        # Scale max_tokens generously for multi-report micro-batches in EventIngestor
        scaled_tokens = max(int(max_tokens), 2048) if user is not None else max(int(max_tokens), 512)
        raw = self._generate_text(
            system=system,
            user=prompt,
            max_tokens=scaled_tokens,
            json_mode=True,
            temperature=0.0,
        )
        return _parse_json_lenient(raw)

    # ---- Interface for EventStreamGenerator (storyline event invention) ----
    def complete(self, prompt: str) -> str:
        return self._generate_text(
            system="Return strictly valid JSON only.",
            user=prompt,
            max_tokens=300,
            json_mode=True,
            temperature=0.7,
        )

    # ---- Interface for EventStreamGenerator (single report text rendering) ----
    def write_report(
        self,
        event_desc: str,
        source_type: str,
        mention: Set[str],
        fields: Dict[str, Any],
        error: str = "",
    ) -> str:
        style = {
            "twitter": "a casual, concise social media post (under 220 chars)",
            "news": "a one-sentence local transit news update",
            "feed": "a structured venue/city ops telemetry alert",
            "trusted": "an official NYC transit/venue bulletin",
        }.get(source_type, "a short transit report")

        ordered_keys = [k for k in ("venue", "type", "time", "mag") if k in fields]
        must_include = [f"{k}={fields[k]}" for k in ordered_keys]
        system = (
            f"Write {style} (1-2 sentences). Include all provided facts verbatim. "
            "Output ONLY the message text with no quotes or preamble."
        )
        user = f"Event: {event_desc}\nRequired facts: {', '.join(must_include)}"
        if error:
            user += f"\nReflect this inaccuracy naturally without mentioning errors: {error}"

        raw = self._generate_text(
            system=system,
            user=user,
            max_tokens=110,
            json_mode=False,
            temperature=0.6,
        )
        cleaned = " ".join(raw.splitlines()).strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1].strip()
        return cleaned

    # ---- Batched Interface for LiveEventSimulationBridge (whole window in 1 call) ----
    def write_reports_batch(self, specs: List[Dict[str, Any]]) -> Dict[str, str]:
        """Render an entire simulated time window of report specs in a single Gemini call."""
        if not specs:
            return {}

        style_map = {
            "twitter": "casual social media post (under 220 chars)",
            "news": "one-sentence local transit news update",
            "feed": "structured venue/city ops telemetry alert",
            "trusted": "official NYC transit/venue bulletin",
        }
        compact_items: List[Dict[str, Any]] = []
        for s in specs:
            fields = s.get("fields") or {}
            facts = [f"{k}={fields[k]}" for k in ("venue", "type", "time", "mag") if k in fields]
            entry: Dict[str, Any] = {
                "id": str(s["id"]),
                "style": style_map.get(str(s.get("source_type", "")), "short transit report"),
                "event": str(s.get("event_desc", "")),
                "facts": facts,
            }
            if s.get("error"):
                entry["inaccuracy"] = str(s["error"])
            compact_items.append(entry)

        system = (
            "Write realistic 1-2 sentence transit/event messages for every item in the input list. "
            "Include all listed facts verbatim, match each item's requested style, and naturally reflect "
            "any 'inaccuracy' without mentioning errors. Return strictly valid JSON in the shape: "
            '{"reports": [{"id": "<id>", "text": "<message>"}]}.'
        )
        max_tokens = max(512, min(16384, len(compact_items) * 95 + 256))
        raw = self._generate_text(
            system=system,
            user=json.dumps({"items": compact_items}, separators=(",", ":")),
            max_tokens=max_tokens,
            json_mode=True,
            temperature=0.7,
        )
        parsed = _parse_json_lenient(raw)
        rows = parsed.get("reports") if isinstance(parsed, dict) else parsed
        out: Dict[str, str] = {}
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and "id" in row and "text" in row:
                    cleaned = " ".join(str(row["text"]).splitlines()).strip()
                    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
                        cleaned = cleaned[1:-1].strip()
                    if cleaned:
                        out[str(row["id"])] = cleaned
        return out

    def extract(self, text: str, known_names: Optional[List[str]] = None) -> dict:
        schema = {
            "event_type": "string or null",
            "location_name": "string from known_names or null",
            "start_time": "HH:MM 24h or null",
            "end_time": "HH:MM 24h or null",
            "magnitude": "integer or null",
        }
        system = "Extract NYC event details from the report. Return JSON only."
        user = f"Known locations: {json.dumps((known_names or [])[:100])}\nReport: {text}"
        return self._call(system, user, schema, max_tokens=180)
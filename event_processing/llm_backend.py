"""
LLM backends for the two LLM-shaped jobs in the system:
  write_report()  Event Stream Generator: realistic report text for a source type
  extract()       Event Ingestor: structured attributes from free text
  paraphrase()    one-off: rewrite the generator's templates in N styles (paraphrase bank)

Backends (all expose the same three methods):
  LocalModelBackend  open-weight model served on the machine / cluster node you run on
                       kind="ollama"  -> Ollama's /api/chat           (default: qwen3:8b, thinking off)
                       kind="vllm"    -> vLLM, or any other server that speaks the OpenAI-compatible format (/v1/chat/completions)
                     Needs only the standard library; works on Python 3.8.
  ClaudeBackend      Anthropic API (needs `pip install anthropic`, Python 3.10+, an API key)
  DryRunBackend      no model at all: the built-in parser + trivial paraphrases, for testing the pipeline

Choose with make_backend("ollama" | "vllm" | "claude" | "dryrun", model=..., endpoint=...).
Every call is deterministic (temperature 0) and the extraction output is constrained to a JSON schema.
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
import json
import math
import re
import time as _time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Union

DEFAULT_LOCAL_MODEL = "qwen3:8b"            # Ollama tag; use "Qwen/Qwen3-8B" for vLLM
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
PLACEHOLDERS = ("{venue}", "{time}", "{mag}", "{type}")

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "event_type": {"type": ["string", "null"]},
        "location_name": {"type": ["string", "null"], "description": "exact venue or zone name from the list, or null"},
        "end_time": {"type": ["string", "null"], "description": "24h HH:MM when the event ends, or null"},
        "magnitude": {"type": ["integer", "null"], "description": "attendance / crowd size, or null"},
    },
    "required": ["event_type", "location_name", "end_time", "magnitude"],
    "additionalProperties": False,
}
BATCH_EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "event_type": {"type": ["string", "null"]},
                    "location_name": {"type": ["string", "null"]},
                    "end_time": {"type": ["string", "null"]},
                    "magnitude": {"type": ["integer", "null"]},
                },
                "required": ["id", "event_type", "location_name", "end_time", "magnitude"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}
PARAPHRASE_SCHEMA = {
    "type": "object",
    "properties": {"variants": {"type": "array", "items": {"type": "string"}}},
    "required": ["variants"],
    "additionalProperties": False,
}
STYLE = {"twitter": "a casual tweet under 200 characters", "news": "one or two sentences of a local news brief",
         "feed": "one terse line from an automated venue feed", "trusted": "one line from an official venue statement"}


def _safe_int(val: Any, default: int) -> int:
    if isinstance(val, dict):
        for k in ("max_tokens", "max_output_tokens", "num_predict", "value", "tokens"):
            if k in val:
                val = val[k]
                break
        else:
            return default
    if isinstance(val, bool) or val is None:
        return default
    try:
        if isinstance(val, float) and not math.isfinite(val):
            return default
        return max(1, int(float(val))) if isinstance(val, str) else max(1, int(val))
    except (TypeError, ValueError):
        return default


def _normalize_call_args(
    schema: Any,
    max_tokens: Any,
    default_tokens: int,
) -> tuple[Optional[dict], int]:
    """Tolerate callers passing (schema, max_tokens) or (max_tokens, schema) in either order."""
    if isinstance(schema, (int, float)) and not isinstance(schema, bool) and (
        isinstance(max_tokens, dict) or max_tokens is None
    ):
        schema, max_tokens = max_tokens, schema
    norm_schema = schema if isinstance(schema, dict) else None
    norm_tokens = _safe_int(max_tokens, default_tokens)
    return norm_schema, norm_tokens


# ---------------------------------------------------------------- shared prompts
def report_prompt(event_desc: str, source_type: str, mention: Any, fields: Optional[Dict[str, Any]]):
    mention_list = [str(m) for m in ([mention] if isinstance(mention, str) else (mention or ()))]
    f = fields if isinstance(fields, dict) else {}
    style_desc = STYLE.get(str(source_type or "").lower(), "one concise report line")
    system = ("You write short synthetic social/news text for a transportation research simulation. "
              "Output only the text, no quotes or commentary.")
    user = (f"Event: {event_desc}.\nWrite {style_desc} about it. It must state these attributes exactly "
            f"as given: {', '.join(sorted(mention_list))}. Use the venue name '{f.get('venue', '')}', the time '{f.get('time', '')}' "
            f"and the attendance '{f.get('mag', '')}' verbatim where mentioned. Do not mention the other attributes.")
    return system, user


def extract_prompt(text: Any, known_names: Optional[List[str]]):
    names = list(known_names or [])
    if isinstance(text, (list, tuple)):
        items = [{"id": i, "text": str(t)} for i, t in enumerate(text)]
        system = ("Extract event attributes for EACH report in the JSON array. Return location_name only as one of the "
                  "known names (exact spelling) or null. end_time is the time the event ENDS in 24-hour HH:MM. "
                  "Never guess values that are not in the text. Answer with JSON only.")
        user = f"Known venue/zone names: {json.dumps(names)}\n\nReports: {json.dumps(items, separators=(',', ':'))}"
        return system, user
    system = ("Extract event attributes from a short report. Return location_name only as one of the known "
              "names (exact spelling) or null. end_time is the time the event ENDS in 24-hour HH:MM. "
              "Never guess values that are not in the text. Answer with JSON only.")
    user = f"Known venue/zone names: {json.dumps(names)}\n\nReport: {text}"
    return system, user


def paraphrase_prompt(template: str, source_type: str, n: int):
    count = _safe_int(n, 20)
    system = ("You rewrite message templates for a transportation research simulation. Answer with JSON only.")
    user = (f"Rewrite this {source_type} message template in {count} different natural styles. Keep every placeholder "
            f"token exactly as written and unchanged: {', '.join(PLACEHOLDERS)}. Do not add numbers, times or "
            f"place names. Return {{\"variants\": [...]}} with {count} strings.\n\nTemplate: {template}")
    return system, user


def _loads_lenient(text: Any) -> Any:
    """Parse JSON from model output, tolerating dicts, lists, <think> blocks, and code fences."""
    if isinstance(text, (dict, list)):
        return text
    if text is None:
        return {}
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    if not cleaned:
        return {}
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def valid_variant(template: str, variant: str) -> bool:
    return all((ph in variant) == (ph in template) for ph in PLACEHOLDERS) and \
        all(variant.count(ph) == template.count(ph) for ph in PLACEHOLDERS)


def _unpack_batch_extract(out: Any, n: int) -> List[dict]:
    empty = {"event_type": None, "location_name": None, "end_time": None, "magnitude": None}
    results = [dict(empty) for _ in range(n)]
    items = out.get("items") if isinstance(out, dict) else (out if isinstance(out, list) else [])
    if not isinstance(items, list):
        return results
    for pos, entry in enumerate(items):
        if not isinstance(entry, dict):
            continue
        idx = entry.get("id", pos if len(items) == n else None)
        try:
            idx_int = int(idx)
        except (TypeError, ValueError):
            continue
        if 0 <= idx_int < n:
            results[idx_int] = {
                "event_type": entry.get("event_type"),
                "location_name": entry.get("location_name"),
                "end_time": entry.get("end_time"),
                "magnitude": entry.get("magnitude"),
            }
    return results


# ---------------------------------------------------------------- local open-weight model
class LocalModelBackend:
    def __init__(self, model: str = DEFAULT_LOCAL_MODEL, endpoint: str = "http://localhost:11434",
                 kind: str = "ollama", think: Optional[bool] = False, timeout: float = 180.0):
        assert kind in ("ollama", "vllm", "gemini"), kind
        self.model, self.endpoint, self.kind, self.think = model, endpoint.rstrip("/"), kind, think
        self.timeout = float(timeout) if timeout is not None else 180.0
        self.headers = {"Content-Type": "application/json"}
        self.call_count = self.error_count = 0     # requests sent / failed (logged per step by the controller)
        self.retry_count = 0                       # retries after a rate limit or busy server (429/5xx)
        self.log_path = None                       # set by the controller: every prompt and response as JSON lines
        if kind == "gemini":
            # Gemini's OpenAI-compatible endpoint; the key comes from GEMINI_API_KEY, never from a config.
            key = _os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("set GEMINI_API_KEY in the terminal before running (export GEMINI_API_KEY=...)")
            self.headers["Authorization"] = f"Bearer {key}"
            self.think = None

    RETRY_CODES = (429, 500, 502, 503, 504)   # rate limit or a busy server: wait and try again
    MAX_RETRIES = 5

    def _post(self, path: str, payload: dict) -> dict:
        self.call_count += 1
        for attempt in range(self.MAX_RETRIES + 1):
            req = urllib.request.Request(self.endpoint + path, data=json.dumps(payload).encode(),
                                         headers=self.headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    out = json.loads(resp.read().decode())
                self._log(payload, out, None)
                return out
            except urllib.error.HTTPError as e:
                body = e.read().decode()[:300]
                if e.code in self.RETRY_CODES and attempt < self.MAX_RETRIES:
                    self.retry_count += 1
                    self._log(payload, None, f"{e.code} (retry {attempt + 1}): {body}")
                    _time.sleep(self._wait(e, attempt))
                    continue
                self.error_count += 1
                self._log(payload, None, f"{e.code}: {body}")
                raise RuntimeError(f"{self.kind} server returned {e.code}: {body}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                reason = getattr(e, "reason", e)
                if attempt < self.MAX_RETRIES and self.kind == "gemini":
                    self.retry_count += 1
                    self._log(payload, None, f"{reason} (retry {attempt + 1})")
                    _time.sleep(self._wait(None, attempt))
                    continue
                self.error_count += 1
                self._log(payload, None, str(reason))
                raise RuntimeError(f"cannot reach {self.endpoint}: {reason}. Is the model server running?") from e

    @staticmethod
    def _wait(error, attempt: int) -> float:
        """Seconds to wait before a retry: the server's Retry-After if it gives one, else 2, 4, 8, 16, 32 s."""
        after = error.headers.get("Retry-After") if error is not None and error.headers else None
        try:
            return min(60.0, float(after)) if after else 2.0 * 2 ** attempt
        except ValueError:
            return 2.0 * 2 ** attempt

    def _log(self, payload: dict, response, error) -> None:
        """Append one JSON line per request with the prompt and the answer (or the error)."""
        if self.log_path is None:
            return
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"call": self.call_count, "backend": self.kind, "model": self.model,
                                "request": payload, "response": response, "error": error}) + "\n")

    def _chat(self, system: str, user: str, schema: Optional[dict] = None, max_tokens: int = 512, **_kw) -> str:
        norm_schema, norm_tokens = _normalize_call_args(schema, max_tokens, 512)
        messages = [{"role": "system", "content": str(system)}, {"role": "user", "content": str(user)}]
        if self.kind == "ollama":
            payload = {"model": self.model, "messages": messages, "stream": False,
                       "options": {"temperature": 0, "num_predict": norm_tokens}}
            if self.think is not None:
                payload["think"] = self.think            # Qwen3: thinking off for extraction
            if norm_schema:
                payload["format"] = norm_schema          # Ollama structured output
            return self._post("/api/chat", payload)["message"]["content"]
        payload = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": norm_tokens}
        if self.think is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.think}   # vLLM + Qwen3
        if norm_schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": norm_schema}}
        path = "/chat/completions" if self.kind == "gemini" else "/v1/chat/completions"
        return self._post(path, payload)["choices"][0]["message"]["content"]

    def _call(self, system: str, user: str, schema: Optional[dict] = None, max_tokens: int = 512, **kw):
        norm_schema, norm_tokens = _normalize_call_args(schema, max_tokens, 512)
        text = self._chat(system, user, schema=norm_schema, max_tokens=norm_tokens, **kw)
        return _loads_lenient(text) if norm_schema else re.sub(r"<think>.*?</think>", "", str(text), flags=re.S).strip()

    def write_report(self, event_desc: str, source_type: str, mention: Set[str], fields: Dict[str, str]) -> str:
        return re.sub(r"<think>.*?</think>", "", self._chat(*report_prompt(event_desc, source_type, mention, fields), max_tokens=200), flags=re.S).strip().strip('"')

    def extract(self, text: Union[str, List[str]], known_names: Optional[List[str]] = None) -> Union[dict, List[dict]]:
        if isinstance(text, (list, tuple)):
            if not text:
                return []
            out = _loads_lenient(
                self._chat(*extract_prompt(list(text), known_names), schema=BATCH_EXTRACT_SCHEMA, max_tokens=min(1600, 120 * len(text) + 64))
            )
            return _unpack_batch_extract(out, len(text))
        return _loads_lenient(self._chat(*extract_prompt(text, known_names), schema=EXTRACT_SCHEMA, max_tokens=200))

    def paraphrase(self, template: str, source_type: str, n: int = 20) -> List[str]:
        out = _loads_lenient(self._chat(*paraphrase_prompt(template, source_type, n), schema=PARAPHRASE_SCHEMA, max_tokens=2000))
        variants = out if isinstance(out, list) else (out.get("variants", []) if isinstance(out, dict) else [])
        return [v for v in variants if isinstance(v, str) and valid_variant(template, v)]

    def describe(self) -> str:
        return f"{self.kind}:{self.model} think={self.think} temperature=0"


# ---------------------------------------------------------------- Anthropic API
class ClaudeBackend:
    """Needs `pip install anthropic` (Python 3.10+) and ANTHROPIC_API_KEY or `ant auth login`.
    Refusal fallbacks are on (server-side "default"), so a declined request is re-run on a fallback model."""

    def __init__(self, model: str = DEFAULT_CLAUDE_MODEL, effort: str = "low"):
        import anthropic  # lazy: the rest of the system must import without the SDK
        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort

    def _call(self, system: str, user: str, schema: Optional[dict] = None, max_tokens: int = 1024, **_kw):
        norm_schema, norm_tokens = _normalize_call_args(schema, max_tokens, 1024)
        output_config: Dict[str, Any] = {"effort": self.effort}
        if norm_schema:
            output_config["format"] = {"type": "json_schema", "schema": norm_schema}
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=norm_tokens, system=str(system),
            messages=[{"role": "user", "content": str(user)}], output_config=output_config,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"request refused: {getattr(resp.stop_details, 'category', None)}")
        text = next(b.text for b in resp.content if b.type == "text")
        return _loads_lenient(text) if norm_schema else text.strip()

    def write_report(self, event_desc, source_type, mention, fields) -> str:
        return self._call(*report_prompt(event_desc, source_type, mention, fields), max_tokens=256)

    def extract(self, text: Union[str, List[str]], known_names: Optional[List[str]] = None) -> Union[dict, List[dict]]:
        if isinstance(text, (list, tuple)):
            if not text:
                return []
            out = self._call(
                *extract_prompt(list(text), known_names),
                schema=BATCH_EXTRACT_SCHEMA,
                max_tokens=min(1600, 120 * len(text) + 64),
            )
            return _unpack_batch_extract(out, len(text))
        return self._call(*extract_prompt(text, known_names), schema=EXTRACT_SCHEMA, max_tokens=256)

    def paraphrase(self, template, source_type, n=20) -> List[str]:
        out = self._call(*paraphrase_prompt(template, source_type, n), schema=PARAPHRASE_SCHEMA, max_tokens=4000)
        variants = out if isinstance(out, list) else (out.get("variants", []) if isinstance(out, dict) else [])
        return [v for v in variants if isinstance(v, str) and valid_variant(template, v)]

    def describe(self) -> str:
        return f"claude:{self.model} effort={self.effort}"


# ---------------------------------------------------------------- no model (pipeline dry run)
class DryRunBackend:
    """Stands in for a model so the dump -> extract -> score -> grid pipeline can be tested anywhere."""

    def __init__(self):
        from contracts import Zones
        from event_ingestor import MockExtractor
        self._mock = MockExtractor(Zones())
        self._zones = self._mock.zones

    def _call(self, system: str, user: str, schema: Optional[dict] = None, max_tokens: int = 256, **_kw):
        norm_schema, _ = _normalize_call_args(schema, max_tokens, 256)
        if not norm_schema:
            return "READY"
        props = norm_schema.get("properties") if isinstance(norm_schema, dict) else {}
        if isinstance(props, dict) and "items" in props:
            return {"items": []}
        out: Dict[str, Any] = {}
        if isinstance(props, dict):
            if "spam_score" in props:
                out["spam_score"] = 0.0
            if "is_injection" in props:
                out["is_injection"] = False
            if "contradiction" in props:
                out["contradiction"] = 0.0
            if "confidence" in props:
                out["confidence"] = 0.5
            for k in ("event_type", "location_name", "start_time", "end_time", "magnitude"):
                if k in props:
                    out[k] = None
        return out

    def write_report(self, event_desc, source_type, mention, fields) -> str:
        raise NotImplementedError("dry run cannot write free text; use the template or bank backend")

    def extract(self, text: Union[str, List[str]], known_names: Optional[List[str]] = None) -> Union[dict, List[dict]]:
        if isinstance(text, (list, tuple)):
            return [self.extract(t, known_names) for t in text]
        import pandas as pd
        from contracts import Report
        c = self._mock(Report(-1, str(text or ""), "twitter", "x", pd.Timestamp("2026-01-01")))
        return {"event_type": None,
                "location_name": self._zones.label(c.location) if c.location is not None else None,
                "end_time": c.end_time.strftime("%H:%M") if c.end_time is not None else None,
                "magnitude": c.magnitude}

    def paraphrase(self, template, source_type, n=20) -> List[str]:
        return [f"update: {template}", f"{template} (via {source_type})", f"fyi - {template}"][:_safe_int(n, 20)]

    def describe(self) -> str:
        return "dryrun (built-in parser, no model)"


GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def make_backend(kind: str, model: Optional[str] = None, endpoint: Optional[str] = None, **kw):
    if kind == "claude":
        return ClaudeBackend(model or DEFAULT_CLAUDE_MODEL, **kw)
    if kind in ("ollama", "vllm"):
        return LocalModelBackend(model or DEFAULT_LOCAL_MODEL, endpoint or
                                 ("http://localhost:11434" if kind == "ollama" else "http://localhost:8000"), kind=kind, **kw)
    if kind == "gemini":
        return LocalModelBackend(model or DEFAULT_GEMINI_MODEL, endpoint or GEMINI_ENDPOINT, kind="gemini", **kw)
    if kind == "dryrun":
        return DryRunBackend()
    raise ValueError(f"unknown backend {kind!r}; use ollama | vllm | claude | gemini | dryrun")


# ---------------------------------------------------------------- self-test with a fake local server
if __name__ == "__main__":
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class FakeServer(BaseHTTPRequestHandler):
        """Mimics Ollama /api/chat and an OpenAI-compatible /v1/chat/completions, answering with the dry-run extractor."""
        dry = DryRunBackend()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            user = body["messages"][-1]["content"]
            report = user.split("Report: ", 1)[1] if "Report: " in user else ""
            content = json.dumps(self.dry.extract(report, [])) if report else "<think>hmm</think>crowd of 1,500 at Madison Square Garden"
            if self.path == "/api/chat":
                out = {"message": {"role": "assistant", "content": content}}
            else:
                out = {"choices": [{"message": {"role": "assistant", "content": content}}]}
            data = json.dumps(out).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), FakeServer); port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for kind in ("ollama", "vllm"):
        be = LocalModelBackend("qwen3:8b", f"[http://127.0.0.1](http://127.0.0.1):{port}", kind=kind)
        out = be.extract("concert at Madison Square Garden wraps up around 7:30 PM, crowd of 15,000", ["Madison Square Garden"])
        assert out == {"event_type": None, "location_name": "Madison Square Garden", "end_time": "19:30", "magnitude": 15000}, out
        txt = be.write_report("concert", "twitter", {"location"}, {"venue": "MSG", "time": "7:30 PM", "mag": "1,500", "type": "concert"})
        assert "<think>" not in txt and "Madison" in txt
        print(f"{kind:7s} backend: request/response shapes ok ->", out)
    srv.shutdown()
    assert valid_variant("crowd of {mag} at {venue}", "wow {mag} people at {venue} tonight")
    assert not valid_variant("crowd of {mag} at {venue}", "wow people at {venue} tonight")
    print("paraphrase placeholder validation ok")
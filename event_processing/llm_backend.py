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
  DryRunBackend      no model at all: regex extraction + trivial paraphrases, for testing the pipeline

Choose with make_backend("ollama" | "vllm" | "claude" | "dryrun", model=..., endpoint=...).
Every call is deterministic (temperature 0) and the extraction output is constrained to a JSON schema.
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
import json
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Set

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
PARAPHRASE_SCHEMA = {
    "type": "object",
    "properties": {"variants": {"type": "array", "items": {"type": "string"}}},
    "required": ["variants"],
    "additionalProperties": False,
}
STYLE = {"twitter": "a casual tweet under 200 characters", "news": "one or two sentences of a local news brief",
         "feed": "one terse line from an automated venue feed", "trusted": "one line from an official venue statement"}


# ---------------------------------------------------------------- shared prompts
def report_prompt(event_desc: str, source_type: str, mention: Set[str], fields: Dict[str, str]):
    system = ("You write short synthetic social/news text for a transportation research simulation. "
              "Output only the text, no quotes or commentary.")
    user = (f"Event: {event_desc}.\nWrite {STYLE[source_type]} about it. It must state these attributes exactly "
            f"as given: {', '.join(sorted(mention))}. Use the venue name '{fields['venue']}', the time '{fields['time']}' "
            f"and the attendance '{fields['mag']}' verbatim where mentioned. Do not mention the other attributes.")
    return system, user


def extract_prompt(text: str, known_names: List[str]):
    system = ("Extract event attributes from a short report. Return location_name only as one of the known "
              "names (exact spelling) or null. end_time is the time the event ENDS in 24-hour HH:MM. "
              "Never guess values that are not in the text. Answer with JSON only.")
    user = f"Known venue/zone names: {json.dumps(known_names)}\n\nReport: {text}"
    return system, user


def paraphrase_prompt(template: str, source_type: str, n: int):
    system = ("You rewrite message templates for a transportation research simulation. Answer with JSON only.")
    user = (f"Rewrite this {source_type} message template in {n} different natural styles. Keep every placeholder "
            f"token exactly as written and unchanged: {', '.join(PLACEHOLDERS)}. Do not add numbers, times or "
            f"place names. Return {{\"variants\": [...]}} with {n} strings.\n\nTemplate: {template}")
    return system, user


def _loads_lenient(text: str) -> dict:
    """Parse JSON from model output, tolerating <think> blocks and code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def valid_variant(template: str, variant: str) -> bool:
    return all((ph in variant) == (ph in template) for ph in PLACEHOLDERS) and \
        all(variant.count(ph) == template.count(ph) for ph in PLACEHOLDERS)


# ---------------------------------------------------------------- local open-weight model
class LocalModelBackend:
    def __init__(self, model: str = DEFAULT_LOCAL_MODEL, endpoint: str = "http://localhost:11434",
                 kind: str = "ollama", think: Optional[bool] = False, timeout: float = 180.0):
        assert kind in ("ollama", "vllm"), kind
        self.model, self.endpoint, self.kind, self.think, self.timeout = model, endpoint.rstrip("/"), kind, think, timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.endpoint + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{self.kind} server returned {e.code}: {e.read().decode()[:300]}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"cannot reach {self.endpoint}: {e.reason}. Is the model server running?") from e

    def _chat(self, system: str, user: str, schema: Optional[dict] = None, max_tokens: int = 512) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.kind == "ollama":
            payload = {"model": self.model, "messages": messages, "stream": False,
                       "options": {"temperature": 0, "num_predict": max_tokens}}
            if self.think is not None:
                payload["think"] = self.think            # Qwen3: thinking off for extraction
            if schema:
                payload["format"] = schema               # Ollama structured output
            return self._post("/api/chat", payload)["message"]["content"]
        payload = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if self.think is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.think}   # vLLM + Qwen3
        if schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
        return self._post("/v1/chat/completions", payload)["choices"][0]["message"]["content"]

    def write_report(self, event_desc: str, source_type: str, mention: Set[str], fields: Dict[str, str]) -> str:
        return re.sub(r"<think>.*?</think>", "", self._chat(*report_prompt(event_desc, source_type, mention, fields), max_tokens=200), flags=re.S).strip().strip('"')

    def extract(self, text: str, known_names: List[str]) -> dict:
        return _loads_lenient(self._chat(*extract_prompt(text, known_names), schema=EXTRACT_SCHEMA, max_tokens=200))

    def paraphrase(self, template: str, source_type: str, n: int = 20) -> List[str]:
        out = _loads_lenient(self._chat(*paraphrase_prompt(template, source_type, n), schema=PARAPHRASE_SCHEMA, max_tokens=2000))
        return [v for v in out.get("variants", []) if isinstance(v, str) and valid_variant(template, v)]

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

    def _call(self, system: str, user: str, schema: Optional[dict] = None, max_tokens: int = 1024):
        output_config = {"effort": self.effort}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}], output_config=output_config,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"request refused: {getattr(resp.stop_details, 'category', None)}")
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text) if schema else text.strip()

    def write_report(self, event_desc, source_type, mention, fields) -> str:
        return self._call(*report_prompt(event_desc, source_type, mention, fields), max_tokens=256)

    def extract(self, text, known_names) -> dict:
        return self._call(*extract_prompt(text, known_names), schema=EXTRACT_SCHEMA, max_tokens=256)

    def paraphrase(self, template, source_type, n=20) -> List[str]:
        out = self._call(*paraphrase_prompt(template, source_type, n), schema=PARAPHRASE_SCHEMA, max_tokens=4000)
        return [v for v in out["variants"] if valid_variant(template, v)]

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

    def write_report(self, event_desc, source_type, mention, fields) -> str:
        raise NotImplementedError("dry run cannot write free text; use the template or bank backend")

    def extract(self, text, known_names) -> dict:
        import pandas as pd
        from contracts import Report
        c = self._mock(Report(-1, text, "twitter", "x", pd.Timestamp("2026-01-01")))
        return {"event_type": None,
                "location_name": self._zones.label(c.location) if c.location is not None else None,
                "end_time": c.end_time.strftime("%H:%M") if c.end_time is not None else None,
                "magnitude": c.magnitude}

    def paraphrase(self, template, source_type, n=20) -> List[str]:
        return [f"update: {template}", f"{template} (via {source_type})", f"fyi - {template}"][:n]

    def describe(self) -> str:
        return "dryrun (regex, no model)"


def make_backend(kind: str, model: Optional[str] = None, endpoint: Optional[str] = None, **kw):
    if kind == "claude":
        return ClaudeBackend(model or DEFAULT_CLAUDE_MODEL, **kw)
    if kind in ("ollama", "vllm"):
        return LocalModelBackend(model or DEFAULT_LOCAL_MODEL, endpoint or
                                 ("http://localhost:11434" if kind == "ollama" else "http://localhost:8000"), kind=kind, **kw)
    if kind == "dryrun":
        return DryRunBackend()
    raise ValueError(f"unknown backend {kind!r}; use ollama | vllm | claude | dryrun")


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
        be = LocalModelBackend("qwen3:8b", f"http://127.0.0.1:{port}", kind=kind)
        out = be.extract("concert at Madison Square Garden wraps up around 7:30 PM, crowd of 15,000", ["Madison Square Garden"])
        assert out == {"event_type": None, "location_name": "Madison Square Garden", "end_time": "19:30", "magnitude": 15000}, out
        txt = be.write_report("concert", "twitter", {"location"}, {"venue": "MSG", "time": "7:30 PM", "mag": "1,500", "type": "concert"})
        assert "<think>" not in txt and "Madison" in txt
        print(f"{kind:7s} backend: request/response shapes ok ->", out)
    srv.shutdown()
    assert valid_variant("crowd of {mag} at {venue}", "wow {mag} people at {venue} tonight")
    assert not valid_variant("crowd of {mag} at {venue}", "wow people at {venue} tonight")
    print("paraphrase placeholder validation ok")

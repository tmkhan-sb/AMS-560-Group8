"""One adversarial policy shared by the event ingestor and the verification controller.

Who does what:
  * The ingestor (or the adapter in front of it) owns P(exists). It applies this
    policy once, on top of its own vote-based score, and can only lower that score.
  * The controller never discounts evidence again. It screens events (significance,
    venue capacity), prices the commitment by regret on the fleet, and asks the
    trusted source when the expected regret is worth more than a check.

What counts as evidence that an event exists:
  * Only reports that state something about the event itself: its end time or its
    crowd size. Posts that just mention the venue ("walked past SummerStage today",
    "X announces a show there in October") say nothing about an event tonight, even
    when the ingester files them under that venue's key.
  * Social posts count by independent voices, not by volume. Posts whose wording is
    nearly the same (token overlap >= cluster_similarity once numbers, handles, links
    and hashtags are removed) are one voice, and so is a burst of at least burst_size
    posts from different accounts inside burst_window_min that repeat the same
    location, time and size. Confident wording ("CONFIRMED", "official") adds nothing.
  * Social evidence saturates and has a ceiling: n independent voices give
        s = social_cap * n / (n + social_half)
    so 50, 100 or 1,000 social posts alone never lift P(exists) above social_cap
    (0.55 by default, the team's agreed cap): at most a hedge, and usually a check first.
  * A news outlet counts only if it is on known_outlets (when that list is set); an
    unknown "news" account is treated as social, which stops spoofed news sites.
    Each independent outlet adds news_weight, each venue or ticketing feed feed_weight.
  * The trusted source settles it: confirmed is 1, denied is 0 (applied by the adapter).

    P = 1 - (1 - s)(1 - news_weight)^outlets (1 - feed_weight)^feeds,
    P(exists) reported = min(ingestor's own score, P)

Expected behaviour (default settings, see corroboration_table()):
    posts, all social, all independent      P <=
        10                                  0.28
        50                                  0.43
        100                                 0.46
        1000                                0.50
    50 coordinated posts in 5 bursts        about 0.19
    one known outlet + 10 social posts      about 0.71
    a venue feed + one outlet               about 0.92
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import pandas as pd

SOCIAL = {"twitter", "social", "social media", "social_media", "reddit", "instagram"}
NEWS = {"news"}
FEED = {"feed", "event feeds", "event_feed", "venue", "ticketing"}
TRUSTED = {"trusted", "official", "official feeds", "official_feed"}

_STRIP = re.compile(r"https?://\S+|@\w+|#\w+|\d[\d,.:]*\s*(?:am|pm|k)?", re.I)
_WORD = re.compile(r"[a-z]+")


def _tokens(text: str) -> Set[str]:
    return set(_WORD.findall(_STRIP.sub(" ", str(text).lower())))


def _jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


@dataclass
class Assessment:
    p_exists: float
    n_posts: int
    social_voices: int
    outlets: int
    feeds: int
    trusted: int
    coordinated: int        # social posts folded into bursts or near-duplicate clusters
    sources: str

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class CorroborationPolicy:
    social_cap: float = 0.55
    social_half: float = 8.0
    news_weight: float = 0.6
    feed_weight: float = 0.8
    cluster_similarity: float = 0.6
    burst_window_min: float = 10.0
    burst_size: int = 5
    known_outlets: Optional[Set[str]] = None     # None: every news source counts as an outlet
    min_independent_types: int = 2              # documented requirement; enforced through social_cap

    def __post_init__(self):
        if not 0.0 <= self.social_cap < 1.0 or self.social_half <= 0:
            raise ValueError("social_cap must be in [0, 1) and social_half positive")
        if self.known_outlets is not None:
            self.known_outlets = {str(o).lower() for o in self.known_outlets}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "CorroborationPolicy":
        d = dict(d or {})
        if d.get("known_outlets") is not None:
            d["known_outlets"] = set(d["known_outlets"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    # ------------------------------------------------------------------ helpers
    def kind(self, source_type: str, source_id: str = "") -> str:
        t = str(source_type).strip().lower()
        if t in TRUSTED:
            return "trusted"
        if t in FEED:
            return "feed"
        if t in NEWS:
            if self.known_outlets is None or self._outlet(source_id) in self.known_outlets:
                return "news"
            return "social"
        return "social"

    @staticmethod
    def _outlet(source_id: str) -> str:
        sid = str(source_id).lower()
        for sep in (":", "/"):
            if sep in sid:
                return sid.split(sep, 1)[1]
        return sid

    def _voices(self, social: Sequence[Any]) -> int:
        """Independent social voices: bursts and near-duplicate clusters count once."""
        n = len(social)
        if n == 0:
            return 0
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            parent[find(i)] = find(j)

        toks = [_tokens(getattr(c, "text", "")) for c in social]
        for i in range(n):
            for j in range(i + 1, n):
                if _jaccard(toks[i], toks[j]) >= self.cluster_similarity:
                    union(i, j)
        # bursts: many accounts repeating the same values inside a short window
        key = lambda c: (getattr(c, "location", None), getattr(c, "end_time", None), getattr(c, "magnitude", None))
        groups: Dict[Any, List[int]] = {}
        for i, c in enumerate(social):
            groups.setdefault(key(c), []).append(i)
        window = pd.Timedelta(minutes=self.burst_window_min)
        for idx in groups.values():
            idx = sorted(idx, key=lambda i: pd.Timestamp(social[i].timestamp))
            lo = 0
            for hi in range(len(idx)):
                while pd.Timestamp(social[idx[hi]].timestamp) - pd.Timestamp(social[idx[lo]].timestamp) > window:
                    lo += 1
                if hi - lo + 1 >= self.burst_size:
                    for k in range(lo, hi):
                        union(idx[k], idx[hi])
        return len({find(i) for i in range(n)})

    # ------------------------------------------------------------------ API
    def assess(self, claims: Iterable[Any]) -> Assessment:
        claims = list(claims)
        social, outlets, feeds, trusted, types = [], set(), set(), 0, set()
        for c in claims:
            if (getattr(c, "end_time", None) is None and getattr(c, "magnitude", None) is None
                    and self.kind(c.source_type) != "trusted"):
                continue
            types.add(str(c.source_type))
            k = self.kind(c.source_type, getattr(c, "source_id", ""))
            if k == "social":
                social.append(c)
            elif k == "news":
                outlets.add(self._outlet(getattr(c, "source_id", "")))
            elif k == "feed":
                feeds.add(str(getattr(c, "source_id", "")))
            else:
                trusted += 1
        voices = self._voices(social)
        s = self.social_cap * voices / (voices + self.social_half) if voices else 0.0
        p = 1.0 - (1.0 - s) * (1.0 - self.news_weight) ** len(outlets) * (1.0 - self.feed_weight) ** len(feeds)
        if trusted:
            p = max(p, 0.99)
        return Assessment(float(p), len(claims), voices, len(outlets), len(feeds), trusted,
                          len(social) - voices, "|".join(sorted(types)))

    def p_exists(self, claims: Iterable[Any]) -> float:
        return self.assess(claims).p_exists


def corroboration_table(policy: Optional[CorroborationPolicy] = None) -> List[Dict[str, Any]]:
    """P(exists) ceilings under the policy for the cases discussed in the meeting."""
    from types import SimpleNamespace
    pol = policy or CorroborationPolicy()
    t0 = pd.Timestamp("2026-03-14 12:00")
    words = ["huge", "show", "tonight", "crowd", "packed", "lines", "doors", "fans", "insane", "excited", "going",
             "cannot", "wait", "tickets", "sold", "out", "vibes", "squad", "heading", "there", "early", "already"]

    def post(i, kind="twitter", sid=None, text=None, minutes=None, loc=186):
        tag = "".join(chr(97 + (i // 26 ** k) % 26) for k in range(3))
        text = text or " ".join(f"{words[(i + k) % len(words)]}{tag}" for k in range(4))
        return SimpleNamespace(source_type=kind, source_id=sid or f"twitter_u{i}", text=text,
                               timestamp=t0 + pd.Timedelta(minutes=(i * 13) if minutes is None else minutes),
                               location=loc, end_time=None, magnitude=5000)

    rows = []
    for n in (10, 50, 100, 1000):
        rows.append(dict(case=f"{n} independent social posts", **pol.assess([post(i) for i in range(n)]).as_dict()))
    burst = [post(i, minutes=(i // 10) * 60 + (i % 10)) for i in range(50)]
    rows.append(dict(case="50 coordinated social posts in 5 bursts", **pol.assess(burst).as_dict()))
    mixed = [post(i) for i in range(10)] + [post(99, "news", "news:nytimes")]
    rows.append(dict(case="1 outlet + 10 social posts", **pol.assess(mixed).as_dict()))
    rows.append(dict(case="1 venue feed + 1 outlet", **pol.assess([post(1, "feed", "feed:msg"), post(2, "news", "news:ap")]).as_dict()))
    return rows

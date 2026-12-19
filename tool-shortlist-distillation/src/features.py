"""Feature extraction for (decision point, candidate tool) pairs.

Inputs that are available at inference time only:
  * the instruction text,
  * the prefix of tools already executed in this episode,
  * the fact kinds established by those executions (from the simulator),
  * statistics computed from *training* trajectories.

The extractor never receives the gold sequence, future steps, or the
expected final state. ``exclude_family`` is used only when building training
rows: neighbour/transition statistics of the task's own template family are
masked so training features look like test features (where the family is
unseen).
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .environment import CATALOG, DOMAINS, TOOLS, norm_text
from .schemas import ToolSpec

START = "<START>"

CAT_FEATURES = ["task_domain", "tool_domain", "prev_tool", "prev2_tools", "tool_category"]
NUM_FEATURES = [
    "e5_cos", "e5_rank", "bm25", "bm25_norm", "bm25_rank", "domain_match", "tool_domain_score",
    "step", "tool_used_before", "tool_use_count", "trans_prob", "trans_count",
    "arg_hint_frac", "n_required_args", "precond_ok", "n_preconds", "desc_len", "task_len",
    "is_write", "knn_usage_rate", "knn_next_rate",
]
FEATURES = NUM_FEATURES + CAT_FEATURES
# Names that must never become features (checked in tests).
FORBIDDEN_FEATURE_TOKENS = ("gold", "expected", "future", "next_gold", "label", "final_state")


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Lower-case, ASCII-fold, split, crude Turkish stemming (5-char prefix)."""
    toks = re.findall(r"[a-z0-9]+", norm_text(text).replace("_", " "))
    return [t[:5] for t in toks if len(t) > 1]


def tool_document(t: ToolSpec) -> str:
    return f"{t.name.replace('_', ' ')}. {t.description} Arguments: {' '.join(t.args_schema['properties'])}"


# ---------------------------------------------------------------------------
# Embedders
# ---------------------------------------------------------------------------

class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], kind: str) -> np.ndarray: ...


class E5Embedder:
    """intfloat/multilingual-e5-small on CPU (query:/passage: prefixes)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = "query: " if kind == "query" else "passage: "
        return np.asarray(self.model.encode([prefix + t for t in texts], batch_size=32,
                                            normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)


class HashEmbedder:
    """Deterministic bag-of-token hashing embedder. Used only in unit tests."""

    name = "hash-embedder"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


# ---------------------------------------------------------------------------
# Argument hints
# ---------------------------------------------------------------------------

_CITY_RE = re.compile(r"\b(istanbul|ankara|izmir|antalya|bursa|trabzon|eskisehir|konya)\b")
_HINTS: dict[str, re.Pattern | None] = {
    "email": re.compile(r"\S+@\S+"), "to": re.compile(r"\S+@\S+"), "new_email": re.compile(r"\S+@\S+"),
    "customer_id": re.compile(r"\S+@\S+"),
    "order_id": re.compile(r"\b\d{4}\b"), "booking_id": re.compile(r"\br\d{5}\b"),
    "date": re.compile(r"\d{4}-\d{2}-\d{2}"), "time": re.compile(r"\d{1,2}:\d{2}"),
    "city": _CITY_RE, "origin": _CITY_RE, "destination": _CITY_RE,
    "expression": re.compile(r"\d+\s*[*+\-/x]\s*\d+"),
    "from_currency": re.compile(r"\b(usd|eur|gbp|try|tl)\b"), "to_currency": re.compile(r"\b(usd|eur|gbp|try|tl)\b"),
    "from_unit": re.compile(r"\b(km|mile|kg|lb|m|ft|l|gal)\b"), "to_unit": re.compile(r"\b(km|mile|kg|lb|m|ft|l|gal)\b"),
    "path": re.compile(r"\w+\.\w{2,4}\b|'"), "dest_folder": re.compile(r"'|klasor"),
    "query": re.compile(r"'"), "title": re.compile(r"'"), "name": re.compile(r"'"),
    "subject": re.compile(r"'"), "tag": re.compile(r"'"), "address": re.compile(r"'"),
    "product_id": re.compile(r"'"),
    "quantity": re.compile(r"\d"), "points": re.compile(r"\d"), "level": re.compile(r"\d"),
    "days": re.compile(r"\d"), "amount": re.compile(r"\d"), "value": re.compile(r"\d"),
    "percent": re.compile(r"\d|yuzde|%"), "nights": re.compile(r"\d"),
    "body": None, "content": None,  # free text: always producible
    # ids that can only come from earlier observations
    "email_id": re.compile(r"(?!)"), "event_id": re.compile(r"(?!)"), "note_id": re.compile(r"(?!)"),
    "song_id": re.compile(r"(?!)"), "playlist_id": re.compile(r"(?!)"), "flight_id": re.compile(r"(?!)"),
    "hotel_id": re.compile(r"(?!)"),
}


def arg_hint_frac(tool: ToolSpec, text_norm: str) -> float:
    if not tool.required_args:
        return 1.0
    hits = 0
    for a in tool.required_args:
        pat = _HINTS.get(a)
        if pat is None or pat.search(text_norm):
            hits += 1
    return hits / len(tool.required_args)


# ---------------------------------------------------------------------------
# Training statistics
# ---------------------------------------------------------------------------

@dataclass
class Trajectory:
    task_id: str
    family: str
    instruction: str
    tools: list[str]


@dataclass
class TrainStats:
    trajectories: list[Trajectory]
    emb: np.ndarray  # (n_train, d) instruction embeddings
    trans: Counter = field(default_factory=Counter)  # (prev, tool) -> count over all
    trans_by_fam: dict = field(default_factory=dict)  # fam -> Counter
    prev_tot: Counter = field(default_factory=Counter)
    prev_tot_by_fam: dict = field(default_factory=dict)

    @classmethod
    def build(cls, trajs: list[Trajectory], embedder: Embedder) -> "TrainStats":
        emb = (embedder.encode([t.instruction for t in trajs], "query") if trajs
               else np.zeros((0, 1), dtype=np.float32))
        st = cls(trajectories=trajs, emb=emb)
        for t in trajs:
            fam_c = st.trans_by_fam.setdefault(t.family, Counter())
            fam_p = st.prev_tot_by_fam.setdefault(t.family, Counter())
            prev = START
            for tool in t.tools:
                st.trans[(prev, tool)] += 1
                st.prev_tot[prev] += 1
                fam_c[(prev, tool)] += 1
                fam_p[prev] += 1
                prev = tool
        return st

    def transition(self, prev: str, tool: str, exclude_family: Optional[str]) -> tuple[float, int]:
        c = self.trans[(prev, tool)]
        tot = self.prev_tot[prev]
        if exclude_family and exclude_family in self.trans_by_fam:
            c -= self.trans_by_fam[exclude_family][(prev, tool)]
            tot -= self.prev_tot_by_fam[exclude_family][prev]
        n_tools = len(CATALOG)
        return (c + 0.1) / (tot + 0.1 * n_tools), c


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

@dataclass
class TaskContext:
    text_norm: str
    q_emb: np.ndarray
    cos: np.ndarray        # per tool (catalog order)
    cos_rank: np.ndarray
    bm25: np.ndarray
    bm25_rank: np.ndarray
    domain_scores: dict[str, float]
    task_domain: str


class FeatureExtractor:
    def __init__(self, embedder: Embedder, stats: Optional[TrainStats] = None, knn_k: int = 10):
        self.embedder = embedder
        self.stats = stats
        self.knn_k = knn_k
        self.tools = CATALOG
        self.names = [t.name for t in CATALOG]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.tool_emb = embedder.encode([tool_document(t) for t in CATALOG], "passage")
        self.bm25 = BM25Okapi([tokenize(tool_document(t)) for t in CATALOG])
        self._ctx_cache: dict[str, TaskContext] = {}
        self._knn_cache: dict[tuple[str, Optional[str]], list[int]] = {}

    # -- per-task context (cacheable: depends only on the instruction) --------
    def task_context(self, instruction: str) -> TaskContext:
        if instruction in self._ctx_cache:
            return self._ctx_cache[instruction]
        q = self.embedder.encode([instruction], "query")[0]
        cos = self.tool_emb @ q
        bm = np.asarray(self.bm25.get_scores(tokenize(instruction)), dtype=np.float64)
        dom_scores = {d: float(max(cos[i] for i, t in enumerate(self.tools) if t.domain == d)) for d in DOMAINS}
        ctx = TaskContext(
            text_norm=norm_text(instruction), q_emb=q, cos=cos,
            cos_rank=(-cos).argsort().argsort() + 1, bm25=bm,
            bm25_rank=(-bm).argsort(kind="stable").argsort() + 1,
            domain_scores=dom_scores, task_domain=max(dom_scores, key=dom_scores.get))
        self._ctx_cache[instruction] = ctx
        return ctx

    def _neighbours(self, instruction: str, ctx: TaskContext, exclude_family: Optional[str]) -> list[int]:
        key = (instruction, exclude_family)
        if key in self._knn_cache:
            return self._knn_cache[key]
        st = self.stats
        if st is None or not st.trajectories:
            return []
        sims = st.emb @ ctx.q_emb
        order = np.argsort(-sims, kind="stable")
        out = [int(i) for i in order
               if not (exclude_family and st.trajectories[i].family == exclude_family)
               and st.trajectories[i].instruction != instruction][: self.knn_k]
        self._knn_cache[key] = out
        return out

    # -- rows -------------------------------------------------------------------
    def rows(self, instruction: str, prefix: list[str], fact_kinds: Iterable[str],
             candidates: Optional[list[str]] = None, exclude_family: Optional[str] = None) -> list[dict]:
        ctx = self.task_context(instruction)
        kinds = set(fact_kinds)
        cands = candidates if candidates is not None else self.names
        prev = prefix[-1] if prefix else START
        prev2 = "|".join(([START] * 2 + prefix)[-2:])
        used = Counter(prefix)
        bm_max = float(ctx.bm25.max()) or 1.0
        neigh = self._neighbours(instruction, ctx, exclude_family)
        st = self.stats
        n_neigh = max(len(neigh), 1)
        neigh_sets = [set(st.trajectories[i].tools) for i in neigh] if neigh else []
        neigh_pairs = ([set(zip([START] + st.trajectories[i].tools, st.trajectories[i].tools)) for i in neigh]
                       if neigh else [])
        out = []
        for name in cands:
            i = self.index[name]
            t = self.tools[i]
            tp, tc = st.transition(prev, name, exclude_family) if st else (0.0, 0)
            out.append({
                "tool": name,
                "e5_cos": float(ctx.cos[i]), "e5_rank": int(ctx.cos_rank[i]),
                "bm25": float(ctx.bm25[i]), "bm25_norm": float(ctx.bm25[i]) / bm_max,
                "bm25_rank": int(ctx.bm25_rank[i]),
                "domain_match": int(t.domain == ctx.task_domain),
                "tool_domain_score": ctx.domain_scores[t.domain],
                "step": len(prefix), "tool_used_before": int(used[name] > 0), "tool_use_count": used[name],
                "trans_prob": float(tp), "trans_count": int(tc),
                "arg_hint_frac": arg_hint_frac(t, ctx.text_norm), "n_required_args": len(t.required_args),
                "precond_ok": int(all(k in kinds for k in t.preconditions)), "n_preconds": len(t.preconditions),
                "desc_len": len(t.description), "task_len": len(instruction),
                "is_write": int(t.kind == "write"),
                "knn_usage_rate": sum(name in s for s in neigh_sets) / n_neigh,
                "knn_next_rate": sum((prev, name) in p for p in neigh_pairs) / n_neigh,
                "task_domain": ctx.task_domain, "tool_domain": t.domain,
                "prev_tool": prev, "prev2_tools": prev2, "tool_category": f"{t.domain}:{t.kind}",
            })
        return out

    # -- non-learned rankers -------------------------------------------------
    def rank_bm25(self, instruction: str) -> list[str]:
        ctx = self.task_context(instruction)
        return [self.names[i] for i in np.argsort(-ctx.bm25, kind="stable")]

    def rank_e5(self, instruction: str) -> list[str]:
        ctx = self.task_context(instruction)
        return [self.names[i] for i in np.argsort(-ctx.cos, kind="stable")]


def sample_candidates(fx: FeatureExtractor, instruction: str, positive: str, seed: int,
                      n_sim: int = 8, n_bm: int = 5, n_rand: int = 8) -> list[str]:
    """Positive + hard negatives (same domain, most similar e5/BM25) + random negatives."""
    ctx = fx.task_context(instruction)
    pos_dom = TOOLS[positive].domain
    cands = {positive}
    cands |= {t.name for t in CATALOG if t.domain in (pos_dom, ctx.task_domain)}
    cands |= set(fx.rank_e5(instruction)[:n_sim])
    cands |= set(fx.rank_bm25(instruction)[:n_bm])
    rest = sorted(set(fx.names) - cands)
    rng = random.Random(seed)
    cands |= set(rng.sample(rest, min(n_rand, len(rest))))
    return sorted(cands)


def normalized_entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    s = p.sum()
    if s <= 0 or len(p) < 2:
        return 0.0
    q = p / s
    q = q[q > 0]
    return float(-(q * np.log(q)).sum() / math.log(len(p)))

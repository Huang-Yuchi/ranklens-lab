"""Reference retrieval, score-independent fusion and fixed-candidate reranking."""

from __future__ import annotations

import heapq
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from numbers import Real
from time import perf_counter

from .data import identifier, validate_runs

Vectors = Mapping[str, Sequence[float]]
Scorer = Callable[[list[tuple[str, str]]], Sequence[float]]
Row = dict
METHODS = ("bm25", "tfidf", "rrf", "dense", "hybrid")

_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f"
_TOKENS = re.compile(rf"([{_HAN}]+)|([^\W_{_HAN}]+)")


def tokenize(text: str) -> list[str]:
    """Extract case-folded words and overlapping Han unigrams and bigrams."""
    tokens = []
    for han, word in _TOKENS.findall(unicodedata.normalize("NFKC", text).casefold()):
        if word:
            tokens.append(word)
        else:
            tokens.extend(han)
            tokens.extend(han[i : i + 2] for i in range(len(han) - 1))
    return tokens


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _texts(items: Mapping[str, str], name: str) -> None:
    if not isinstance(items, Mapping) or not items:
        raise ValueError(f"{name} must be a nonempty ID to text mapping")
    for key, text in items.items():
        identifier(key, f"{name} id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Expected nonempty text in {name} for ID {key!r}")


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _top(scores: Mapping[str, float], depth: int) -> list[str]:
    return heapq.nsmallest(depth, scores, key=lambda doc_id: (-scores[doc_id], doc_id))


class _Sparse:
    """One inverted index for BM25 and cosine TF-IDF."""

    def __init__(self, corpus: Mapping[str, str], *, tfidf: bool):
        self.postings = defaultdict(list)
        self.lengths = {}
        for doc_id, text in corpus.items():
            tokens = tokenize(text)
            self.lengths[doc_id] = len(tokens)
            for term, count in Counter(tokens).items():
                self.postings[term].append((doc_id, count))
        n = len(corpus)
        self.avg_len = sum(self.lengths.values()) / n
        self.bm_idf = {
            term: math.log((n + 1) / (len(hits) + 0.5)) for term, hits in self.postings.items()
        }
        if tfidf:
            self.tf_idf = {
                term: 1 + math.log((n + 1) / (len(hits) + 1))
                for term, hits in self.postings.items()
            }
            squared = defaultdict(float)
            for term, hits in self.postings.items():
                for doc_id, count in hits:
                    squared[doc_id] += self._weight(term, count) ** 2
            self.norm = {key: math.sqrt(val) for key, val in squared.items()}

    def _weight(self, term: str, count: int) -> float:
        return (1 + math.log(count)) * self.tf_idf[term]

    def bm25(self, terms: Counter) -> dict[str, float]:
        scores = defaultdict(float)
        for term in terms:
            for doc_id, count in self.postings.get(term, ()):
                penalty = 1.2 * (0.25 + 0.75 * self.lengths[doc_id] / self.avg_len)
                scores[doc_id] += self.bm_idf[term] * (2.2 * count) / (count + penalty)
        return scores

    def tfidf(self, terms: Counter) -> dict[str, float]:
        weights = {t: self._weight(t, n) for t, n in terms.items() if t in self.postings}
        norm = math.sqrt(sum(v * v for v in weights.values()))
        scores = defaultdict(float)
        for term, weight in weights.items():
            for doc_id, count in self.postings[term]:
                scores[doc_id] += weight * self._weight(term, count)
        return {key: score / (norm * self.norm[key]) for key, score in scores.items()}


def _unit(vector: Sequence[float], key: str) -> list[float]:
    if not isinstance(vector, Iterable) or isinstance(vector, (str, bytes, Mapping)):
        raise ValueError(f"Expected a numeric vector for {key!r}")
    values = [_number(x, f"Coordinate in vector {key!r}") for x in vector]
    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ValueError(f"Expected a nonzero, finite norm for vector {key!r}")
    return [x / norm for x in values]


def _vector_index(
    corpus: Mapping[str, str],
    queries: Mapping[str, str],
    doc_vectors: Vectors,
    query_vectors: Vectors,
) -> Callable[[str], dict[str, float]]:
    for data, vectors in ((corpus, doc_vectors), (queries, query_vectors)):
        if not isinstance(vectors, Mapping) or data.keys() != vectors.keys():
            raise ValueError("Vector IDs must match the corpus and queries exactly")
    docs = {key: _unit(vec, key) for key, vec in doc_vectors.items()}
    prompts = {key: _unit(vec, key) for key, vec in query_vectors.items()}
    if len({len(vec) for group in (docs, prompts) for vec in group.values()}) != 1:
        raise ValueError("Document and query vectors must have the same dimension")

    def score(qid: str) -> dict[str, float]:
        vector = prompts[qid]
        return {
            doc: math.fsum(a * b for a, b in zip(vector, vec, strict=True))
            for doc, vec in docs.items()
        }

    return score


def _model_index(
    corpus: Mapping[str, str], queries: Mapping[str, str], model: str, device: str, batch_size: int
) -> Callable[[str], dict[str, float]]:
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Model-backed retrieval needs sentence-transformers. Install the dense extra "
            "or supply precomputed vectors."
        ) from exc

    encoder = SentenceTransformer(model, device=device, trust_remote_code=False)

    def embed(texts: list[str], task: str):
        encode = getattr(encoder, f"encode_{task}", encoder.encode)
        matrix = np.asarray(
            encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False),
            dtype=np.float32,
        )
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise ValueError(f"Unexpected {task} embedding shape {matrix.shape}")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError(f"Invalid {task} embedding norm")
        return matrix / norms

    documents = embed(list(corpus.values()), "document")

    def score(qid: str) -> dict[str, float]:
        query = embed([queries[qid]], "query")[0]
        return dict(zip(corpus, (documents @ query).tolist(), strict=True))

    return score


def _rrf(rankings: Iterable[list[str]], rrf_k: int) -> dict[str, float]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
    return scores


def _ranked(qid: str, scores: Mapping[str, float], depth: int) -> Row:
    ranking = _top(scores, depth)
    return {"id": qid, "ranking": ranking, "scores": [scores[doc] for doc in ranking]}


def fuse(runs: Sequence[list[Row]], *, depth: int = 10, rrf_k: int = 60) -> list[Row]:
    """Fuse complete ranked lists for identical query sets, preserving first-run order.

    No latency is inferred from offline runs, which could have executed concurrently.
    """
    _positive(depth, "depth")
    _positive(rrf_k, "rrf_k")
    if len(runs) < 2:
        raise ValueError("Fusion requires at least two runs")
    sources = []
    for run in runs:
        validate_runs(run)
        source = {row["id"]: row["ranking"] for row in run}
        if sources and source.keys() != sources[0].keys():
            raise ValueError("Fusion requires identical query IDs")
        sources.append(source)
    return [
        _ranked(qid, _rrf((source[qid] for source in sources), rrf_k), depth) for qid in sources[0]
    ]


def search(
    corpus: Mapping[str, str],
    queries: Mapping[str, str],
    *,
    method: str = "bm25",
    depth: int = 10,
    model: str | None = None,
    doc_vectors: Vectors | None = None,
    query_vectors: Vectors | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    rrf_k: int = 60,
) -> list[Row]:
    """Retrieve a ranked run. Dense and hybrid need a model or both vector maps.

    RRF pools BM25 and TF-IDF. Hybrid pools BM25 and dense cosine. Both pool
    max(100, depth) candidates per source. Lexical methods omit nonmatches.
    """
    _texts(corpus, "corpus")
    _texts(queries, "queries")
    _positive(depth, "depth")
    _positive(batch_size, "batch_size")
    _positive(rrf_k, "rrf_k")
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. Choose one of {', '.join(METHODS)}")
    dense = None
    vectors = doc_vectors is not None or query_vectors is not None
    if method in ("dense", "hybrid"):
        if model and not vectors:
            dense = _model_index(corpus, queries, model, device, batch_size)
        elif doc_vectors is not None and query_vectors is not None and model is None:
            dense = _vector_index(corpus, queries, doc_vectors, query_vectors)
        else:
            raise ValueError("Pass either model or both doc_vectors and query_vectors")
    elif model is not None or vectors:
        raise ValueError("Only dense and hybrid use embeddings")
    if method != "dense":
        index = _Sparse(corpus, tfidf=method in ("tfidf", "rrf"))

    rows = []
    for qid, query in queries.items():
        start = perf_counter()
        sources = []
        if method != "dense":
            terms = Counter(tokenize(query))
            if method != "tfidf":
                sources.append(index.bm25(terms))
            if method in ("tfidf", "rrf"):
                sources.append(index.tfidf(terms))
        if dense is not None:
            sources.append(dense(qid))
        scores = sources[0]
        if len(sources) > 1:
            scores = _rrf((_top(s, max(100, depth)) for s in sources), rrf_k)
        row = _ranked(qid, scores, depth)
        row["latency_ms"] = (perf_counter() - start) * 1_000
        rows.append(row)
    return rows


def rerank(
    corpus: Mapping[str, str],
    queries: Mapping[str, str],
    runs: list[Row],
    scorer: Scorer,
    *,
    depth: int = 10,
    margin: float | None = None,
) -> list[Row]:
    """Reorder only a prefix, stably. Optionally skip high-margin baseline hits.

    A scorer consumes (query, document) text pairs and returns one finite
    number per pair. Higher scores rank first. A mixed-scale prefix and tail
    have no shared score field. Inputs are never updated in place.
    """
    _texts(corpus, "corpus")
    _texts(queries, "queries")
    _positive(depth, "depth")
    validate_runs(runs, queries=queries, corpus=corpus)
    if margin is not None:
        if _number(margin, "margin") < 0:
            raise ValueError("margin must be nonnegative")
        if depth >= 2 and any("scores" not in row for row in runs if len(row["ranking"]) >= 2):
            raise ValueError("Margin gating requires baseline scores")

    output = []
    for row in runs:
        start = perf_counter()
        qid = row["id"]
        ranking = row["ranking"].copy()
        size = min(depth, len(ranking))
        result = {"id": qid, "ranking": ranking, "scored_pairs": 0}
        if size < 2 or (margin is not None and row["scores"][0] - row["scores"][1] >= margin):
            if "scores" in row:
                result["scores"] = row["scores"].copy()
        else:
            pairs = [(queries[qid], corpus[doc]) for doc in ranking[:size]]
            scores = [_number(value, "Reranker score") for value in scorer(pairs)]
            if len(scores) != size:
                raise ValueError(
                    f"Scorer returned {len(scores)} scores for {size} pairs in {qid!r}"
                )
            order = sorted(range(size), key=scores.__getitem__, reverse=True)
            ranking[:size] = [ranking[j] for j in order]
            result["scored_pairs"] = size
            if size == len(ranking):
                result["scores"] = [scores[j] for j in order]
        result["rerank_ms"] = (perf_counter() - start) * 1_000
        if "latency_ms" in row:
            result["latency_ms"] = row["latency_ms"] + result["rerank_ms"]
        output.append(result)
    return output

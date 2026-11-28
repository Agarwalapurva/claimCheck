"""Find the policy clause behind a deduction: hybrid search over the clauses.

Same method as the line-item matcher, reused rather than rewritten:
  BM25 over word / char-trigram / consonant-skeleton tokens (exact words and typos)
  + embedding cosine (meaning: "face covering" vs "mask")
  -> Reciprocal Rank Fusion: score = sum over rankings of 1 / (k + rank)
The searcher only ranks; claimcheck/citations.py decides whether a quote is genuine.
"""
from collections import Counter
from dataclasses import dataclass

from claimcheck.clauses import Clause
from claimcheck.match import BM25, Embedder, cosine, tokens


@dataclass
class Hit:
    clause: Clause
    score: float                 # fused RRF score (higher = better)
    bm25_rank: int | None = None
    semantic_rank: int | None = None


class ClauseSearcher:
    def __init__(self, clauses: list[Clause], embedder: Embedder | None = None,
                 rrf_k: int = 60, top_k: int = 20):
        self.clauses, self.embedder, self.rrf_k, self.top_k = clauses, embedder, rrf_k, top_k
        self.docs = [f"{c.id} {c.title} {c.text}" for c in clauses]
        self.bm25 = BM25([tokens(d) for d in self.docs])
        self.vecs = embedder.embed(self.docs) if embedder else None

    def _ranking(self, scores: list[float]) -> list[int]:
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.top_k]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        rankings = {"bm25": self._ranking(self.bm25.scores(tokens(query)))}
        if self.embedder:
            q = self.embedder.embed([query])[0]
            rankings["semantic"] = self._ranking([cosine(q, v) for v in self.vecs])
        fused: Counter = Counter()
        for ranking in rankings.values():
            for rank, doc in enumerate(ranking, start=1):
                fused[doc] += 1 / (self.rrf_k + rank)
        hits = []
        for doc, score in fused.most_common(k):
            ranks = {name: (r.index(doc) + 1 if doc in r else None) for name, r in rankings.items()}
            hits.append(Hit(self.clauses[doc], score, ranks.get("bm25"), ranks.get("semantic")))
        return hits

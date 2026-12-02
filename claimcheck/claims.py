"""Claims: the record the API tracks, where records live, and the processing step.

A claim moves  queued -> processing -> done | failed.
The store is an interface so Task B can swap the in-memory store for PostgreSQL (and the
in-process background task for a separate worker) without touching the API.

Privacy: the uploaded file is deleted as soon as processing ends, success or failure.
Only the report (money, reasons, citations) is kept; no raw or masked bill text.
"""
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

from claimcheck.extract import ExtractionError
from claimcheck.llm import LLMUnavailableError
from claimcheck.report import ClaimReport

QUEUED, PROCESSING, DONE, FAILED = "queued", "processing", "done", "failed"

# What the user sees when processing fails: no stack traces, no bill content
ERRORS = {
    "extraction_failed": "The bill could not be read reliably. Try a clearer scan or the original PDF.",
    "service_unavailable": "The reading service is busy or unavailable. Please try again later.",
    "internal_error": "Something went wrong while processing this claim.",
}


def now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Claim:
    id: str
    sum_insured: float
    filename: str
    status: str = QUEUED
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)
    error_code: str | None = None
    report: ClaimReport | None = None


class ClaimStore(Protocol):
    def add(self, claim: Claim) -> None: ...
    def get(self, claim_id: str) -> Claim | None: ...
    def update(self, claim_id: str, **fields) -> None: ...


class InMemoryStore:
    """Good for tests and one-process demos; lost on restart (Task B adds PostgreSQL)."""

    def __init__(self):
        self._claims: dict[str, Claim] = {}
        self._lock = threading.Lock()   # background tasks run in a thread pool

    def add(self, claim: Claim) -> None:
        with self._lock:
            self._claims[claim.id] = claim

    def get(self, claim_id: str) -> Claim | None:
        with self._lock:
            return self._claims.get(claim_id)

    def update(self, claim_id: str, **fields) -> None:
        with self._lock:
            claim = self._claims[claim_id]
            for k, v in fields.items():
                setattr(claim, k, v)
            claim.updated_at = now()


def new_claim_id() -> str:
    return uuid.uuid4().hex  # random, so claim IDs cannot be guessed from one another


# A processor turns (file, sum insured) into a report. The real one runs the whole
# pipeline; tests pass a fake one.
Processor = Callable[[Path, float], ClaimReport]


def process_claim(store: ClaimStore, claim_id: str, path: Path, processor: Processor) -> None:
    store.update(claim_id, status=PROCESSING)
    try:
        report = processor(path, store.get(claim_id).sum_insured)
        store.update(claim_id, status=DONE, report=report)
    except ExtractionError:
        store.update(claim_id, status=FAILED, error_code="extraction_failed")
    except LLMUnavailableError:
        store.update(claim_id, status=FAILED, error_code="service_unavailable")
    except Exception:
        store.update(claim_id, status=FAILED, error_code="internal_error")
    finally:
        path.unlink(missing_ok=True)   # never keep the uploaded bill


def real_processor(llm, matcher, explainer=None) -> Processor:
    """The production processor: file -> pipeline -> payout -> explanations -> report."""
    from claimcheck.pipeline import run_pipeline
    from claimcheck.report import build_report

    def run(path: Path, sum_insured: float) -> ClaimReport:
        start = time.perf_counter()
        result = run_pipeline(path, llm, matcher, sum_insured=sum_insured)
        explanations = explainer.explain(result.extraction.bill, result.payout) if explainer else None
        return build_report(result, result.payout, explanations, (time.perf_counter() - start) * 1000)

    return run

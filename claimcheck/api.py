"""HTTP API (FastAPI).

  POST /claims                 upload a bill (PDF/PNG/JPG) + sum insured -> 202 {claim_id}
  GET  /claims/{id}            status: queued | processing | done | failed
  GET  /claims/{id}/report     the report once done (409 while still working)
  GET  /health                 liveness check

Processing is slow (OCR + LLM, ~15 s), so POST returns at once and the work runs in the
background. Run locally:  uvicorn claimcheck.api:app --reload
"""

import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from claimcheck.claims import (ERRORS, DONE, Claim, ClaimStore, InMemoryStore, Processor, new_claim_id,
                               process_claim)
from claimcheck.payout import load_policy
from claimcheck.report import ClaimReport

ALLOWED = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_BYTES = 10 * 1024 * 1024


class ClaimCreated(BaseModel):
    claim_id: str
    status: str
    status_url: str
    report_url: str


class ClaimStatus(BaseModel):
    claim_id: str
    status: str
    created_at: datetime
    updated_at: datetime
    error: str | None = None


@dataclass
class Services:
    store: ClaimStore
    processor: Processor
    upload_dir: Path


def create_app(services: Services) -> FastAPI:
    app = FastAPI(title="ClaimCheck", version="0.1.0",
                  description="Estimate what an Arogya Sanjeevani policy pays for a hospital bill. "
                              "Estimate only, not a claim decision.")
    services.upload_dir.mkdir(parents=True, exist_ok=True)
    si_range = load_policy()["sum_insured"]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/claims", status_code=202, response_model=ClaimCreated)
    def create_claim(background: BackgroundTasks, file: UploadFile = File(...),
                     sum_insured: int = Form(...)):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED:
            raise HTTPException(415, f"Unsupported file type {suffix or '(none)'}; use PDF, PNG or JPG.")
        if not si_range["min"] <= sum_insured <= si_range["max"]:
            raise HTTPException(422, f"sum_insured must be between {si_range['min']} and {si_range['max']}.")
        claim_id = new_claim_id()
        path = services.upload_dir / f"{claim_id}{suffix}"   # our own name, never the user's
        size = 0
        with path.open("wb") as out:   # stream in 1 MB chunks and stop at the limit
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    break
                out.write(chunk)
        if size > MAX_BYTES:
            path.unlink()
            raise HTTPException(413, "File is larger than 10 MB.")
        services.store.add(Claim(id=claim_id, sum_insured=sum_insured, filename=suffix))
        background.add_task(process_claim, services.store, claim_id, path, services.processor)
        return ClaimCreated(claim_id=claim_id, status="queued", status_url=f"/claims/{claim_id}",
                            report_url=f"/claims/{claim_id}/report")

    def _get(claim_id: str) -> Claim:
        claim = services.store.get(claim_id)
        if claim is None:
            raise HTTPException(404, "Claim not found.")
        return claim

    @app.get("/claims/{claim_id}", response_model=ClaimStatus)
    def claim_status(claim_id: str):
        c = _get(claim_id)
        return ClaimStatus(claim_id=c.id, status=c.status, created_at=c.created_at, updated_at=c.updated_at,
                           error=ERRORS.get(c.error_code) if c.error_code else None)

    @app.get("/claims/{claim_id}/report", response_model=ClaimReport)
    def claim_report(claim_id: str):
        c = _get(claim_id)
        if c.status != DONE:
            raise HTTPException(409, f"Report not ready: claim is {c.status}.")
        return c.report

    return app


def default_services() -> Services:
    """Real components: Groq LLM, BM25 + embedding matcher, explainer if clauses exist."""
    from dotenv import load_dotenv

    from claimcheck.claims import real_processor
    from claimcheck.llm import get_client
    from claimcheck.match import FastEmbedder, Matcher

    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    embedder = FastEmbedder()
    matcher = Matcher(root / "data" / "reference" / "irdai_non_payable_items.csv", embedder)
    llm = get_client("groq")
    explainer = None
    clauses_file = root / "data" / "private" / "clauses" / "arogya_sanjeevani_new_india.json"
    if clauses_file.exists():  # policy text is private; without it reports use template sentences
        from claimcheck.clauses import load_clauses
        from claimcheck.explain import Explainer
        from claimcheck.policy_search import ClauseSearcher, FastReranker
        clauses = load_clauses(clauses_file)
        explainer = Explainer(clauses, ClauseSearcher(clauses, embedder, reranker=FastReranker()), llm)
    return Services(store=InMemoryStore(), processor=real_processor(llm, matcher, explainer),
                    upload_dir=Path(tempfile.gettempdir()) / "claimcheck_uploads")


def __getattr__(name: str):
    """`uvicorn claimcheck.api:app` builds the real app lazily, so importing this module
    in tests does not load models or need an API key."""
    if name == "app":
        global app
        app = create_app(default_services())
        return app
    raise AttributeError(name)

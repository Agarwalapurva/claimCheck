# ClaimCheck – instructions for Claude Code

Read `HANDOFF.md` first: goals, architecture, decisions, results, known issues and next steps.

## Project
Health insurance claim estimator for Indian hospital bills (IRDAI Arogya Sanjeevani, v1).
Pipeline: text/OCR -> PII masking -> LLM extraction (Pydantic-validated) -> hybrid matching vs
IRDAI non-payable list -> [next] payout engine -> [later] RAG explanations, API, CI, UI.
Portfolio project for SDE + AI roles; must read well as BOTH.

## Environment
- Windows, VS Code, Git Bash terminal. Python 3.11 venv in `.venv` (`source .venv/Scripts/activate`).
- LLM: Groq `openai/gpt-oss-120b` (set in `.env`). Embeddings: fastembed `BAAI/bge-small-en-v1.5`.
- Tesseract OCR needed for scanned bills (default `C:\Program Files\Tesseract-OCR`).

## Commands
- Tests: `python -m pytest -q` (must stay green)
- Regenerate data: `python scripts/generate_bills.py --n 50`
- One bill: `python scripts/extract_bill.py data/synthetic/bill_0001.pdf`
- Matching eval: `python scripts/evaluate_matching.py --tune`
- Full eval: `python scripts/evaluate_pipeline.py --n 20`

## Rules
- The LLM only reads/extracts. Payability = matcher; money = tested Python. No LLM arithmetic.
- Never hard-code policy numbers: read `data/reference/arogya_sanjeevani_limits.yaml`.
- Every new module gets tests; use FakeLLM / FakeEmbedder so tests need no API key.
- Every quality claim needs an evaluation number; tune on dev bills, report on held-out bills.
- Never commit `.env`, `data/private/`, real bills, policy PDFs or patient data.
- No LangChain in core code.
- The owner is learning: after each change, explain it simply (what, why, key code), list
  likely interview questions with answers, and give a short quiz. Keep explanations concise.

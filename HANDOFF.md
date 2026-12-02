# ClaimCheck – Project Handoff

Handoff from a Claude Desktop (Cowork) session to Claude Code in VS Code. Written 6 Nov 2026.
Read this file fully before changing anything. `CLAUDE.md` holds the short working rules.

---

## 0. Status in one paragraph

ClaimCheck estimates what a health insurance policy will actually pay for an itemised Indian
hospital bill, item by item, with reasons. Version 1 targets IRDAI's standard **Arogya
Sanjeevani** policy. Weekends 1–4 of a 13-weekend plan are coded and tested (39 tests pass in
the cloud copy): synthetic bill generator, PDF/OCR text extraction, PII masking, LLM extraction
with validation and retries, hybrid matching against IRDAI's 146 non-payable items, matching
evaluation and tuning, harder bill layouts and scans, and a full-pipeline evaluation script.
**Not yet done:** run the full-pipeline evaluation on the owner's machine, the payout engine,
RAG over policy wording, API/DB/Docker/CI, monitoring, UI, deployment.

---

## 1. Who this is for, and why the project exists

- **Owner:** Apurva Agarwal. B.Tech CSE (Big Data Analytics), SRM IST Chennai, 2022–2026.
  Engineer at Mahindra & Mahindra (automotive HMI, Kanzi + C++) since Sep 2026.
- **Purpose:** a portfolio project to get shortlisted for **SDE and AI/ML (AI engineer) roles**
  in Bangalore/Pune, applying from around **April 2027**.
- **Must be presentable as BOTH an AI project and an SDE project** (resume, README, interviews).
- **She is learning the stack as we go.** Claude writes the code, but after every part must
  explain it properly so she can defend every line in interviews (see §10).
- She wanted a **consumer problem**, separate from her Mahindra work and her published
  forecasting research.
- The session's chat user is a friend (Manya) helping her; the project and laptop are Apurva's.

### Why this project (decided after comparing many options)

Rejected: AI codebase assistant (overlaps her Mahindra side work, crowded), finance assistant on
her research paper (repeats the paper), in-car assistant, rental-agreement analyser, offer-letter
explainer (kept as **fallback**), research-paper RAG and resume analyser (extremely common).
Chosen because it is rare in fresher portfolios, has real stakes (money people get back), maps
to large employers (insurers, banks, health-insurance tech), and covers both AI depth
(extraction, OCR, hybrid retrieval, RAG, evaluation) and SDE depth (rules engine, background
jobs, privacy, CI, monitoring).

---

## 2. Requirements and goals

Functional (v1):
1. Upload an itemised hospital bill (digital PDF, scanned PDF or photo).
2. Extract every line item (description, category, quantity, rate, amount), header fields and totals.
3. Mask personal data before any LLM call.
4. Label each item: `payable`, `non_payable` (with IRDAI list + reason) or `subject_to_limit` (room rent).
5. Compute an estimated payout: room-rent cap, proportionate deduction, 5% co-payment, sub-limits.
6. Explain each deduction with a cited clause from the policy wording (RAG with citation enforcement).
7. Report: estimated payout, item-by-item deductions with reasons, questions to ask the insurer.
8. "Estimate only, not a claim decision" disclaimer everywhere.

Non-functional (these are the portfolio's selling points):
- Evaluation-first: synthetic bills with known answers, held-out tuning, per-layout breakdowns.
- Hybrid retrieval (BM25 + vectors), RRF, reranking, citation enforcement.
- CI that fails on accuracy/recall/latency regressions.
- Observability: tracing, p50/p95 latency, tokens and cost per claim.
- Privacy: mask PII before LLM calls, never store uploaded documents, delete after processing.
- No LangChain: our own thin LLM layer (interview reason: understanding + control).
- All policy numbers come from config files, never hard-coded.

---

## 3. Architecture

```
upload (PDF/photo)
  -> text_extract.py   PyMuPDF text; Tesseract OCR for pages with <20 chars of text
  -> pii.py            mask EMAIL, PATIENT_ID (UHID/MRN/IP No), PAN, AADHAAR, PHONE, NAME after labels
  -> extract.py        LLM -> JSON -> Pydantic `Bill` (validates qty x rate = amount, items sum to gross,
                       gross - discount = net); on failure send the error back, max 3 attempts
  -> match.py          per line: room -> subject_to_limit; else hybrid search vs IRDAI list
                       (BM25 over words + char trigrams + consonant-skeleton trigrams, plus fastembed
                       embeddings) -> RRF fusion -> rerank top 5 by max(lexical, semantic)
                       -> non_payable if lexical >= 0.7 or semantic >= 0.95
  -> [TODO] payout.py  rules engine from arogya_sanjeevani_limits.yaml
  -> [TODO] rag.py     policy-clause retrieval + reranker + citation check -> explanations
pipeline.py glues these; scripts/ call pipeline.run_pipeline(path, llm, matcher)
```

Planned later: FastAPI (upload/status/result) -> Redis + RQ worker -> PostgreSQL + pgvector;
Docker Compose; GitHub Actions; Langfuse or OpenTelemetry tracing; React UI; deployment.

### Technologies (current)

| Area | Choice | Notes |
|---|---|---|
| Language | Python 3.11.9 on owner's Windows machine | cloud dev copy used 3.13 |
| Validation | Pydantic v2 | `claimcheck/schemas.py` |
| PDF text | PyMuPDF (`import pymupdf`) | |
| OCR | Tesseract via pytesseract | **not yet installed on the owner's machine** |
| LLM (hosted) | Groq API, model `openai/gpt-oss-120b` | `llama-3.3-70b-versatile` was retired (404) |
| LLM (local, later) | Ollama `qwen2.5:7b` | Weekend 11 comparison |
| Embeddings | fastembed `BAAI/bge-small-en-v1.5` (ONNX, ~67 MB, downloads on first use) | |
| Synthetic PDFs | reportlab, Faker (`en_IN`), numpy + Pillow for scan effects | |
| HTTP | httpx | |
| Tests | pytest | `pytest.ini` sets `pythonpath = .` |

### Folder layout (owner's machine: `C:\Users\apurv\Documents\claimcheck`)

```
claimcheck/                 package
  schemas.py                ItemCategory, PayableStatus, LineItem, Bill (+ validators, length_of_stay)
  doc_types.py              loads configs/doc_types/*.yaml (document type = config)
  text_extract.py           extract_text(path) -> ExtractedText(text, pages, ocr_pages); finds Tesseract
  pii.py                    mask_pii(text) -> MaskResult(text, counts)
  llm.py                    LLMResponse, GroqClient (429/5xx retries), OllamaClient, get_client()
  extract.py                SYSTEM_PROMPT, extract_bill(text, llm) -> ExtractionResult; ExtractionError
  match.py                  tokens/skeleton/lexical_similarity, BM25, FastEmbedder, Matcher(.prime, .match)
  pipeline.py               run_pipeline(path, llm, matcher=None) -> PipelineResult
configs/
  doc_types/health_bill.yaml (active), offer_letter.yaml (planned fallback, schema not written)
  matching.yaml             lexical 0.7, semantic 0.95, rrf_k 60, top_k 10, rerank_top 5
data/
  reference/irdai_non_payable_items.csv   146 rows: canonical_item, irdai_list, status, reason,
                                          bill_category, aliases (pipe-separated)
  reference/arogya_sanjeevani_limits.yaml limits + source URLs + clause numbers
  reference/SOURCES.md
  synthetic/                generated bill_XXXX.pdf + bill_XXXX.json (git-ignored)
  private/                  real bills (git-ignored; does not exist yet)
scripts/
  generate_bills.py         --n --seed --out --scanned (default 0.3)
  extract_bill.py           one bill through the pipeline; --provider, --no-embed, --json
  evaluate_matching.py      matching only on true descriptions; --no-embed, --tune
  evaluate_pipeline.py      end-to-end eval with breakdowns; --n, --provider, --no-embed
  list_models.py            prints Groq models available to the key
tests/                      test_generator, test_weekend2, test_match, test_weekend4 (39 tests)
setup.bat                   one-click Windows setup (venv, install, tests, generate, .env)
.env / .env.example         GROQ_API_KEY, GROQ_MODEL, OLLAMA_MODEL, OLLAMA_HOST, TESSERACT_CMD
```

---

## 4. What has been implemented

### Weekend 1 – foundations
- `Bill`/`LineItem` schema with arithmetic validators. The same schema is used for ground truth
  and for LLM output, so evaluation is a field-by-field comparison.
- Synthetic bill generator writes `bill_XXXX.pdf` (what the pipeline reads) and
  `bill_XXXX.json` (the correct answer).
- Document types as config (`health_bill` active, `offer_letter` fallback stub).

### Weekend 2 – reading bills
- Text extraction with OCR fallback, PII masking, provider-agnostic LLM client, extraction with
  error-feedback retries, `extract_bill.py` CLI.
- **Verified on the owner's machine (bill_0001, old generator):** every number correct on the
  first attempt, 2,035 tokens, ~4.5 s, `masked={'NAME': 1}`. The only mismatch was category on 3
  items, which turned out to be a ground-truth bug in the generator (fixed).

### Weekend 3 – matching
- Researched and loaded **official sources**:
  - IRDAI "Modification Guidelines on Standardization in Health Insurance", circular dated
    27 Sep 2019, Annexure I: List I (68, not covered), List II (37, subsumed in room charges),
    List III (23, subsumed in procedure charges), List IV (18, subsumed in cost of treatment).
  - Arogya Sanjeevani policy wording (ICICI Lombard, UIN ICIHLIP20178V011920): room 2% of SI max
    Rs 5,000/day (cl. 4.1(i)); ICU 5% max Rs 10,000/day (cl. 4.1(ii)); proportionate deduction
    when room exceeds the limit, **except cost of medicines** (cl. 4.1 Note 2); 5% co-pay on each
    admissible claim (cl. 9.3); non-payables in Annexure A. Also: cataract 25% of SI max
    Rs 40,000; modern treatments 50% of SI; AYUSH 100%; pre 30 / post 60 days; SI Rs 50k–10 lakh.
- Hybrid matcher (see §3). Thresholds tuned on bills 1–25, reported on held-out bills 26–50.
- Generator made realistic: name variations (CAPS, "x 10"/"Pkt"/"(Sterile)" suffixes, typos,
  vowel-dropped abbreviations), hard-negative payable look-alikes (Oxygen Therapy, Dressing,
  Blood Transfusion, Physiotherapy), and payable consumables chosen so none are on IRDAI lists.

### Weekend 4 – harder bills and full evaluation (code done, not yet run by the owner)
- Generator v2: layouts `simple` / `sectioned` (headings + Sub Total rows) / `dated` (Date and Code
  columns); day-wise pharmacy lines (multi-page bills); hospital abbreviations
  ("INJ CEFTRIAX 1GM"); UHID and mobile in the header; ~30% noisy scans (rotation, blur, noise,
  JPEG; no text layer). Writes `"_meta": {"layout", "scanned"}` into each JSON (ignored by `Bill`).
- Extraction prompt updated for headings, subtotals, repeated headers, date/code columns, and
  day-wise duplicate lines.
- PATIENT_ID masking; Groq retries on 429/5xx using `retry-after`.
- `evaluate_pipeline.py`: greedy alignment of true vs extracted lines (amount match + name
  similarity, each extracted line used once); reports item recall/precision, description/
  quantity/rate/amount/category exactness, header and totals exactness, fully-correct bills,
  status accuracy, non-payable P/R/F1, latency p50/p95, tokens, attempts; breakdown by layout and
  digital vs scanned; failures are recorded, not fatal; saves `eval/results/pipeline_*.json`.
  Dry-run with a perfect fake LLM scored 1.0 everywhere it should.

### Results so far (synthetic, treat as an upper bound)

| Experiment | Precision | Recall | F1 |
|---|---|---|---|
| Matching v1, BM25 words only | 0.711 | 0.908 | 0.797 |
| + tuned threshold (held-out) | 1.000 | 0.815 | 0.898 |
| + two-way coverage, skeletons, rerank | 1.000 | 0.902 | 0.949 |
| + noise words ignored (BM25 only) | 1.000 | 0.978 | 0.989 |
| Hybrid BM25 + embeddings (owner's machine) | 1.000 | 0.978 | 0.989 |
| BM25 only on v2 harder bills (cloud) | 1.000 | 0.989 | 0.995 |

### Weekend 4 checkpoint: full pipeline with Groq gpt-oss-120b (owner's machine, Nov 2026)

Tuned on dev bills 1–20, reported on held-out bills 21–50 (`eval/results/pipeline_groq_*.json`).

| Run (dev 1–20 unless noted) | Extracted | Fully correct | Scanned fully correct | NP F1 | p50 |
|---|---|---|---|---|---|
| Default reasoning, OCR psm 3 | 85% | 70% | 38% | 0.956 | 20.2 s |
| + reasoning_effort low, 16k tokens | 80% | 65% | 13% | 0.990 | 13.7 s |
| + Tesseract `--psm 6` (rows kept) | 95% | 80% | 50% | 0.969 | 13.5 s |
| **Held-out 21–50, final settings** | **93%** | **87%** | **43% (3/7)** | **1.000** | **13.2 s** |

Held-out: digital bills 23/23 fully correct; amounts 100% exact; 2 failures, both scans
(OCR digit errors break qty x rate or totals validation). Fixes along the way: Groq
`json_validate_failed` 400s now feed the retry loop; cut-off answers get specific feedback;
network/quota/auth errors stop the eval instead of scoring zeros.
**Go/no-go: GO** (well above the 70% bar). Weak spot = scanned bills.

Finding: embeddings added nothing on synthetic data (all variation is letter-level). They are
kept for real bills, where wording differs ("face covering" vs "mask").

---

## 5. Key decisions and why

1. **Health claim checker over alternatives:** rarity, real stakes, both AI and SDE depth (§1).
2. **Synthetic data first:** real bills are private and unlabelled; synthetic bills give exact
   ground truth. Real bills are still needed for an honest number (§6).
3. **The LLM only reads; code decides.** Payability comes from matching; money from tested
   Python. Interview line: "never let the LLM do arithmetic or policy decisions."
4. **One schema for truth and output** makes evaluation a direct comparison.
5. **No LangChain.** Own ~100-line client: transparency, easy provider swap, our own telemetry.
6. **`temperature: 0`** for reproducible evaluation.
7. **Mask PII before any LLM call;** never store uploads.
8. **Thresholds tuned on dev (1–25), reported on held-out (26–50),** never on the same data.
9. **Word + char-trigram + consonant-skeleton tokens** handle typos and bill abbreviations.
10. **Two-way coverage similarity** stops "Nursing Charges" matching "special nursing charges".
11. **RRF only ranks; thresholds decide** "no match".
12. **Tuning optimisation:** candidate and scores don't depend on thresholds, so score once and
    sweep thresholds over stored scores; batch-embed queries (`Matcher.prime`).
13. **Category drives room detection** (`category == room` -> `subject_to_limit`).
14. **Fallback rule:** at the end of Weekend 4, if extraction plus matching is below ~70% on
    synthetic bills, switch to the offer-letter project (most code reuses). No switching after.
15. **Present as AI and SDE:** two versions of resume bullets at the end.

---

## 6. Known bugs, gaps and unfinished work

Must do:
- **Synthetic bills on the owner's machine are from the OLD generator** (no `_meta`). Run
  `python scripts/generate_bills.py --n 50` before any evaluation.
- **`evaluate_pipeline.py` has never been run with a real LLM.** That run is the Weekend 4 checkpoint.
- **Tesseract not installed on Windows yet** (UB Mannheim build; auto-detected at
  `C:\Program Files\Tesseract-OCR\tesseract.exe` or via `TESSERACT_CMD`). Scanned bills fail without it.
- **No git repo yet.** `git init`, check `.gitignore` covers `.env`, `.venv/`, `data/synthetic/*`,
  `data/private/`, then push to `github.com/Agarwalapurva/claimcheck`.
- **Groq API key was visible in screenshots: rotate it** and update `.env`.
- **CORD public receipt benchmark not done** (planned for bill-reading credibility).
- **No real-bill test set yet.** Owner is collecting 5–20 bills from family/friends with consent
  into `data/private/real/`. Plan: a script that pre-fills the answer JSON with the pipeline so
  she only corrects mistakes.

Policy re-check (2026-11-28, New India UIN NIAHLIP25044V022425, see `data/reference/SOURCES.md`):
- Proportionate deduction exempts **medicines only** per the wording (owner chose to follow the
  wording). ICU/diagnostics/implants/devices exemptions and the "no differential billing" rule
  are unverified in primary text, so they are `report_caveats` in the YAML, printed with every estimate.
- **Ambulance conflict (resolved 28 Nov):** cl. 4.1.1(e) covers road ambulance up to Rs 2,000,
  but List I item 67 lists "AMBULANCE". Owner decided the specific clause wins: the matcher labels
  lines matching List I "ambulance" as `subject_to_limit` (override read from the policy YAML),
  payout caps all ambulance lines together at Rs 2,000 with no ratio, and the generator's answer
  key follows the same rule (bills 3, 21, 30 relabelled; bill content unchanged).
- Payout cap ignores cumulative bonus; sub-limits not applied.

Known weaknesses:
- Matching evaluation is optimistic: generator aliases come from the same CSV the matcher indexes.
- Semantic threshold 0.95 means embeddings rarely decide anything on synthetic data.
- Room detection depends on the LLM's category; there is **no ICU category** yet (needed for the
  ICU cap in the payout engine; add `icu` to `ItemCategory`, generator, prompt and matcher).
- Name masking only catches names after labels (Patient/Name/Attendant/Guardian); unlabelled
  names pass through. Doctor names ("Dr. Naik") are not masked (intentional for now).
- Groq free-tier rate limits are unknown; retries exist, but large `--n` runs may be slow.
- `gpt-oss-120b` is a reasoning model, so latency is several seconds per bill.
- Cosmetic generator quirks: packaging suffixes on service items ("Certificate Fee Pcs"); random
  dates for non-pharmacy lines in the dated layout; List IV entry "hospitalisation for
  evaluation/diagnostic purpose" can appear as a line item.
- README "Your Weekend 1 tasks" checklist is outdated (the research is done).
- `extract_bill.py` loads the embedding model by default (slow first call); `--no-embed` skips it.
- `offer_letter` doc type: config only, `schemas_offer.py` not written.

---

## 7. What we were doing most recently

1. Built the Weekend 4 work (harder bills, prompt updates, PII patient ID, retries, full
   evaluation script, tests) and copied it to the owner's folder.
2. Asked the owner to: install Tesseract, regenerate bills, run `pytest -q` (expect 39 passed),
   then `python scripts/evaluate_pipeline.py --n 20` and share results. **Not done yet.**
3. Agreed a teaching plan: next session starts with a lesson on hybrid search (BM25,
   embeddings, RRF, reranking) and the evaluation metrics. She is also watching a RAG crash
   course (chunking, vector DBs, embeddings, retrieval) to prepare for Weekend 7.

---

## 8. Next steps (in order)

**Update 28 Nov 2026:** steps 1–2 done (Tesseract installed, key rotated, pushed to
github.com/Agarwalapurva/claimcheck; checkpoint results in §4). Step 4 in progress:
`claimcheck/payout.py` + `tests/test_payout.py` (hand-computed) and `extract_bill.py --sum-insured`.

Payout interpretations **confirmed by the owner** (also in the `payout.py` docstring):
- Bill discount shared pro-rata; caps compare with what was actually charged after discount.
- **Room + nursing share ONE daily limit** ("Room Rent, Boarding, Nursing Expenses all inclusive",
  NIA cl. 4.1 a): (room + nursing) <= limit x ward days, split pro-rata between the lines.
  Nursing never also gets the proportionate ratio. Config: `room_rent.includes_categories`.
- Proportionate ratio = limit / actual daily (room + nursing) charge (combined trigger).
- ICU capped at its own limit, does not set the ratio; detected from the description for now.
- Exemptions = medicines only (policy wording); other possible exemptions are report caveats.
- Sub-limits, cumulative bonus, pre/post-hospitalisation not in v1.

**ICU + payout eval task (28 Nov), new synthetic set (ICU days, `_meta.sum_insured`):**
- Dev 1–20 before prompt fix: 100% extracted, 95% fully correct, payout exact 80%, mean error
  Rs 44 (0.1%), max Rs 515. All payout errors = IV fluids ("NS 500ML IVF") read as consumable,
  losing the medicines exemption. Fix: prompt now defines every category.
- Dev 1–10 after fix: payout exact 9/9 extracted bills. Run stopped at bill 11 (Groq daily
  token limit 200k). **Still to run: dev 11–20, then held-out 21–50** (`--start 10 --n 10`,
  `--start 20 --n 30`).
- Bill 5 fails repeatably: LLM drops "Dietician Charges (Sterile)" (generator suffix quirk);
  validation correctly rejects. Fix the generator quirk as its own task, not the prompt.
- Re-runs vary even at temperature 0 (bill 5 passed once, failed twice): 1-bill differences
  between runs are noise.
- Matcher misses typo "Phone Cahrges" (telephone charges): known issue.

**OCR image clean-up (Task 4, 28 Nov), measured without the LLM** (`scripts/evaluate_ocr.py`):
- Dev scans (6): all 5 steps together HURT (rows 0.956 -> 0.881). Deskew re-draws pixels and
  Tesseract already copes with tilts <= ~4 deg; threshold loses thin strokes on blurry JPEGs.
  Deskew now only acts at >= 2 deg; threshold off. Chosen on dev: **grayscale + denoise**.
- Held-out scans (11): row recall 0.896 -> **0.928**, word 0.908 -> 0.930, numbers 0.987 -> 0.985
  (same), 10% faster. +3 deg tilt stress test: rows 0.793 -> 0.847, numbers 0.908 -> 0.938.
- Caveat: synthetic scans (150 dpi, <=1.5 deg, blur, noise, JPEG). Real phone photos (perspective,
  shadows) need real bills to evaluate.
- Eval `--resume`: quota/network stops leave bills `pending`; resume refuses if settings changed.
- **Next (needs Groq quota): full dev 1–20 then held-out 21–50 LLM runs with final settings**
  (OCR change means earlier dev numbers on this bill set are not comparable for scans).

**RAG retrieval, steps 1-4 (28 Nov), no LLM tokens:**
- `claimcheck/clauses.py`: rule-based splitter (ordered sections, list-continuation rule,
  "Note:" clauses, one clause per Annexure A item; stops at Annexure B). New India wording:
  283 clauses, Annexure A 68/37/23/18 = official. PDF + parsed clauses live in
  `data/private/` (git-ignored); rebuild with `python scripts/build_clauses.py data/private/policies/<pdf>`.
- `claimcheck/policy_search.py`: BM25 + embeddings + RRF, reusing the matcher's tokeniser.
- `claimcheck/citations.py`: clause must exist AND quote (>= 3 words) must appear in it, else
  "Not found in policy wording".
- `data/reference/policy_questions.yaml`: 34 labelled questions (17 dev / 17 held-out),
  labelled by Claude, **owner to review the labels**.
- **Baseline (untuned), `scripts/evaluate_rag.py`:** BM25 dev R@1 0.647 R@3 0.706 MRR 0.718,
  held-out R@3 0.882 MRR 0.743; hybrid dev R@3 0.765 MRR 0.739, held-out R@1 0.706 R@3 0.882
  MRR 0.801. Dev misses: room-rent limit question ranks 3.51 (definition) above 4.1; ambulance
  ranks List I #67 above 4.1.1 (the known wording conflict); pre-hospitalisation question finds
  claim-procedure clauses; "phone calls" misses "TELEPHONE CHARGES" (synonym).
- **Next for RAG:** tune on dev misses (e.g. a cross-encoder reranker, title boosting), then
  report held-out once; then step 5 (LLM explanation from retrieved clause + citation check).

**Final results on the ICU bill set (29 Nov), settings: category definitions + OCR grayscale+denoise**

| | Dev 1–20 | **Held-out 21–50** |
|---|---|---|
| Bills extracted | 95% | **96.7%** |
| Fully correct (all items, amounts, totals) | 90% | **90%** (digital 19/19, scanned 8/11) |
| Amounts exact | 100% | 100% |
| Non-payable F1 | 0.986 | **0.976** |
| Payout exact to the paisa | 89.5% | **82.8%** (digital 94.7%, scanned 60%) |
| Mean payout error | Rs 7.90 | **Rs 430** (Rs 114 without bill 22); 1.03% of total payout |
| p50 latency | 18.0 s | 14.8 s |

- Bill 22 (held-out, dated scan): "ICU Bed Charges 2 x 14,630" read as "1 x 29,260" (same amount,
  so arithmetic checks pass) -> ICU per-day cap applied to 1 day -> Rs 9,269 under-estimate.
  Verified exactly by re-computing. Idea (to evaluate on dev first): days check, room days +
  ICU days must equal length of stay from the dates; flag/re-ask, never auto-correct.
- Matcher misses generator typos ("Micsellaneous", "Phone Cahrges"): small over-estimates.
- Eval fixes on 29 Nov: per-minute (TPM) 429s now wait the time Groq asks for; only long waits
  (daily quota) stop the run. Results-file name bug fixed (failure printing overwrote it).

**Bed-days check (29 Nov):** room + ICU quantities must equal the stay (or +1); mismatch ->
ONE re-read with specific feedback -> else keep first reading + warning (never auto-corrected).
Dev 1–13 so far (daily quota hit, 7 pending): 0 re-reads, 0 warnings -> no harm on good bills;
only difference vs the previous dev run is bill 13 (scan; LLM copied two item names differently,
matcher labels changed, Rs 1,399) = run-to-run variance, not the check.
**Next:** `python scripts/evaluate_pipeline.py --n 20 --tag dev_days --resume`, then held-out once:
`python scripts/evaluate_pipeline.py --start 20 --n 30 --tag heldout_days` (does it catch bill 22?).

**RAG tuning (29 Nov), no LLM tokens, chosen on 17 dev questions, reported once on 17 held-out:**
- Tried: title boost x2 (worse: dev R@1 0.647 -> 0.588, dropped); cross-encoder reranker
  `Xenova/ms-marco-MiniLM-L-6-v2` over the fused top 10 (dev R@3 0.765 -> 0.882, kept);
  reranking top 20 (no gain, twice the work, dropped).
- Held-out: hybrid R@1 0.706 / R@3 0.882 / MRR 0.801 -> **hybrid + rerank R@1 0.765 / R@3 0.941 /
  R@5 1.000 / MRR 0.858**. Small set: one question = 5.9 points.
- Remaining dev misses are vocabulary gaps the reranker cannot fix (it only re-orders what was
  retrieved): "before I was admitted" vs "pre-hospitalisation", "phone" vs "telephone".

**Bed-days check result (30 Nov):** dev 1–20: 0 re-reads, 0 warnings. Held-out 21–50: 1 re-read +
1 warning = **bill 22** (the Rs 9,269 ICU day-count misread; the re-read did not fix it, so it is kept
as read and flagged). Warning precision 1/1; 0 false alarms on 47 correctly-paid bills; flags 1 of 5
wrong bills but 74% of the held-out rupee error (9,269 of 12,459). Payout numbers unchanged (the check
never edits numbers). Remaining errors: missed lines on scans and matcher typos.

**RAG step 5 (30 Nov): explanations with verified quotes** (`claimcheck/explain.py`).
- Dev 1–20 answer-key bills, 132 deductions: retrieval@3 1.000; cited correct 0.917, wrong
  clause 0.068, not found 0.015; 75.6k tokens. Wrong clauses: room/ICU caps cited to 4.1 Note.
- Fix (built, tested, NOT yet re-evaluated): for rule deductions the quote must contain the
  rule's own numbers/words from the policy YAML (room 2% + 5000, ICU 5% + 10000, co-pay 5%,
  ambulance 2000, "proportion", "sum insured"). Verified: every correct clause can pass; 4.1
  Note fails the room/ICU requirement.
- **Next (needs ~75k + ~115k tokens, two days):** `python scripts/evaluate_explanations.py --n 20 --tag support`,
  then held-out once: `python scripts/evaluate_explanations.py --start 20 --n 30 --tag support`.
- **With the support check, dev bills 1–9 (quota stop at bill 10):** 63 deductions, cited correct
  0.937, wrong clause 0.016 (was 0.068; room-cap wrong clauses 35% -> 0%), not found 0.048
  (room cap 3/9 now end as "Not found": safe but not useful). Fallback reasons were not logged in
  that run; now recorded (`last_issues`). Hypothesis to test: explanations mention numbers not in
  the facts (e.g. number of days). Resume: re-run `--n 20 --tag support2` (no resume for this script).
- **Dev 1–20 re-run (2 Dec), with reasons logged:** cited correct 0.932, wrong clause 0.008, not found
  0.061; room cap 8/17 not found. Cause (not days, as guessed): quotes differing only in punctuation
  ("Rs.5000/- per day." vs "Rs.5000/-, per day") and non-breaking hyphens ("Co‑Payment").
- **Citation rule changed (owner approved):** words and numbers must match in order, on word
  boundaries; punctuation, spacing and hyphen styles are ignored. Changed/added/reordered words or
  digits still fail (tests). Verified the real rejected quote now passes and a 5000->6000 edit fails.
- **Next:** dev re-run `python scripts/evaluate_explanations.py --n 20 --tag support3`, then held-out once.
- **Final explanation results (3 Dec), answer-key bills:**

  | | Right clause + verified quote | Wrong clause | Not found | First-try pass |
  |---|---|---|---|---|
  | Dev 1–20 (132 deductions) | 98.5% | 0.8% | 0.8% | 96.2% |
  | **Held-out 21–40 (132 deductions)** | **98.5%** | 1.5% | **0%** | 96.2% |

  Retrieval@3 1.000 on both. Held-out "wrong" = 2 near-misses citing a related non-payable entry
  ("LS Belt" -> BELTS/BRACES instead of LUMBO SACRAL BELT; hair removal cream -> CREAMS POWDERS
  LOTIONS), scored strictly as wrong. ~3.2k tokens per bill. Bills 41–50 not run (daily quota);
  optional: `python scripts/evaluate_explanations.py --start 40 --n 10 --tag final_b` and pool.
- Always read/write text files with `encoding="utf-8"` (Windows default cp1252 corrupted
  HANDOFF.md once and crashed one eval save).

**SDE track, Task A: HTTP API (3 Dec)** — `claimcheck/api.py`, `claims.py`, `report.py`.
- `POST /claims` (file + sum_insured -> 202 claim_id), `GET /claims/{id}`, `GET /claims/{id}/report`,
  `GET /health`. Run: `uvicorn claimcheck.api:app` (docs at /docs).
- Uploads streamed with a 10 MB cap, saved under a random name, deleted after processing (also
  on failure). Report has no patient name or bill text. Errors shown as plain messages.
- Store is an interface (`InMemoryStore` now); processing via FastAPI BackgroundTasks now.
- Live run: server started, upload accepted (202), claim failed cleanly with "service unavailable"
  (daily quota), upload deleted. Success path covered by an end-to-end test (fake LLM only).
- **Next: Task B** = PostgreSQL store + separate worker using `SELECT ... FOR UPDATE SKIP LOCKED`
  (owner chose Postgres-as-queue over Redis/RQ); then Task C Docker Compose, Task D GitHub Actions.

Agreed order of next tasks (one at a time, plan first): ~~road ambulance~~ (done) -> ICU category
(consider an `ambulance` category at the same time) + payout section
in the evaluation -> image clean-up before OCR (measure before/after on bills 21–50; count
429/network errors separately and rerun them; never guess digits).
Scanned-bill extraction (43% fully correct) is the main quality gap.

1. Owner environment: install Tesseract, rotate the Groq key, `git init` + first push.
2. `python scripts/generate_bills.py --n 50 && python -m pytest -q && python scripts/evaluate_pipeline.py --n 20`.
   Review results by layout and scanned vs digital. Fix extraction weak spots (prompt, OCR settings).
   This is the go/no-go checkpoint.
3. Lesson: hybrid search + evaluation (format in §10).
4. **Weekends 5–6: payout engine** (`claimcheck/payout.py` + `tests/test_payout.py`), reading
   only from `arogya_sanjeevani_limits.yaml`:
   - Inputs: extracted `Bill` (with statuses), `sum_insured`, room type (normal vs ICU).
   - Remove `non_payable` items (keep each with its IRDAI reason).
   - Eligible daily room = min(pct x SI, max_per_day); ICU uses its own limit.
   - If actual daily rent > eligible: room payable = eligible x days, and ratio = eligible / actual
     is applied to other admissible items **except `exempt_categories` (pharmacy)**. Which heads
     count as "associated" must be re-checked against the wording; keep it configurable.
   - Decide and document how a bill-level discount is handled (e.g. pro-rata).
   - Co-pay = 5% of the admissible amount; cap the result at the sum insured.
   - Output: per-item admissible amount + reason, totals, deductions grouped by reason.
   - Edge cases to test: 1-day stay, rent below the cap, ICU, zero discount, all items
     non-payable, SI at min and max.
   - Add a payout section to the evaluation (generator can compute expected payout).
5. Weekend 7: RAG over policy wording: split into clauses with clause IDs, BM25 + vector,
   cross-encoder reranker, citation enforcement (clause exists and quoted text appears in it,
   else "Not found in policy wording"), recall@k and citation accuracy in evaluation.
6. Weekends 8–9: FastAPI (upload/status/result), PostgreSQL + pgvector, Redis + RQ worker,
   auto-delete uploads, Docker Compose, GitHub Actions running tests + evaluation gates.
7. Weekend 10: tracing (Langfuse or OpenTelemetry), p50/p95, cost per claim, metrics endpoint,
   latency gate in CI.
8. Weekend 11: Ollama Qwen vs Groq comparison table (accuracy, latency, cost).
9. Weekend 12: React UI (upload, progress, report with clause references).
10. Weekend 13: deploy, 2-minute demo video, README with architecture + results, launch.
11. In parallel: real-bill test set; CORD benchmark; final resume bullets (AI-led and SDE-led).

Target: finished around Feb 2027; applications from about April 2027.

---

## 9. How to run (owner's machine, Git Bash in VS Code)

```bash
cd ~/Documents/claimcheck
source .venv/Scripts/activate          # cmd/PowerShell: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/generate_bills.py --n 50
python -m pytest -q
python scripts/extract_bill.py data/synthetic/bill_0001.pdf      # --no-embed, --json
python scripts/evaluate_matching.py --tune                       # --no-embed
python scripts/evaluate_pipeline.py --n 20                        # calls Groq per bill
python scripts/list_models.py                                     # if Groq returns 404
```

---

## 10. Working agreements

- Claude writes the code; **after every part, teach it**: plain explanation with a project
  example, short code walkthrough, ~5 interview questions with model answers, a short quiz.
  Keep a learning log. The owner must be able to explain every line.
- Keep all tests passing; add tests for every new module; use fakes (FakeLLM, FakeEmbedder)
  so tests need no API key or model download.
- Every quality claim needs an evaluation number. Tune on dev, report on held-out.
- Never hard-code policy numbers; read the YAML. Cite official sources (IRDAI, policy wording).
- Never commit `.env`, real bills, policy PDFs or patient data.
- No LangChain in core code. Explain where it would fit if asked.
- Concise explanations; she prefers direct execution over long preambles.
- Be honest that synthetic results are an upper bound.

---

## 11. Resume bullet drafts (fill [XX] only with measured numbers)

AI-led:
> **ClaimCheck – Health Insurance Claim Estimator** | Python, LLMs, OCR, BM25 + embeddings, RAG, FastAPI, PostgreSQL/pgvector, Docker
> - Built an LLM pipeline (OCR -> PII masking -> schema-validated extraction with retries) for Indian hospital bills: [XX]% line-item accuracy across [XX] bills in 3 layouts and scanned copies.
> - Matched bill lines to IRDAI's 146 non-payable items with hybrid retrieval (BM25 + embeddings, RRF, reranking): F1 [XX] on held-out bills.
> - RAG over policy wording with citation enforcement; local Qwen (Ollama) vs hosted LLM benchmarked on accuracy, latency and cost.

SDE-led:
> - Designed a tested rules engine for room-rent caps, proportionate deduction and co-payment, driven by policy config ([XX] unit tests).
> - Built an async FastAPI service with Redis workers and PostgreSQL; Docker Compose; GitHub Actions CI gating on accuracy, recall and p95 latency.
> - Instrumented tracing with p50/p95 latency and cost per claim; uploads auto-deleted; PII masked before any third-party call.

---

## 12. Sources

- IRDAI circular, 27 Sep 2019 (copy): https://www.paramounttpa.com/Home/Download/Modification_Guidelines_on_Standardzation.pdf
- Item-name cross-check: https://joinditto.in/articles/content/files/2026/02/IRDAI-List-of-Non-Payable-Items-in-Health-Insurance.pdf
- Arogya Sanjeevani wording (ICICI Lombard): https://www.icicilombard.com/docs/default-source/policy-wordings-product-brochure/arogya-sanjeevani-policy-policy-wordings.pdf
- SBI General prospectus: https://content.sbigeneral.in/uploads/037795a74a0649dbabac89bb341bfbb0.pdf
- New India Assurance page: https://www.newindia.co.in/health-insurance/arogya-sanjeevani-policy
- Benchmarks to use: CORD (naver-clova-ix/cord-v2), SROIE.

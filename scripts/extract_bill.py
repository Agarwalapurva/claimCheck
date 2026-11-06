"""Command-line tool: extract one bill and print the result.

Usage:
  python scripts/extract_bill.py data/synthetic/bill_0001.pdf
  python scripts/extract_bill.py data/synthetic/bill_0001.pdf --provider ollama
"""
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from claimcheck.llm import get_client  # noqa: E402
from claimcheck.match import Matcher  # noqa: E402
from claimcheck.pipeline import run_pipeline  # noqa: E402

REF = ROOT / "data" / "reference" / "irdai_non_payable_items.csv"


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--provider", default="groq", choices=["groq", "ollama"])
    ap.add_argument("--no-embed", action="store_true", help="match with BM25 only")
    ap.add_argument("--json", action="store_true", help="print the full JSON")
    args = ap.parse_args()

    embedder = None
    if not args.no_embed:
        from claimcheck.match import FastEmbedder
        embedder = FastEmbedder()
    result = run_pipeline(args.file, get_client(args.provider), Matcher(REF, embedder))
    ex = result.extraction
    if args.json:
        print(ex.bill.model_dump_json(indent=2))
    print(f"\n{'Item':42s} {'Amount':>10s}  Status")
    for li in ex.bill.line_items:
        ref = f" ({li.reference_item})" if li.reference_item else ""
        print(f"{li.description[:42]:42s} {li.amount:10,.2f}  {li.payable_status.value}{ref}")
    print(f"\npages={result.pages} ocr_pages={result.ocr_pages} masked={result.pii_masked}")
    print(f"attempts={ex.attempts} tokens={ex.total_tokens} latency={ex.total_latency_ms:.0f} ms")


if __name__ == "__main__":
    main()

"""Tests for harder bills (layouts, scans), patient-ID masking and the evaluation scorer."""
import copy
import random

import pytest
from faker import Faker

from claimcheck.pii import mask_pii
from claimcheck.text_extract import extract_text, find_tesseract
from scripts.evaluate_pipeline import align, score_bill, summarise
from scripts.generate_bills import LAYOUTS, load_non_payable, make_bill, make_scanned, write_pdf
from tests.test_generator import ROOT

NONPAY = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")


@pytest.fixture
def bill():
    Faker.seed(5)
    return make_bill(1, random.Random(5), Faker("en_IN"), NONPAY)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_layout_renders_all_items(bill, layout, tmp_path):
    pdf = tmp_path / "b.pdf"
    write_pdf(bill, pdf, layout, random.Random(1))
    text = extract_text(pdf).text
    assert all(li.description in text for li in bill.line_items)
    assert ("Sub Total" in text) == (layout == "sectioned")


@pytest.mark.skipif(find_tesseract() is None, reason="Tesseract OCR not installed")
def test_scanned_bill_has_no_text_layer_and_needs_ocr(bill, tmp_path):
    pdf = tmp_path / "b.pdf"
    write_pdf(bill, pdf, "simple", random.Random(1))
    make_scanned(pdf, random.Random(2))
    out = extract_text(pdf)
    assert out.ocr_pages == out.pages >= 1
    # OCR garbles some labels and grid lines, but the amounts must come through
    found = sum(f"{li.amount:,.2f}" in out.text for li in bill.line_items)
    assert found / len(bill.line_items) >= 0.9


def test_patient_id_and_mobile_are_masked():
    out = mask_pii("Final Bill No: IPD/2026/00003 UHID843053\nPatient Name: Gautam Y   Mobile: 9401796988")
    assert "843053" not in out.text and "9401796988" not in out.text and "Gautam" not in out.text
    assert "IPD/2026/00003" in out.text  # the bill number is not personal data


def truth_dict(bill):
    return bill.model_dump(mode="json")


def test_perfect_prediction_scores_perfectly(bill):
    t = truth_dict(bill)
    s = summarise([{**score_bill(t, copy.deepcopy(t)), "latency_ms": 1000, "tokens": 100, "attempts": 1}])
    for k in ("item_recall", "item_precision", "amount_exact", "totals_exact",
              "bills_fully_correct", "non_payable_f1"):
        assert s[k] == 1.0, k


def test_missing_item_and_wrong_amount_are_penalised(bill):
    t = truth_dict(bill)
    p = copy.deepcopy(t)
    p["line_items"].pop()                       # LLM skipped a line
    p["line_items"][1]["amount"] += 100         # and misread an amount
    s = score_bill(t, p)
    assert s["matched"] == s["truth_items"] - 1
    assert s["amount_exact"] < s["matched"]
    assert s["bill_perfect"] == 0


def test_alignment_handles_repeated_daywise_lines():
    t = [{"description": "INJ PCM 1G IV", "amount": 300.0}] * 3
    p = [{"description": "INJ PCM 1G IV", "amount": 300.0}] * 2
    pairs = align(t, p)
    assert sum(1 for _, x in pairs if x) == 2  # each extracted line used only once


def test_failed_extraction_counts_as_zero(bill):
    s = summarise([score_bill(truth_dict(bill), None)])
    assert s["extraction_success_rate"] == 0.0 and s["item_recall"] == 0.0

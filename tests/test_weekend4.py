"""Tests for harder bills (layouts, scans), patient-ID masking and the evaluation scorer."""
import copy
import json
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


# --- LLM client edge cases (no network: _post is replaced by canned responses) ---
import httpx

from claimcheck.extract import ExtractionError, extract_bill
from claimcheck.llm import GroqClient, LLMAuthError, LLMResponse, LLMUnavailableError


class CannedGroq(GroqClient):
    def __init__(self, response: httpx.Response):
        super().__init__(api_key="test")
        self.response = response

    def _post(self, system, user):
        return self.response


def test_groq_json_validate_failure_is_returned_not_raised():
    resp = httpx.Response(400, json={"error": {"code": "json_validate_failed",
                                               "failed_generation": '{"bill_number": '}})
    out = CannedGroq(resp).complete_json("s", "u")
    assert out.finish_reason == "invalid_json" and out.text == '{"bill_number": '


def test_groq_bad_key_raises_auth_error():
    with pytest.raises(LLMAuthError):
        CannedGroq(httpx.Response(401, json={"error": {"code": "invalid_api_key"}})).complete_json("s", "u")


def test_groq_optional_tuning_knobs(monkeypatch):
    monkeypatch.delenv("GROQ_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("GROQ_MAX_TOKENS", raising=False)
    payload = CannedGroq(httpx.Response(200))._payload("s", "u")  # tuned defaults
    assert payload["reasoning_effort"] == "low" and payload["max_completion_tokens"] == 16000
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "none")
    monkeypatch.setenv("GROQ_MAX_TOKENS", "8000")
    payload = CannedGroq(httpx.Response(200))._payload("s", "u")
    assert "reasoning_effort" not in payload and payload["max_completion_tokens"] == 8000


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def complete_json(self, system, user):
        self.prompts.append(user)
        return self.replies.pop(0)


def test_cut_off_answer_gets_specific_feedback_and_retry(bill):
    good = json.dumps(truth_dict(bill))
    llm = ScriptedLLM([LLMResponse(text=good[:50], model="f", finish_reason="length"),
                       LLMResponse(text=good, model="f")])
    assert extract_bill("text", llm).attempts == 2
    assert "cut off" in llm.prompts[1]


def test_extraction_error_keeps_last_reply():
    llm = ScriptedLLM([LLMResponse(text="{}", model="f") for _ in range(3)])
    with pytest.raises(ExtractionError) as e:
        extract_bill("text", llm)
    assert e.value.last_reply == "{}"


def test_groq_network_failure_becomes_unavailable(monkeypatch):
    monkeypatch.setattr("claimcheck.llm.time.sleep", lambda s: None)  # don't actually wait

    class Offline(GroqClient):
        def _post(self, system, user):
            raise httpx.ConnectError("getaddrinfo failed")

    with pytest.raises(LLMUnavailableError):
        Offline(api_key="test").complete_json("s", "u")


def test_groq_quota_exhausted_becomes_unavailable(monkeypatch):
    monkeypatch.setattr("claimcheck.llm.time.sleep", lambda s: None)
    with pytest.raises(LLMUnavailableError):
        CannedGroq(httpx.Response(429, headers={"retry-after": "1"}, text="TPD")).complete_json("s", "u")


def test_payout_scoring_exact_when_extraction_is_perfect(bill):
    t = truth_dict(bill)
    row = score_bill(t, copy.deepcopy(t), sum_insured=300000)
    assert row["payout_exact"] == 1 and row["payout_abs_error"] == 0
    s = summarise([{**row, "latency_ms": 1, "tokens": 1, "attempts": 1}])
    assert s["payout_exact"] == 1.0 and s["payout_mean_abs_error_rs"] == 0


def test_payout_scoring_measures_rupee_cost_of_a_missed_non_payable(bill):
    """If the matcher misses a non-payable item, the estimate pays it: the error is visible in rupees."""
    t = truth_dict(bill)
    pred = copy.deepcopy(t)
    k = next(i for i, li in enumerate(pred["line_items"]) if li["payable_status"] == "non_payable")
    pred["line_items"][k]["payable_status"] = "payable"
    row = score_bill(t, pred, sum_insured=1000000)
    assert row["payout_exact"] == 0 and row["payout_abs_error"] > 0
    assert row["payout_got"] > row["payout_expected"]   # we would over-promise the patient

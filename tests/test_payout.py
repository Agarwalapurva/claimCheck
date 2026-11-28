"""Payout engine tests. Every expected number is worked out by hand in the comments,
so a reader can check the policy maths without running the code."""
import copy
import random
from datetime import date, timedelta
from decimal import Decimal

import pytest
from faker import Faker

from claimcheck.payout import compute_payout, load_policy
from claimcheck.schemas import Bill, ItemCategory, LineItem, PayableStatus
from scripts.generate_bills import load_non_payable, make_bill
from tests.test_generator import ROOT

C, S = ItemCategory, PayableStatus
D = Decimal


def line(desc, cat, qty, rate, status=S.PAYABLE, ref=None):
    if cat == C.ROOM:
        status = S.SUBJECT_TO_LIMIT
    return LineItem(description=desc, category=cat, quantity=qty, rate=rate, amount=qty * rate,
                    payable_status=status, reference_item=ref)


def make(items, discount=0.0, days=None):
    gross = sum(i.amount for i in items)
    room = next((i for i in items if i.category == C.ROOM), None)
    days = days or (int(room.quantity) if room else 1)
    return Bill(bill_number="T1", hospital_name="H", patient_name="[NAME]",
                admission_date=date(2026, 1, 1), discharge_date=date(2026, 1, 1) + timedelta(days=days),
                room_type="Ward", room_rent_per_day=room.rate if room else 1.0, line_items=items,
                gross_total=gross, discount=discount, net_payable=gross - discount)


def test_room_above_limit_triggers_proportionate_deduction_except_pharmacy():
    # SI 3 lakh: room limit = min(2% = 6,000, max 5,000) = 5,000/day. Actual 8,000 -> ratio 0.625
    bill = make([line("Room Rent - Private", C.ROOM, 4, 8000),         # 32,000 -> 5,000 x 4 = 20,000
                 line("Nursing Charges", C.NURSING, 4, 1000),          # 4,000 x 0.625 = 2,500
                 line("Consultant Visit", C.DOCTOR, 5, 1500),          # 7,500 x 0.625 = 4,687.50
                 line("Inj. Ceftriaxone 1g", C.PHARMACY, 20, 100),     # 2,000 exempt -> 2,000
                 line("Gloves", C.CONSUMABLE, 1, 500, S.NON_PAYABLE, "gloves")])  # 0
    r = compute_payout(bill, 300000)
    assert r.eligible_room_per_day == D("5000.00") and r.proportion_ratio == D("0.625")
    assert [i.admissible for i in r.items] == [D("20000.00"), D("2500.00"), D("4687.50"), D("2000.00"), D(0)]
    assert r.admissible_total == D("29187.50")
    assert r.co_payment == D("1459.38")                  # 5% of 29,187.50 = 1,459.375 -> round half up
    assert r.estimated_payout == D("27728.12")
    assert r.deductions_by_reason == {"Non-payable items": D("500.00"),
                                      "Room rent above limit": D("12000.00"),
                                      "Proportionate deduction": D("4312.50"),
                                      "Co-payment": D("1459.38")}
    assert sum(r.deductions_by_reason.values()) == r.patient_pays == D("18271.88")


def test_room_within_limit_only_copay():
    # SI 5 lakh: limit min(10,000, 5,000) = 5,000; rent 3,000 is fine -> ratio 1
    r = compute_payout(make([line("Room Rent - General Ward", C.ROOM, 2, 3000),
                             line("CBC", C.INVESTIGATION, 1, 1000)]), 500000)
    assert r.proportion_ratio == 1
    assert r.admissible_total == D("7000.00") and r.co_payment == D("350.00")
    assert r.estimated_payout == D("6650.00")
    assert r.deductions_by_reason == {"Co-payment": D("350.00")}


def test_one_day_stay_at_minimum_sum_insured():
    # SI 50,000: limit = 2% = 1,000/day. Rent 2,000 -> ratio 0.5
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000), line("Doctor", C.DOCTOR, 1, 1000)]), 50000)
    assert r.eligible_room_per_day == D("1000.00")
    assert [i.admissible for i in r.items] == [D("1000.00"), D("500.00")]
    assert r.estimated_payout == D("1425.00")           # 1,500 - 5% (75)


def test_bill_discount_is_shared_pro_rata():
    # gross 7,000, discount 700 -> every item at 90%: room 5,400, CBC 900
    r = compute_payout(make([line("Room Rent", C.ROOM, 2, 3000), line("CBC", C.INVESTIGATION, 1, 1000)],
                            discount=700), 500000)
    assert [i.billed for i in r.items] == [D("5400.00"), D("900.00")]
    assert r.discount == D("700.00") and r.net_billed == D("6300.00")
    assert r.estimated_payout == D("5985.00")            # 6,300 - 315
    assert "Bill discount" not in str(r.deductions_by_reason)  # nobody pays it, so not a deduction


def test_all_items_non_payable_pays_nothing():
    r = compute_payout(make([line("Gloves", C.CONSUMABLE, 1, 500, S.NON_PAYABLE, "gloves"),
                             line("Admission Kit", C.MISC, 1, 800, S.NON_PAYABLE, "admission kit")]), 300000)
    assert r.estimated_payout == 0 and r.co_payment == 0
    assert r.patient_pays == D("1300.00")


def test_icu_uses_its_own_limit_and_does_not_set_the_ratio():
    # SI 1 lakh: room limit 2,000/day, ICU limit min(5,000, 10,000) = 5,000/day
    r = compute_payout(make([line("ICU Charges", C.ROOM, 2, 8000),          # 5,000 x 2 = 10,000
                             line("Room Rent - General Ward", C.ROOM, 1, 2000),  # within limit
                             line("Doctor", C.DOCTOR, 1, 3000)], days=3), 100000)   # ratio 1 -> 3,000
    assert r.eligible_icu_per_day == D("5000.00") and r.proportion_ratio == 1
    assert [i.admissible for i in r.items] == [D("10000.00"), D("2000.00"), D("3000.00")]
    assert r.items[0].group == "ICU above limit"
    assert r.estimated_payout == D("14250.00")           # 15,000 - 750


def test_payout_capped_at_sum_insured():
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 1000),
                             line("Surgery", C.PROCEDURE, 1, 100000)]), 50000)
    assert r.admissible_total == D("101000.00")          # after co-pay: 95,950
    assert r.estimated_payout == D("50000.00") and r.sum_insured_cap == D("45950.00")
    assert r.deductions_by_reason["Above sum insured"] == D("45950.00")


def test_maximum_sum_insured_hits_absolute_cap():
    # SI 10 lakh: 2% = 20,000 but the cap is 5,000/day
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 5000)]), 1000000)
    assert r.eligible_room_per_day == D("5000.00") and r.proportion_ratio == 1


def test_limits_come_from_the_policy_file_not_the_code():
    policy = copy.deepcopy(load_policy())
    policy["co_payment_pct"] = 10
    policy["proportionate_deduction"]["exempt_categories"] = []
    bill = make([line("Room Rent", C.ROOM, 1, 2000), line("Tablets", C.PHARMACY, 1, 1000)])
    r = compute_payout(bill, 50000, policy)
    assert r.items[1].admissible == D("500.00")          # pharmacy no longer exempt -> x 0.5
    assert r.co_payment == D("150.00")                   # 10% of 1,500


def test_invalid_inputs_are_rejected():
    bill = make([line("Room Rent", C.ROOM, 1, 2000)])
    with pytest.raises(ValueError, match="outside"):
        compute_payout(bill, 10000)
    bill.line_items[0].payable_status = None
    with pytest.raises(ValueError, match="matcher"):
        compute_payout(bill, 300000)


def test_deductions_always_add_up_on_generated_bills():
    """Invariant on 30 random synthetic bills: payout + deductions == what the patient owes."""
    nonpay = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    Faker.seed(11)
    fake, rng = Faker("en_IN"), random.Random(11)
    for i in range(30):
        bill = make_bill(i, rng, fake, nonpay)
        r = compute_payout(bill, rng.choice([50000, 200000, 500000, 1000000]))
        assert r.estimated_payout + sum(r.deductions_by_reason.values()) == r.net_billed
        assert 0 <= r.estimated_payout <= r.sum_insured
        assert all(0 <= it.admissible <= it.billed for it in r.items)


def test_pipeline_returns_payout_when_sum_insured_given(tmp_path):
    """File -> fake LLM -> real matcher (BM25 only) -> payout, end to end without an API key."""
    from claimcheck.match import Matcher
    from claimcheck.pipeline import run_pipeline
    from scripts.generate_bills import write_pdf
    from tests.test_weekend2 import FakeLLM, truth_json

    nonpay = load_non_payable(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    Faker.seed(4)
    bill = make_bill(1, random.Random(4), Faker("en_IN"), nonpay)
    pdf = tmp_path / "bill.pdf"
    write_pdf(bill, pdf)
    matcher = Matcher(ROOT / "data" / "reference" / "irdai_non_payable_items.csv")
    result = run_pipeline(pdf, FakeLLM([truth_json(bill)]), matcher, sum_insured=300000)
    assert result.payout is not None
    assert result.payout.estimated_payout + sum(result.payout.deductions_by_reason.values()) \
        == result.payout.net_billed
    assert run_pipeline(pdf, FakeLLM([truth_json(bill)]), matcher).payout is None  # no SI -> no payout


def test_caveats_come_with_every_estimate():
    r = compute_payout(make([line("Room Rent", C.ROOM, 1, 2000)]), 300000)
    assert r.caveats == load_policy()["report_caveats"]
    text = " ".join(r.caveats)
    assert "not a claim decision" in text and "differential billing" in text


def test_policy_file_matches_2024_25_wording():
    """Guard the numbers re-checked against New India UIN NIAHLIP25044V022425 on 2026-11-28."""
    p = load_policy()
    assert (p["room_rent"]["pct_of_sum_insured"], p["room_rent"]["max_per_day"]) == (2, 5000)
    assert (p["icu"]["pct_of_sum_insured"], p["icu"]["max_per_day"]) == (5, 10000)
    assert p["co_payment_pct"] == 5
    assert p["proportionate_deduction"]["exempt_categories"] == ["pharmacy"]  # "cost of medicines"
    assert p["sub_limits"]["cataract"]["max_per_eye_per_policy_year"] == 40000
    assert p["ambulance_max_per_hospitalisation"] == 2000
    assert any("NIAHLIP25044V022425" in s["name"] for s in p["sources"])

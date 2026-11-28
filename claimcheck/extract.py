"""Step 3: turn messy bill text into a validated Bill, using an LLM.

How it works:
  1. We send the LLM the bill text plus a strict description of the JSON we want.
  2. Pydantic validates the reply against the Bill schema. The schema also checks the
     maths (quantity x rate = amount, items add up to the gross total).
  3. If validation fails, we send the error back to the LLM and ask it to fix the JSON.
     After MAX_ATTEMPTS failures we give up with an ExtractionError.
The LLM never decides what is payable; that comes later from rules and matching.
"""
import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from claimcheck.llm import LLMClient, LLMResponse
from claimcheck.schemas import Bill, ItemCategory

MAX_ATTEMPTS = 3

SYSTEM_PROMPT = f"""You extract data from Indian hospital bills.
Return ONLY a JSON object with exactly these keys:
  bill_number (string), hospital_name (string), patient_name (string),
  admission_date (YYYY-MM-DD), discharge_date (YYYY-MM-DD),
  room_type (string), room_rent_per_day (number),
  line_items (list of objects with: description, category, quantity, rate, amount),
  gross_total (number), discount (number, 0 if none), net_payable (number).
category must be one of: {", ".join(c.value for c in ItemCategory)}. Meanings:
  room = ward / room rent; icu = ICU / ICCU / intensive care bed charges;
  nursing = nursing charges; doctor = consultant, surgeon, specialist or visit fees;
  investigation = lab tests, imaging, ECG and other diagnostics;
  pharmacy = medicines and drugs of any form: tablets, capsules, injections, syrups and
    IV fluids (e.g. NS / normal saline, RL, DNS, IVF);
  consumable = disposable supplies and kits: syringes, gloves, gauze, cannula, infusion sets;
  procedure = surgery, OT, procedures and therapies; misc = anything else.
Rules:
- Copy each line item's description exactly as written on the bill.
- Numbers must be plain numbers without commas or currency symbols.
- Include every billed line item, in order, across ALL pages.
- Do NOT include as items: section headings (e.g. PHARMACY), "Sub Total" rows,
  Gross Total / Discount / Net Payable rows, or repeated column headers on later pages.
- Ignore Date and Code columns; use only description, quantity, rate and amount.
- If the same item appears on several lines (e.g. one line per day), keep every line.
- If a value is masked like [NAME], copy the placeholder as it is.
- Do not invent values that are not on the bill."""


class ExtractionError(Exception):
    def __init__(self, message: str, last_reply: str = ""):
        super().__init__(message)
        self.last_reply = last_reply  # the model's final raw answer, kept for diagnosing failures


@dataclass
class ExtractionResult:
    bill: Bill
    attempts: int
    calls: list[LLMResponse] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.calls)

    @property
    def total_latency_ms(self) -> float:
        return sum(c.latency_ms for c in self.calls)


def extract_bill(text: str, llm: LLMClient) -> ExtractionResult:
    calls: list[LLMResponse] = []
    user_msg = f"Bill text:\n\n{text}"
    last_error = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if last_error:
            user_msg = (f"Bill text:\n\n{text}\n\nYour previous JSON was invalid:\n{last_error}\n"
                        "Return corrected JSON only.")
        response = llm.complete_json(SYSTEM_PROMPT, user_msg)
        calls.append(response)
        if response.finish_reason == "length":
            last_error = ("Your answer was cut off by the length limit. Return the complete JSON, "
                          "compactly, with no extra text.")
            continue
        try:
            data = json.loads(response.text)
            bill = Bill.model_validate(data)
            return ExtractionResult(bill=bill, attempts=attempt, calls=calls)
        except json.JSONDecodeError as e:
            last_error = f"Not valid JSON: {e}"
        except ValidationError as e:
            last_error = str(e)[:2000]  # keep the feedback short

    raise ExtractionError(f"Failed after {MAX_ATTEMPTS} attempts. Last error: {last_error}",
                          last_reply=calls[-1].text if calls else "")

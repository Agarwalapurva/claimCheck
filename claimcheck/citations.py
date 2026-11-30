"""Citation enforcement: a quote from the policy counts only if it is really there.

A citation passes only when
  1. the clause ID exists in the parsed wording, and
  2. the quoted words appear, in order, inside THAT clause (after normalising case,
     whitespace, quote marks and dashes; nothing else is forgiven), and
  3. the quote is long enough to mean something (>= MIN_WORDS words; "the" is not a citation),
     unless it is the WHOLE clause (an Annexure item such as "GLOVES" is one word).
Otherwise the report must say NOT_FOUND instead of showing the citation. This is the
same rule as for numbers: the system never invents what the source does not say.
"""
import re
from dataclasses import dataclass

from claimcheck.clauses import Clause

MIN_WORDS = 3
NOT_FOUND = "Not found in policy wording"
_SAME = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-", " ": " "})


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_SAME).lower()).strip()


@dataclass
class CitationCheck:
    ok: bool
    clause_id: str
    quote: str
    reason: str          # why it failed ("" when ok)

    @property
    def display(self) -> str:
        return f'cl. {self.clause_id}: "{self.quote}"' if self.ok else NOT_FOUND


def check_citation(clauses: dict[str, Clause] | list[Clause], clause_id: str, quote: str) -> CitationCheck:
    by_id = clauses if isinstance(clauses, dict) else {c.id: c for c in clauses}
    clause = by_id.get(clause_id)
    if clause is None:
        return CitationCheck(False, clause_id, quote, f"no clause {clause_id!r} in the wording")
    q = normalise(quote)
    whole = q in (normalise(clause.text), normalise(clause.title))
    if len(q.split()) < MIN_WORDS and not whole:
        return CitationCheck(False, clause_id, quote, f"quote shorter than {MIN_WORDS} words")
    if q not in normalise(f"{clause.title} {clause.text}"):
        return CitationCheck(False, clause_id, quote, f"quote does not appear in clause {clause_id}")
    return CitationCheck(True, clause_id, quote, "")

# Reference data sources

## irdai_non_payable_items.csv
IRDAI, *Modification Guidelines on Standardization in Health Insurance*, circular dated
27 September 2019, Annexure I (the same lists appear as Annexure A in Arogya Sanjeevani wordings).

| List | Meaning | Items |
|---|---|---|
| I | Not covered (optional cover may be offered by some policies; not in Arogya Sanjeevani) | 68 |
| II | Included in room charges; hospitals should not bill separately | 37 |
| III | Included in procedure charges | 23 |
| IV | Included in cost of treatment | 18 |

- Copy of the circular used: https://www.paramounttpa.com/Home/Download/Modification_Guidelines_on_Standardzation.pdf
- Official source: irdai.gov.in (circulars section) — download and keep a copy in `data/private/`.

`canonical_item` follows the circular's wording (lower-cased). `aliases` and `bill_category`
are ours: common ways the item appears on hospital bills, used for matching and synthetic bills.

## arogya_sanjeevani_limits.yaml
See the `sources` block inside the file (policy wording clause numbers included).

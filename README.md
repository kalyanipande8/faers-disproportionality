# FAERS disproportionality analysis, and why the naive reading breaks

Signal detection on spontaneous adverse event reports — PRR, ROR, and the WHO
information component — built so that every method is **scored against a known
truth** rather than demonstrated on a case where it happens to work.

```bash
pip install -r requirements.txt
python scripts/run_analysis.py                    # synthetic, known truth
python scripts/fetch_openfda.py --drug atorvastatin --count-mode   # real data
pytest -q
```

## The problem

A spontaneous reporting database has **no denominator**. Nobody counts the people
who took a drug and were fine. So a disproportionality statistic compares a
drug's *share* of one event against every other drug's share of it, which means
it is not a risk, not an incidence, and not comparable across drugs with
different reporting cultures. Three things then break the naive reading, and this
repo measures all three instead of describing them.

## Results

Synthetic FAERS extract: 600,000 exposures, ~37,000 reports, 11 drugs across 4
indications, 14 events, 4 genuinely causal drug-event pairs.

### 1. Confounding by indication inverts the answer

A drug used in heart failure looks associated with acute kidney injury because
heart failure causes acute kidney injury. No causal effect is required.

| Drug / event | True? | Crude ROR | Stratified by indication | Active comparator |
|---|:--:|---:|---:|---:|
| cardiozol / acute kidney injury | no | **5.47** | 2.26 | 2.39 |
| glucoren / hypoglycaemia | no | **6.32** | 1.19 | 1.17 |
| rheumacept / serious infection | no | **6.30** | 1.37 | 1.37 |
| venafex / acute kidney injury | no | 1.58 | 0.48 | 0.42 |
| cardiozol / arrhythmia | no | 1.98 | 0.75 | 0.79 |
| **venafex / hepatic failure** | **yes** | 2.17 | **8.17** | **8.92** |
| **sugartrol / pancreatitis** | **yes** | 6.69 | 3.70 | 3.84 |
| **immunarex / interstitial lung disease** | **yes** | 4.99 | 3.38 | 3.38 |
| **angiovex / angioedema** | **yes** | 5.19 | 2.35 | 2.32 |

Read the `venafex / hepatic failure` row. Its crude ROR is 2.17, lower than five
spurious pairs above it; stratified, it is **8.17**, the strongest real signal in
the database. The crude statistic did not merely add false positives — it
**ranked a genuine hepatotoxicity signal below five artefacts**. Ranking by crude
disproportionality would have sent reviewers to the wrong drug, which is a
materially worse failure than a long candidate list.

### 2. Publicity alone multiplies the statistic

The notoriety pair has a **true effect multiplier of 1.0** — no causal effect
whatsoever. A publicised safety concern in 2020 changed nothing about the drug,
only about who bothered to report:

| Period | Reports | ROR | ROR lower bound | IC025 |
|---|---:|---:|---:|---:|
| before 2020 | 873 | 2.98 | 2.70 | 0.73 |
| 2020 onward | 1,532 | **10.38** | 9.30 | 1.09 |

A reviewer watching this pair over time would see the signal strengthening and a
confidence interval tightening around it. Both are artefacts.

### 3. Stratification fixes confounding but not reporting bias

The notoriety pair remains elevated at 2.26 after stratifying by indication,
despite having no true effect. Stratification addresses *who receives the drug*;
notoriety bias is about *which events get written down*, and no amount of
covariate adjustment touches it. This limit is pinned as a test
(`test_stratification_does_not_fix_reporting_bias`), because it is the one that
gets forgotten once the adjusted table looks reassuring.

### 4. Screening is sensitive and very imprecise

| Criterion | Flagged | True positives | False positives | Sensitivity | Specificity | PPV |
|---|---:|---:|---:|---:|---:|---:|
| IC025 > 0 (WHO-UMC) | 35 | 4 | 31 | 1.00 | 0.78 | **0.11** |
| PRR ≥ 2, χ² ≥ 4 (MHRA) | 17 | 4 | 13 | 1.00 | 0.91 | **0.24** |
| ROR lower bound > 1 | 35 | 4 | 31 | 1.00 | 0.78 | **0.11** |

Every rule found all four real signals. Every rule also produced four to eight
false positives for each one. A positive predictive value of 0.11 to 0.24 is not
a defect in the implementation — it is what disproportionality screening is, and
it is why these methods generate hypotheses for review rather than conclusions.
The MHRA criterion buys roughly double the precision at no cost in sensitivity
here, which is a reasonable argument for preferring it as a first pass.

### 5. The Weber effect makes the window a choice

Reports per drug-year rise from launch, peak around years 3–4, and halve by year
10. The same pair computed over 2015–2018 and over 2020–2024 gives different
answers with no change in the drug. Any analysis that does not state its window
is not reproducible.

## Running on real FAERS

`scripts/fetch_openfda.py` works against the live openFDA API with no
credentials. Two pitfalls are handled in `faers/openfda.py` because they corrupt
counts before any statistic is computed:

- **Name fragmentation.** One product appears as brand name, generic name,
  misspellings, and combinations. `normalise_drug_names` does the minimum;
  serious work needs RxNorm. Counting raw `medicinalproduct` strings splits one
  drug into fifteen.
- **Concomitant medications.** FAERS lists every drug the patient was taking.
  Counting them as exposures attributes each event to all of them.
  `primary_suspect_only` keeps `drugcharacterization == "1"`.

`iter_reports` raises rather than truncating when openFDA's 25,000-record skip
limit is hit, so a partial pull cannot be mistaken for a complete one.

The synthetic generator exists because openFDA gives no ground truth: with real
data you can compute a PRR but you cannot score it. Both paths produce the same
columns, so every estimator runs unchanged on either.

## Known limitations

- The generator's confounding runs through a single recorded variable
  (indication), so stratification can fully address it. Real confounding by
  indication runs through severity, comorbidity, and channelling, most of which
  are not recorded in FAERS at all. The synthetic result is therefore an
  optimistic bound on how well adjustment can do.
- The Mantel-Haenszel interval is an approximation, not the full
  Robins-Breslow-Greenland variance.
- No MedDRA hierarchy. Real screens aggregate preferred terms into high-level
  terms and system organ classes, which changes both counts and multiplicity.
- No multiplicity correction across the thousands of pairs a real screen tests.
- Four true signals is a small truth set for estimating sensitivity.

## Layout

```
src/faers/simulate.py            generator with KNOWN_TRUTH and the three biases
src/faers/disproportionality.py  PRR, ROR, IC, Mantel-Haenszel, active comparator
src/faers/openfda.py             live API client, name and suspect-role handling
scripts/run_analysis.py          full synthetic analysis, scored against truth
scripts/fetch_openfda.py         real openFDA pull
tests/                           statistics against hand-computed values,
                                 plus each claimed bias pinned as a test
```

MIT licensed.

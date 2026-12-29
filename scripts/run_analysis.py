#!/usr/bin/env python3
"""Run the disproportionality analysis and score it against the known truth.

    python scripts/run_analysis.py --exposures 1200000

Produces, in results/:
  signal_table.csv          every drug-event pair with PRR, ROR, IC
  screening_performance.csv sensitivity and specificity of each screening rule
  confounding_by_indication.csv  crude vs stratified vs active-comparator
  notoriety_bias.csv        the same pair before and after publicity
  weber_effect.csv          reporting intensity by years since launch
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faers.disproportionality import (  # noqa: E402
    active_comparator_ror,
    mantel_haenszel_ror,
    screen,
    signal_table,
)
from faers.simulate import (  # noqa: E402
    DRUGS,
    EXPECTED_CONFOUNDED,
    KNOWN_TRUTH,
    ReportingParams,
    simulate_reports,
    truth_table,
)


def score_screening(table: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity and specificity of each screening rule against the truth."""
    rows = []
    for criterion in ("ic025", "prr", "ror"):
        flagged = screen(table, criterion)
        flagged_pairs = set(zip(flagged["drug"], flagged["event"]))
        true_pairs = set(KNOWN_TRUTH)
        assessable = table[table["assessable"] == 1]
        all_pairs = set(zip(assessable["drug"], assessable["event"]))

        tp = len(flagged_pairs & true_pairs)
        fn = len(true_pairs & all_pairs) - tp
        fp = len(flagged_pairs - true_pairs)
        tn = len(all_pairs - flagged_pairs - true_pairs)

        confounded = set(EXPECTED_CONFOUNDED)
        rows.append(
            {
                "criterion": criterion,
                "flagged": len(flagged_pairs),
                "true_positives": tp,
                "false_negatives": fn,
                "false_positives": fp,
                "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
                "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
                "ppv": tp / (tp + fp) if (tp + fp) else np.nan,
                "confounded_pairs_flagged": len(flagged_pairs & confounded),
            }
        )
    return pd.DataFrame(rows)


def confounding_analysis(reports: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Crude vs indication-stratified vs active comparator, for confounded pairs."""
    indexed = table.set_index(["drug", "event"])
    rows = []
    pairs = list(EXPECTED_CONFOUNDED) + list(KNOWN_TRUTH)
    for drug, event in pairs:
        if (drug, event) not in indexed.index:
            continue
        crude = indexed.loc[(drug, event)]
        mh = mantel_haenszel_ror(reports, drug, event, by="indication")

        indication = DRUGS[drug][0]
        same_indication = [
            d for d in DRUGS if DRUGS[d][0] == indication and d != drug
        ]
        comp = (
            active_comparator_ror(reports, drug, same_indication[0], event)
            if same_indication
            else {"ror": np.nan, "ror_lo": np.nan, "ror_hi": np.nan, "comparator": None}
        )

        rows.append(
            {
                "drug": drug,
                "event": event,
                "indication": indication,
                "true_signal": int((drug, event) in KNOWN_TRUTH),
                "n_reports": int(crude["a"]),
                "crude_ror": float(crude["ror"]),
                "crude_ror_lo": float(crude["ror_lo"]),
                "mh_ror_by_indication": mh["mh_ror"],
                "mh_ror_lo": mh["mh_lo"],
                "active_comparator": comp["comparator"],
                "comparator_ror": comp["ror"],
                "comparator_ror_lo": comp["ror_lo"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exposures", type=int, default=1_200_000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    params = ReportingParams()
    print("1. Simulating exposures, events, and the reporting filter")
    reports = simulate_reports(args.exposures, seed=args.seed, params=params)
    print(f"   {len(reports):,} reports on {reports['drug'].nunique()} drugs")

    print("\n2. Crude disproportionality")
    table = signal_table(reports)
    table = table.merge(truth_table(), on=["drug", "event"], how="left")
    table.to_csv(args.out / "signal_table.csv", index=False)
    top = table[table["assessable"] == 1].head(12)
    print(
        top[["drug", "event", "a", "prr", "ror", "ic025", "true_signal", "confounded_by_indication"]]
        .round(3)
        .to_string(index=False)
    )

    print("\n3. Screening performance against the known truth")
    perf = score_screening(table, truth_table())
    perf.to_csv(args.out / "screening_performance.csv", index=False)
    print(perf.round(3).to_string(index=False))

    print("\n4. Confounding by indication: crude vs stratified vs active comparator")
    conf = confounding_analysis(reports, table)
    conf.to_csv(args.out / "confounding_by_indication.csv", index=False)
    print(
        conf[
            [
                "drug",
                "event",
                "true_signal",
                "n_reports",
                "crude_ror",
                "mh_ror_by_indication",
                "comparator_ror",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print("\n5. Notoriety bias: the same pair before and after publicity")
    nd, ne = params.notoriety_pair
    rows = []
    for label, subset in (
        ("before", reports[reports["year"] < params.notoriety_year]),
        ("after", reports[reports["year"] >= params.notoriety_year]),
    ):
        t = signal_table(subset)
        hit = t[(t["drug"] == nd) & (t["event"] == ne)]
        if len(hit):
            r = hit.iloc[0]
            rows.append(
                {
                    "period": label,
                    "drug": nd,
                    "event": ne,
                    "a": int(r["a"]),
                    "ror": float(r["ror"]),
                    "ror_lo": float(r["ror_lo"]),
                    "ic025": float(r["ic025"]),
                }
            )
    notoriety = pd.DataFrame(rows)
    notoriety.to_csv(args.out / "notoriety_bias.csv", index=False)
    print(notoriety.round(3).to_string(index=False))
    print(
        f"   true multiplier for this pair: "
        f"{KNOWN_TRUTH.get(params.notoriety_pair, 1.0)} (1.0 means no real effect)"
    )

    print("\n6. Weber effect: reports per drug-year by time on market")
    reports = reports.copy()
    reports["years_since_launch"] = reports["year"] - reports["drug"].map(
        {d: DRUGS[d][1] for d in DRUGS}
    )
    weber = (
        reports.groupby("years_since_launch")
        .size()
        .rename("reports")
        .reset_index()
        .query("years_since_launch >= 0")
    )
    weber["per_drug_year"] = weber["reports"] / reports["drug"].nunique()
    weber.to_csv(args.out / "weber_effect.csv", index=False)
    print(weber.head(12).round(1).to_string(index=False))

    print(f"\nWrote tables to {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fetch real FAERS reports from openFDA and run the same analysis on them.

openFDA needs no credentials, so this runs for real:

    python scripts/fetch_openfda.py --drug atorvastatin --max-records 5000

Set OPENFDA_API_KEY to raise the rate limit. The output frame has the same
columns as the synthetic generator, so every estimator in ``faers.disproportionality``
runs on it unchanged.

Note: a single-drug pull cannot produce a disproportionality statistic, because
the comparator is "all other drugs". Use ``--count-mode`` to get the server-side
counts needed for a real 2x2, which is one request instead of thousands.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faers.openfda import (  # noqa: E402
    count_by,
    flatten_reports,
    iter_reports,
    normalise_drug_names,
    primary_suspect_only,
    total_matching,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drug", required=True, help="generic or brand name")
    ap.add_argument("--event", default=None, help="MedDRA preferred term, optional")
    ap.add_argument("--max-records", type=int, default=5000)
    ap.add_argument("--count-mode", action="store_true", help="server-side counts only")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    search = f'patient.drug.openfda.generic_name:"{args.drug}"'
    if args.event:
        search += f' AND patient.reaction.reactionmeddrapt:"{args.event}"'

    total = total_matching(search)
    print(f"openFDA reports matching {search}: {total:,}")
    if total == 0:
        print("No matches. Check the generic name; brand names often need the "
              "brand_name field instead.")
        return

    if args.count_mode:
        counts = count_by("patient.reaction.reactionmeddrapt.exact", search=search)
        counts.to_csv(args.out / f"openfda_counts_{args.drug}.csv", index=False)
        print(counts.head(20).to_string(index=False))
        print(f"\nWrote {args.out / f'openfda_counts_{args.drug}.csv'}")
        return

    records = list(iter_reports(search, max_records=args.max_records))
    print(f"Fetched {len(records):,} reports")

    frame = flatten_reports(records)
    frame = primary_suspect_only(frame)
    frame = normalise_drug_names(frame)
    print(f"After primary-suspect filter and name normalisation: {len(frame):,} rows")

    path = args.out / f"openfda_{args.drug}.csv"
    frame.to_csv(path, index=False)
    print(f"Wrote {path}")
    print(
        "\nReminder: a disproportionality statistic needs the whole database as "
        "its comparator. A single-drug pull gives you the 'a' and 'b' cells only."
    )


if __name__ == "__main__":
    main()

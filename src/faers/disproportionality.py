"""Disproportionality statistics, and the stratified versions that survive
confounding by indication.

Every statistic here is computed from the same 2x2 table:

                      event E      not E
    drug D              a            b
    other drugs         c            d

- **PRR** = [a/(a+b)] / [c/(c+d)], the proportional reporting ratio used by the
  MHRA and the EMA.
- **ROR** = ad/bc, the reporting odds ratio, which is what you want when the
  event is a large share of a drug's reports.
- **IC** is the Bayesian information component used by the WHO Uppsala Monitoring
  Centre, with a shrinkage prior that stops a 2-report pair from topping the
  table. IC025, the lower bound, is the screening criterion.

The honest part of this module is ``mantel_haenszel_ror``. A crude statistic
cannot distinguish a drug that causes an event from a drug prescribed to people
who get that event anyway. Stratifying by indication, or comparing against an
active comparator with the same indication, is the only way to tell the
difference from reports alone, and even then only for confounders that were
recorded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MIN_REPORTS = 3  # pairs below this are not assessable; reported, never ranked


def contingency(reports: pd.DataFrame, drug: str, event: str) -> tuple[int, int, int, int]:
    """The 2x2 counts for one drug-event pair."""
    is_drug = reports["drug"] == drug
    is_event = reports["event"] == event
    a = int((is_drug & is_event).sum())
    b = int((is_drug & ~is_event).sum())
    c = int((~is_drug & is_event).sum())
    d = int((~is_drug & ~is_event).sum())
    return a, b, c, d


def _prr(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """PRR with a 95% interval on the log scale."""
    if (a + b) == 0 or (c + d) == 0 or c == 0:
        return np.nan, np.nan, np.nan
    prr = (a / (a + b)) / (c / (c + d))
    if a == 0:
        return prr, np.nan, np.nan
    se = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    return prr, prr * np.exp(-1.96 * se), prr * np.exp(1.96 * se)


def _ror(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """ROR with a Haldane-Anscombe correction when a cell is empty."""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    ror = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return ror, ror * np.exp(-1.96 * se), ror * np.exp(1.96 * se)


def _information_component(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """WHO-UMC information component with a shrinkage prior.

    IC = log2( observed / expected ) with +0.5 added to both, which pulls small
    counts toward zero. IC025 is the lower bound of the credible interval and is
    the criterion that keeps a two-report coincidence out of the signal list.
    """
    n = a + b + c + d
    if n == 0:
        return np.nan, np.nan
    n_drug, n_event = a + b, a + c
    expected = n_drug * n_event / n if n else 0.0
    ic = np.log2((a + 0.5) / (expected + 0.5)) if expected >= 0 else np.nan
    # variance approximation used in the UMC screening pipeline
    var = (1 / np.log(2) ** 2) * (
        (n - a + 0.5) / ((a + 0.5) * (1 + n + 1.0))
        + (n - n_drug + 0.5) / ((n_drug + 0.5) * (1 + n + 1.0))
        + (n - n_event + 0.5) / ((n_event + 0.5) * (1 + n + 1.0))
    )
    return ic, ic - 1.96 * np.sqrt(max(var, 0.0))


def signal_table(reports: pd.DataFrame, min_reports: int = MIN_REPORTS) -> pd.DataFrame:
    """Crude disproportionality for every drug-event pair present in the data."""
    counts = (
        reports.groupby(["drug", "event"]).size().rename("a").reset_index()
    )
    per_drug = reports.groupby("drug").size().rename("n_drug")
    per_event = reports.groupby("event").size().rename("n_event")
    total = len(reports)

    counts = counts.join(per_drug, on="drug").join(per_event, on="event")
    counts["b"] = counts["n_drug"] - counts["a"]
    counts["c"] = counts["n_event"] - counts["a"]
    counts["d"] = total - counts["a"] - counts["b"] - counts["c"]

    stats_rows = []
    for row in counts.itertuples(index=False):
        prr, prr_lo, prr_hi = _prr(row.a, row.b, row.c, row.d)
        ror, ror_lo, ror_hi = _ror(row.a, row.b, row.c, row.d)
        ic, ic025 = _information_component(row.a, row.b, row.c, row.d)
        chi2 = (
            stats.chi2_contingency([[row.a, row.b], [row.c, row.d]], correction=True)[0]
            if min(row.a, row.b, row.c, row.d) > 0
            else np.nan
        )
        stats_rows.append(
            {
                "prr": prr,
                "prr_lo": prr_lo,
                "prr_hi": prr_hi,
                "ror": ror,
                "ror_lo": ror_lo,
                "ror_hi": ror_hi,
                "ic": ic,
                "ic025": ic025,
                "chi2": chi2,
            }
        )

    out = pd.concat([counts.reset_index(drop=True), pd.DataFrame(stats_rows)], axis=1)
    out["assessable"] = (out["a"] >= min_reports).astype(int)
    return out.sort_values("ic025", ascending=False).reset_index(drop=True)


def mantel_haenszel_ror(
    reports: pd.DataFrame, drug: str, event: str, by: str = "indication"
) -> dict[str, float]:
    """Stratified ROR, pooled across strata of a recorded confounder.

    This is the statistic that separates a causal signal from confounding by
    indication, for confounders that were actually recorded. Everything else is
    still confounded, which is why disproportionality screens generate
    hypotheses rather than conclusions.
    """
    num = den = 0.0
    var_num = 0.0
    strata = []
    for level, g in reports.groupby(by):
        a, b, c, d = contingency(g, drug, event)
        n = a + b + c + d
        if n == 0 or (a + b) == 0 or (c + d) == 0:
            continue
        num += (a * d) / n
        den += (b * c) / n
        strata.append({"stratum": level, "a": a, "b": b, "c": c, "d": d, "n": n})
        if min(a, b, c, d) > 0:
            var_num += (
                (a + d) * a * d / n**2 + ((a + d) * b * c + (b + c) * a * d) / (2 * n**2)
            )

    if den == 0:
        return {"mh_ror": np.nan, "mh_lo": np.nan, "mh_hi": np.nan, "n_strata": len(strata)}

    mh = num / den
    # Robins-Breslow-Greenland style interval, kept simple and approximate
    se = np.sqrt(var_num / (num * den)) if num > 0 and var_num > 0 else np.nan
    lo = mh * np.exp(-1.96 * se) if np.isfinite(se) else np.nan
    hi = mh * np.exp(1.96 * se) if np.isfinite(se) else np.nan
    return {"mh_ror": mh, "mh_lo": lo, "mh_hi": hi, "n_strata": len(strata)}


def active_comparator_ror(
    reports: pd.DataFrame, drug: str, comparator: str, event: str
) -> dict[str, float]:
    """ROR against a named comparator used for the same indication.

    Restricting the denominator to one therapeutic alternative is the cleanest
    available fix for confounding by indication in spontaneous reports, and it is
    the design pharmacovigilance groups actually use for a follow-up question.
    """
    subset = reports[reports["drug"].isin([drug, comparator])]
    is_drug = subset["drug"] == drug
    is_event = subset["event"] == event
    a = int((is_drug & is_event).sum())
    b = int((is_drug & ~is_event).sum())
    c = int((~is_drug & is_event).sum())
    d = int((~is_drug & ~is_event).sum())
    ror, lo, hi = _ror(a, b, c, d)
    return {
        "comparator": comparator,
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "ror": ror,
        "ror_lo": lo,
        "ror_hi": hi,
    }


def screen(table: pd.DataFrame, criterion: str = "ic025") -> pd.DataFrame:
    """Apply a named screening rule and return the flagged pairs.

    - ``ic025``  IC lower bound above 0 (WHO-UMC)
    - ``prr``    PRR >= 2 with a >= 3 reports and chi-square >= 4 (MHRA)
    - ``ror``    ROR lower bound above 1 (common in the literature)
    """
    t = table[table["assessable"] == 1]
    if criterion == "ic025":
        flagged = t[t["ic025"] > 0]
    elif criterion == "prr":
        flagged = t[(t["prr"] >= 2) & (t["chi2"] >= 4)]
    elif criterion == "ror":
        flagged = t[t["ror_lo"] > 1]
    else:
        raise ValueError(f"unknown criterion: {criterion}")
    return flagged.copy()

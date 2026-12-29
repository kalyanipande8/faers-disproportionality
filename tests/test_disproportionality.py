"""Tests for the statistics and for the biases the repo claims to demonstrate."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from faers.disproportionality import (  # noqa: E402
    _information_component,
    _prr,
    _ror,
    active_comparator_ror,
    contingency,
    mantel_haenszel_ror,
    screen,
    signal_table,
)
from faers.openfda import normalise_drug_names, primary_suspect_only  # noqa: E402
from faers.simulate import (  # noqa: E402
    EXPECTED_CONFOUNDED,
    KNOWN_TRUTH,
    ReportingParams,
    simulate_reports,
)


@pytest.fixture(scope="module")
def reports():
    return simulate_reports(400_000, seed=7)


# --- the statistics themselves, against hand-computed values -----------------


def test_ror_matches_hand_computation():
    # a=10, b=90, c=20, d=980  ->  (10*980)/(90*20) = 5.444...
    ror, lo, hi = _ror(10, 90, 20, 980)
    assert ror == pytest.approx(9800 / 1800)
    assert lo < ror < hi


def test_prr_matches_hand_computation():
    # (10/100) / (20/1000) = 5.0
    prr, lo, hi = _prr(10, 90, 20, 980)
    assert prr == pytest.approx(5.0)
    assert lo < prr < hi


def test_ror_applies_continuity_correction_for_empty_cells():
    ror, lo, hi = _ror(0, 50, 10, 500)
    assert np.isfinite(ror) and ror > 0
    assert np.isfinite(lo) and np.isfinite(hi)


def test_information_component_is_zero_when_observed_equals_expected():
    # a=10, n_drug=100, n_event=100, n=1000 -> expected = 10 -> IC = 0
    ic, ic025 = _information_component(10, 90, 90, 810)
    assert ic == pytest.approx(0.0, abs=0.08)
    assert ic025 < ic


def test_information_component_shrinks_tiny_counts():
    """A two-report pair must not out-rank a well-evidenced one."""
    small_ic, small_ic025 = _information_component(2, 3, 20, 100_000)
    large_ic, large_ic025 = _information_component(200, 300, 2000, 10_000_000)
    assert small_ic025 < large_ic025


def test_contingency_cells_sum_to_the_table(reports):
    a, b, c, d = contingency(reports, "cardiozol", "acute_kidney_injury")
    assert a + b + c + d == len(reports)
    assert min(a, b, c, d) >= 0


# --- the biases the README claims to demonstrate -----------------------------


def test_confounding_by_indication_inflates_the_crude_statistic(reports):
    """A drug used in heart failure must look associated with kidney injury."""
    table = signal_table(reports)
    pair = table[
        (table["drug"] == "cardiozol") & (table["event"] == "acute_kidney_injury")
    ]
    assert len(pair) == 1
    assert ("cardiozol", "acute_kidney_injury") not in KNOWN_TRUTH
    assert float(pair.iloc[0]["ror"]) > 2.0, "the confounded pair should look like a signal"


def test_stratifying_by_indication_shrinks_the_confounded_signal(reports):
    """Stratification must move confounded pairs toward the null."""
    table = signal_table(reports).set_index(["drug", "event"])
    moved = 0
    for drug, event in EXPECTED_CONFOUNDED:
        if (drug, event) not in table.index:
            continue
        crude = float(table.loc[(drug, event), "ror"])
        mh = mantel_haenszel_ror(reports, drug, event, by="indication")["mh_ror"]
        if np.isfinite(mh) and mh < crude:
            moved += 1
    assert moved >= len(EXPECTED_CONFOUNDED) - 1


def test_true_signals_survive_stratification(reports):
    """Adjustment must not destroy real signals along with the spurious ones."""
    for (drug, event), multiplier in KNOWN_TRUTH.items():
        mh = mantel_haenszel_ror(reports, drug, event, by="indication")["mh_ror"]
        assert np.isfinite(mh), f"{drug}/{event} not assessable"
        assert mh > 1.5, f"{drug}/{event} true multiplier {multiplier} but MH ROR {mh:.2f}"


def test_notoriety_bias_inflates_a_null_pair():
    """Publicity alone must raise the statistic with no change in real risk."""
    params = ReportingParams()
    reports = simulate_reports(400_000, seed=11, params=params)
    drug, event = params.notoriety_pair
    assert (drug, event) not in KNOWN_TRUTH, "this pair must have no true effect"

    before = signal_table(reports[reports["year"] < params.notoriety_year])
    after = signal_table(reports[reports["year"] >= params.notoriety_year])
    ror_before = float(
        before[(before["drug"] == drug) & (before["event"] == event)].iloc[0]["ror"]
    )
    ror_after = float(
        after[(after["drug"] == drug) & (after["event"] == event)].iloc[0]["ror"]
    )
    assert ror_after > ror_before * 1.5


def test_stratification_does_not_fix_reporting_bias(reports):
    """The limit of the method, pinned as a test.

    Stratifying by indication removes confounding by indication. It cannot
    remove notoriety bias, because the bias is in which events get reported, not
    in who receives the drug. The notoriety pair should still look elevated
    after adjustment despite having no true effect.
    """
    params = ReportingParams()
    drug, event = params.notoriety_pair
    mh = mantel_haenszel_ror(reports, drug, event, by="indication")["mh_ror"]
    assert mh > 1.3, "expected residual inflation from reporting bias"


# --- screening behaviour ------------------------------------------------------


def test_screens_find_every_true_signal_but_with_poor_precision(reports):
    """Disproportionality screens are sensitive and imprecise. Both halves matter."""
    table = signal_table(reports)
    flagged = screen(table, "ic025")
    pairs = set(zip(flagged["drug"], flagged["event"]))
    assert set(KNOWN_TRUTH) <= pairs, "a true signal was missed"
    assert len(pairs) > 2 * len(KNOWN_TRUTH), "expected many false positives"


def test_unassessable_pairs_are_never_screened_in(reports):
    table = signal_table(reports, min_reports=5)
    for criterion in ("ic025", "prr", "ror"):
        assert (screen(table, criterion)["a"] >= 5).all()


def test_unknown_screening_criterion_raises(reports):
    with pytest.raises(ValueError):
        screen(signal_table(reports), "not_a_criterion")


def test_active_comparator_restricts_the_denominator(reports):
    result = active_comparator_ror(reports, "cardiozol", "venafex", "acute_kidney_injury")
    assert result["a"] + result["b"] + result["c"] + result["d"] == len(
        reports[reports["drug"].isin(["cardiozol", "venafex"])]
    )


# --- openFDA helpers ----------------------------------------------------------


def test_name_normalisation_collapses_variants():
    frame = pd.DataFrame(
        {"drug": ["ATORVASTATIN (LIPITOR)", "atorvastatin", "Atorvastatin  ", None, ""]}
    )
    out = normalise_drug_names(frame)
    assert out["drug"].nunique() == 1
    assert len(out) == 3, "null and empty names must be dropped, not kept as a drug"


def test_primary_suspect_filter_drops_concomitant_drugs():
    frame = pd.DataFrame(
        {"drug": ["a", "b", "c"], "characterisation": ["1", "2", "1"]}
    )
    assert list(primary_suspect_only(frame)["drug"]) == ["a", "c"]

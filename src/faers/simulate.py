"""Synthetic FAERS-shaped spontaneous reports with a known signal truth.

A spontaneous reporting database is not a cohort. Nobody counts the people who
took a drug and were fine, so a disproportionality statistic compares a drug's
share of one event against every other drug's share of it. Three things then
break the naive reading, and all three are built into this generator so they can
be measured rather than described:

1. **Confounding by indication.** A drug used in heart failure will look
   associated with acute kidney injury because heart failure causes acute kidney
   injury. No causal effect of the drug is required.
2. **Notoriety bias.** Once a possible harm is publicised, clinicians report that
   event on that drug far more readily. The association grows without the
   underlying risk changing at all.
3. **The Weber effect.** Reporting peaks a year or two after launch and declines
   afterwards, so the same drug-event pair gives different statistics depending
   on the window chosen.

``KNOWN_TRUTH`` records which drug-event pairs genuinely carry excess risk, which
lets every detection method be scored for sensitivity and specificity instead of
being asserted to work.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Catalogue. Names are invented; the structure mirrors a real FAERS extract.
# ---------------------------------------------------------------------------

INDICATIONS = ["heart_failure", "hypertension", "type_2_diabetes", "rheumatoid_arthritis"]

DRUGS = {
    # drug: (indication, launch_year, market_share_within_indication)
    "cardiozol": ("heart_failure", 2014, 0.45),
    "venafex": ("heart_failure", 2016, 0.35),
    "cardiostat": ("heart_failure", 2012, 0.20),
    "pressalol": ("hypertension", 2011, 0.50),
    "tensiprin": ("hypertension", 2015, 0.30),
    "angiovex": ("hypertension", 2017, 0.20),
    "glucoren": ("type_2_diabetes", 2013, 0.40),
    "metaglide": ("type_2_diabetes", 2010, 0.45),
    "sugartrol": ("type_2_diabetes", 2018, 0.15),
    "immunarex": ("rheumatoid_arthritis", 2015, 0.55),
    "rheumacept": ("rheumatoid_arthritis", 2012, 0.45),
}

EVENTS = [
    "acute_kidney_injury",
    "hepatic_failure",
    "arrhythmia",
    "hypoglycaemia",
    "angioedema",
    "rhabdomyolysis",
    "pancreatitis",
    "serious_infection",
    "interstitial_lung_disease",
    "nausea",
    "headache",
    "rash",
    "dizziness",
    "fatigue",
]

# Baseline event probability per report, driven by the *indication*, not the drug.
# This is the confounding-by-indication structure: heart failure patients have a
# high background rate of renal and rhythm events whatever drug they take.
INDICATION_EVENT_RISK = {
    "heart_failure": {
        "acute_kidney_injury": 0.150,
        "arrhythmia": 0.120,
        "hepatic_failure": 0.010,
        "rhabdomyolysis": 0.008,
    },
    "hypertension": {
        "acute_kidney_injury": 0.030,
        "angioedema": 0.035,
        "dizziness": 0.090,
        "arrhythmia": 0.020,
    },
    "type_2_diabetes": {
        "hypoglycaemia": 0.140,
        "pancreatitis": 0.025,
        "acute_kidney_injury": 0.040,
    },
    "rheumatoid_arthritis": {
        "serious_infection": 0.110,
        "interstitial_lung_disease": 0.030,
        "hepatic_failure": 0.020,
    },
}

BACKGROUND_RISK = 0.020  # any event not listed for the indication

# The ground truth. Only these pairs carry genuine drug-attributable excess risk,
# expressed as a multiplier on the indication-driven baseline.
KNOWN_TRUTH: dict[tuple[str, str], float] = {
    ("venafex", "hepatic_failure"): 6.0,
    ("sugartrol", "pancreatitis"): 4.0,
    ("immunarex", "interstitial_lung_disease"): 3.0,
    ("angiovex", "angioedema"): 2.5,
}

# Pairs with no causal effect that the naive statistic will nonetheless flag,
# because the drug's indication causes the event. These are the false positives
# the repo exists to demonstrate.
EXPECTED_CONFOUNDED = [
    ("cardiozol", "acute_kidney_injury"),
    ("cardiostat", "acute_kidney_injury"),
    ("venafex", "acute_kidney_injury"),
    ("cardiozol", "arrhythmia"),
    ("glucoren", "hypoglycaemia"),
    ("metaglide", "hypoglycaemia"),
    ("rheumacept", "serious_infection"),
]


@dataclass(frozen=True)
class ReportingParams:
    """Everything governing *how reports are generated*, as opposed to risk."""

    start_year: int = 2015
    end_year: int = 2024

    # Weber effect: reporting multiplier peaks this many years after launch
    weber_peak_years: float = 2.0
    weber_width: float = 2.5
    weber_amplitude: float = 1.8

    # Notoriety bias: a publicised safety signal inflates reporting of that pair
    notoriety_pair: tuple[str, str] = ("cardiozol", "acute_kidney_injury")
    notoriety_year: int = 2020
    notoriety_multiplier: float = 3.5

    # serious events are reported far more often than mild ones
    serious_events: tuple[str, ...] = (
        "acute_kidney_injury",
        "hepatic_failure",
        "arrhythmia",
        "rhabdomyolysis",
        "pancreatitis",
        "serious_infection",
        "interstitial_lung_disease",
        "angioedema",
    )
    serious_report_prob: float = 0.08
    mild_report_prob: float = 0.004

    reports_per_year: int = 60_000


def _weber_multiplier(years_since_launch: np.ndarray, p: ReportingParams) -> np.ndarray:
    """Reporting intensity as a function of time on market."""
    z = (years_since_launch - p.weber_peak_years) / p.weber_width
    return 1.0 + p.weber_amplitude * np.exp(-0.5 * z**2)


def simulate_reports(
    n_exposures: int = 1_200_000,
    seed: int = 20261228,
    params: ReportingParams | None = None,
) -> pd.DataFrame:
    """Generate the reported subset of an underlying exposed population.

    The underlying population is simulated first, events are drawn from the
    indication-driven risks (times any true drug effect), and only then is the
    reporting filter applied. That ordering is what makes reporting bias a
    property of the data rather than an afterthought.
    """
    p = params or ReportingParams()
    rng = np.random.default_rng(seed)

    drug_names = list(DRUGS)
    indication_of = {d: DRUGS[d][0] for d in drug_names}
    launch_of = {d: DRUGS[d][1] for d in drug_names}

    # exposure weights: indication prevalence x within-indication market share
    indication_prevalence = {
        "heart_failure": 0.22,
        "hypertension": 0.40,
        "type_2_diabetes": 0.26,
        "rheumatoid_arthritis": 0.12,
    }
    weights = np.array(
        [indication_prevalence[DRUGS[d][0]] * DRUGS[d][2] for d in drug_names]
    )
    weights = weights / weights.sum()

    drug_idx = rng.choice(len(drug_names), size=n_exposures, p=weights)
    drug = np.array(drug_names, dtype=object)[drug_idx]
    year = rng.integers(p.start_year, p.end_year + 1, n_exposures)

    # a drug cannot be used before it launches
    launch = np.array([launch_of[d] for d in drug])
    on_market = year >= launch
    drug, year, launch = drug[on_market], year[on_market], launch[on_market]
    indication = np.array([indication_of[d] for d in drug], dtype=object)

    age = np.clip(rng.normal(62, 14, len(drug)), 18, 95)
    female = rng.binomial(1, 0.52, len(drug))

    # ---- event occurrence: indication risk x true drug effect ----
    event_names = np.array(EVENTS, dtype=object)
    risk = np.full((len(drug), len(EVENTS)), BACKGROUND_RISK)
    for j, ev in enumerate(EVENTS):
        for ind, table in INDICATION_EVENT_RISK.items():
            if ev in table:
                risk[indication == ind, j] = table[ev]
    for (d, ev), mult in KNOWN_TRUTH.items():
        if ev in EVENTS:
            risk[(drug == d), EVENTS.index(ev)] *= mult
    risk = np.clip(risk, 0, 0.95)

    occurred = rng.random(risk.shape) < risk
    rows_i, rows_j = np.nonzero(occurred)
    if len(rows_i) == 0:
        raise RuntimeError("no events generated; check the risk tables")

    ev_drug = drug[rows_i]
    ev_year = year[rows_i]
    ev_launch = launch[rows_i]
    ev_indication = indication[rows_i]
    ev_event = event_names[rows_j]
    ev_age = age[rows_i]
    ev_female = female[rows_i]

    # ---- the reporting filter ----
    is_serious = np.isin(ev_event, p.serious_events)
    base = np.where(is_serious, p.serious_report_prob, p.mild_report_prob)
    report_p = base * _weber_multiplier((ev_year - ev_launch).astype(float), p)

    nd, ne = p.notoriety_pair
    notorious = (ev_drug == nd) & (ev_event == ne) & (ev_year >= p.notoriety_year)
    report_p = np.where(notorious, report_p * p.notoriety_multiplier, report_p)

    reported = rng.random(len(ev_drug)) < np.clip(report_p, 0, 1)

    reports = pd.DataFrame(
        {
            "report_id": np.arange(1, reported.sum() + 1),
            "drug": ev_drug[reported],
            "event": ev_event[reported],
            "indication": ev_indication[reported],
            "year": ev_year[reported],
            "age": ev_age[reported].round(0),
            "female": ev_female[reported],
            "serious": is_serious[reported].astype(int),
        }
    )
    return reports


def truth_table() -> pd.DataFrame:
    """Every drug-event pair with a flag for whether the signal is real."""
    rows = []
    for drug in DRUGS:
        for event in EVENTS:
            rows.append(
                {
                    "drug": drug,
                    "event": event,
                    "true_signal": int((drug, event) in KNOWN_TRUTH),
                    "true_multiplier": KNOWN_TRUTH.get((drug, event), 1.0),
                    "confounded_by_indication": int((drug, event) in EXPECTED_CONFOUNDED),
                }
            )
    return pd.DataFrame(rows)

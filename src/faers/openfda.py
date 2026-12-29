"""openFDA client for real FAERS data.

openFDA is public and needs no credentials, so unlike MIMIC-IV this path is
genuinely runnable: `python scripts/fetch_openfda.py --drug atorvastatin`. An API
key raises the rate limit from 240 requests/min to 120,000/day and is read from
``OPENFDA_API_KEY`` if set.

Two things about FAERS that the API will not warn you about, and that decide
whether an analysis is worth anything:

**Counts are reports, not patients, and not incidence.** There is no denominator
anywhere in FAERS. A drug with ten million prescriptions and one with ten
thousand are compared only through their *share* of reports, which is why every
statistic in this repo is a disproportionality measure and none is a risk.

**Drug names need normalising before any count means anything.** The same
product appears as a brand name, a generic name, a misspelling, and a
combination product. ``normalise_drug_names`` does the minimum: lowercasing,
whitespace and punctuation, and resolving to the openFDA ``generic_name`` field
where present. Serious work needs RxNorm. Counting raw ``medicinalproduct``
strings silently splits one drug into fifteen and is the most common way a FAERS
analysis goes wrong before the statistics even start.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Iterator
from urllib.parse import urlencode

import pandas as pd

BASE_URL = "https://api.fda.gov/drug/event.json"
MAX_LIMIT = 1000  # openFDA hard cap per request
MAX_SKIP = 25_000  # beyond this, openFDA requires the paging-by-date pattern


@dataclass
class OpenFDAConfig:
    api_key: str | None = os.environ.get("OPENFDA_API_KEY")
    timeout: int = 30
    retries: int = 3
    backoff_seconds: float = 2.0
    user_agent: str = "faers-disproportionality/0.1 (research)"


def _request(params: dict[str, Any], config: OpenFDAConfig) -> dict:
    """One openFDA request, with retry on 429 and 5xx."""
    import requests  # imported lazily so the synthetic path needs no network stack

    if config.api_key:
        params = {**params, "api_key": config.api_key}
    url = f"{BASE_URL}?{urlencode(params)}"

    last_error: Exception | None = None
    for attempt in range(config.retries):
        try:
            response = requests.get(
                url, timeout=config.timeout, headers={"User-Agent": config.user_agent}
            )
            if response.status_code == 404:
                # openFDA returns 404 for "no matches", which is not an error here
                return {"results": [], "meta": {"results": {"total": 0}}}
            if response.status_code in (429, 500, 502, 503):
                time.sleep(config.backoff_seconds * (2**attempt))
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(config.backoff_seconds * (2**attempt))
    raise RuntimeError(f"openFDA request failed after {config.retries} attempts: {last_error}")


def count_by(
    field: str, search: str | None = None, config: OpenFDAConfig | None = None
) -> pd.DataFrame:
    """Server-side counts for one field, which is how to get a 2x2 cheaply.

    Pulling whole reports to count them wastes a thousand requests on work the
    API will do in one.
    """
    config = config or OpenFDAConfig()
    params: dict[str, Any] = {"count": field}
    if search:
        params["search"] = search
    payload = _request(params, config)
    return pd.DataFrame(payload.get("results", []))


def total_matching(search: str, config: OpenFDAConfig | None = None) -> int:
    """Number of reports matching a search expression, from meta rather than data."""
    config = config or OpenFDAConfig()
    payload = _request({"search": search, "limit": 1}, config)
    return int(payload.get("meta", {}).get("results", {}).get("total", 0))


def iter_reports(
    search: str, limit: int = MAX_LIMIT, max_records: int = 10_000,
    config: OpenFDAConfig | None = None,
) -> Iterator[dict]:
    """Page through individual reports.

    openFDA refuses skip beyond 25,000, so anything larger must be partitioned by
    ``receivedate`` rather than paged. The guard here raises instead of silently
    truncating, which is the failure mode that produces an analysis of the first
    25,000 reports presented as an analysis of all of them.
    """
    config = config or OpenFDAConfig()
    fetched = 0
    skip = 0
    while fetched < max_records:
        if skip >= MAX_SKIP:
            raise RuntimeError(
                f"openFDA refuses skip >= {MAX_SKIP}. Partition the query by "
                "receivedate ranges instead of paging further, or the result "
                "will silently be a truncated sample."
            )
        payload = _request(
            {"search": search, "limit": min(limit, MAX_LIMIT), "skip": skip}, config
        )
        results = payload.get("results", [])
        if not results:
            return
        for record in results:
            yield record
            fetched += 1
            if fetched >= max_records:
                return
        skip += len(results)


def flatten_reports(records: list[dict]) -> pd.DataFrame:
    """Reduce nested openFDA reports to the columns this analysis needs.

    Output columns match the synthetic generator, so ``signal_table`` and the
    stratified estimators run unchanged on either source.
    """
    rows = []
    for rec in records:
        patient = rec.get("patient", {}) or {}
        reactions = patient.get("reaction", []) or []
        drugs = patient.get("drug", []) or []
        for drug in drugs:
            openfda = drug.get("openfda", {}) or {}
            generic = (openfda.get("generic_name") or [None])[0]
            name = generic or drug.get("medicinalproduct")
            indications = drug.get("drugindication")
            for reaction in reactions:
                rows.append(
                    {
                        "report_id": rec.get("safetyreportid"),
                        "drug": name,
                        "event": reaction.get("reactionmeddrapt"),
                        "indication": indications,
                        "year": (rec.get("receivedate") or "")[:4] or None,
                        "age": patient.get("patientonsetage"),
                        "female": 1 if patient.get("patientsex") == "2" else 0,
                        "serious": int(rec.get("serious") == "1"),
                        "route": drug.get("drugadministrationroute"),
                        "characterisation": drug.get("drugcharacterization"),
                    }
                )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
        frame["age"] = pd.to_numeric(frame["age"], errors="coerce")
    return frame


def normalise_drug_names(frame: pd.DataFrame, column: str = "drug") -> pd.DataFrame:
    """Minimum viable name normalisation. Real work needs RxNorm.

    Without this step the same product is counted as several different drugs and
    every disproportionality statistic is computed on a fragment of its reports.
    """
    out = frame.copy()
    out[column] = (
        out[column]
        .astype("string")
        .str.lower()
        .str.replace(r"\s*\(.*?\)", "", regex=True)
        .str.replace(r"[^a-z0-9 ]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return out[out[column].notna() & (out[column] != "")]


def primary_suspect_only(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep only drugs coded as the primary suspect.

    FAERS lists concomitant medications on every report. Counting them as
    exposures attributes each event to every drug the patient happened to be
    taking, which inflates common drugs and is a standard source of spurious
    signals. ``drugcharacterization == '1'`` is the primary suspect.
    """
    if "characterisation" not in frame.columns:
        return frame
    return frame[frame["characterisation"].astype("string") == "1"]

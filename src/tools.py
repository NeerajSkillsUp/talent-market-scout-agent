"""Adzuna search tool and deterministic market-data processing helpers."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import statistics
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

logger = logging.getLogger(__name__)
_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
_REQUEST_TIMEOUT_SECONDS = 15.0
_NATIVE_CURRENCY_BY_COUNTRY = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
}
# Static reference units per USD; FX conversions are estimates, not live rates.
_CURRENCY_UNITS_PER_USD = {
    "USD": 1.0,
    "INR": 83.0,
    "GBP": 0.79,
    "EUR": 0.92,
    "CAD": 1.36,
    "AUD": 1.52,
}


def _error_response(message: str) -> dict:
    return {
        "status": "error",
        "error": message,
        "total_count": 0,
        "results": [],
    }


def _display_name(value: Any, default: str = "") -> str:
    if isinstance(value, dict):
        value = value.get("display_name")
    if value is None:
        return default
    return str(value).strip() or default


def _normalize_created(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw_value = value.strip()
    try:
        parsed = datetime.fromisoformat(raw_value.replace("Z", "+00:00"))
    except ValueError:
        try:
            return date.fromisoformat(raw_value).isoformat()
        except ValueError:
            return None
    if "T" not in raw_value and " " not in raw_value:
        return parsed.date().isoformat()
    return parsed.isoformat()


def _normalize_salary(value: Any) -> int | float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        salary = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(salary):
        return None
    return int(salary) if salary.is_integer() else salary


def _normalize_job(raw_job: Any, source_country: str) -> dict:
    job = raw_job if isinstance(raw_job, dict) else {}
    company = _display_name(job.get("company"), "Unknown")
    location = _display_name(job.get("location"))
    return {
        "id": job.get("id"),
        "title": _display_name(job.get("title")),
        "company": company,
        "location": location,
        "created": _normalize_created(job.get("created")),
        "description": job.get("description") or "",
        "salary_min": _normalize_salary(job.get("salary_min")),
        "salary_max": _normalize_salary(job.get("salary_max")),
        "salary_is_predicted": bool(job.get("salary_is_predicted", False)),
        "contract_time": job.get("contract_time"),
        "redirect_url": job.get("redirect_url"),
        "source_country": source_country,
    }


def _cache_path(query_parameters: dict) -> Path:
    query_json = json.dumps(query_parameters, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(query_json.encode("utf-8")).hexdigest()
    return _CACHE_DIR / f"adzuna_{digest}.json"


@tool
def search_adzuna_jobs(
    what: str,
    where: str,
    country: str = "us",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> dict:
    """Search Adzuna for job postings matching a role and location.

    Args:
        what: Job title or search phrase, such as "Senior Data Engineer".
        where: City or region to search, such as "Austin, Texas".
        country: Lowercase Adzuna country code, such as "us", "gb", or "in".
        max_days_old: Maximum age of postings to include, in days.
        page: One-based result page number.
        results_per_page: Number of jobs requested per page, clamped to 1-50.

    Returns:
        A dictionary containing status, total_count, normalized results, and
        whether the response came from the local cache. API and credential
        failures are returned as an error dictionary rather than raised.
    """
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return _error_response(
            "Adzuna credentials are missing; set ADZUNA_APP_ID and ADZUNA_APP_KEY."
        )
    if not isinstance(what, str) or not isinstance(where, str):
        return _error_response("what and where must be text values.")
    if not isinstance(country, str):
        return _error_response("country must be a valid Adzuna country code.")
    if any(type(value) is not int for value in (max_days_old, page, results_per_page)):
        return _error_response(
            "max_days_old, page, and results_per_page must be integers."
        )
    if not what.strip() or not where.strip():
        return _error_response("Both what and where must be provided.")
    if max_days_old < 1 or page < 1:
        return _error_response("max_days_old and page must be positive integers.")

    normalized_country = country.strip().lower()
    if not normalized_country:
        return _error_response("country must be a valid Adzuna country code.")
    per_page = min(max(int(results_per_page), 1), 50)
    query_parameters = {
        "what": what,
        "where": where,
        "country": normalized_country,
        "max_days_old": max_days_old,
        "page": page,
        "results_per_page": per_page,
    }
    cache_file = _cache_path(query_parameters)

    try:
        cached_response = json.loads(cache_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        cached_response = None
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Unable to read Adzuna cache file %s: %s", cache_file, error)
        cached_response = None

    if (
        isinstance(cached_response, dict)
        and cached_response.get("status") == "success"
        and isinstance(cached_response.get("results"), list)
    ):
        cached_response["cached"] = True
        return cached_response

    url = (
        "https://api.adzuna.com/v1/api/jobs/"
        f"{normalized_country}/search/{page}"
    )
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": per_page,
    }
    response: httpx.Response | None = None
    try:
        for attempt in range(2):
            response = httpx.get(
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    continue
                return _error_response(
                    f"Adzuna returned a transient HTTP {response.status_code} error "
                    "after one retry."
                )
            if response.is_error:
                return _error_response(
                    f"Adzuna returned HTTP {response.status_code}."
                )
            try:
                payload = response.json()
            except (ValueError, json.JSONDecodeError):
                return _error_response("Adzuna returned an invalid JSON response.")
            break
    except httpx.TimeoutException:
        return _error_response("The Adzuna request timed out.")
    except httpx.RequestError:
        return _error_response("The Adzuna request failed due to a network error.")

    if not isinstance(payload, dict) or not isinstance(payload.get("results", []), list):
        return _error_response("Adzuna returned an unexpected response format.")

    raw_results = payload.get("results", [])
    try:
        total_count = int(payload.get("count", len(raw_results)))
    except (TypeError, ValueError):
        return _error_response("Adzuna returned an invalid total posting count.")
    result = {
        "status": "success",
        "cached": False,
        "total_count": max(total_count, 0),
        "results": [
            _normalize_job(job, normalized_country) for job in raw_results
        ],
    }
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as error:
        logger.warning("Unable to write Adzuna cache file %s: %s", cache_file, error)
    return result


def _normalized_key_part(value: Any) -> str:
    return str(value or "").strip().casefold()


def deduplicate_postings(postings: list[dict]) -> list[dict]:
    """Remove duplicate postings by Adzuna ID and normalized job identity.

    The first occurrence is retained. A posting is considered a duplicate if
    either its non-empty ID or its normalized title/company/location key was
    seen earlier.
    """
    seen_ids: set[str] = set()
    seen_details: set[tuple[str, str, str]] = set()
    unique_postings: list[dict] = []

    for posting in postings:
        posting_id = posting.get("id")
        normalized_id = str(posting_id).strip() if posting_id is not None else ""
        details_key = (
            _normalized_key_part(posting.get("title")),
            _normalized_key_part(posting.get("company")),
            _normalized_key_part(posting.get("location")),
        )
        has_details = any(details_key)
        if (
            (normalized_id and normalized_id in seen_ids)
            or (has_details and details_key in seen_details)
        ):
            continue
        unique_postings.append(posting)
        if normalized_id:
            seen_ids.add(normalized_id)
        if has_details:
            seen_details.add(details_key)
    return unique_postings


def compute_demand_stats(postings: list[dict], total_found_api: int) -> dict:
    """Compute deterministic posting counts, recency, and leading employers."""
    today = datetime.now(timezone.utc).date()
    posted_last_7_days = 0
    posted_last_30_days = 0
    older_or_unknown = 0
    employers: Counter[str] = Counter()
    employer_display_names: dict[str, str] = {}

    for posting in postings:
        created = posting.get("created")
        parsed_date: date | None = None
        if isinstance(created, str) and created.strip():
            try:
                parsed_datetime = datetime.fromisoformat(
                    created.strip().replace("Z", "+00:00")
                )
                parsed_date = parsed_datetime.date()
            except ValueError:
                try:
                    parsed_date = date.fromisoformat(created.strip())
                except ValueError:
                    parsed_date = None

        age_days = (today - parsed_date).days if parsed_date else None
        if age_days is not None and 0 <= age_days <= 7:
            posted_last_7_days += 1
            posted_last_30_days += 1
        elif age_days is not None and 7 < age_days <= 30:
            posted_last_30_days += 1
        else:
            older_or_unknown += 1

        company = _display_name(posting.get("company"), "Unknown")
        normalized_company = company.casefold()
        employer_display_names.setdefault(normalized_company, company)
        employers[normalized_company] += 1

    real_employers_exist = any(
        name != "unknown" for name in employers
    )
    employer_counts = [
        {"company": employer_display_names[normalized_name], "count": count}
        for normalized_name, count in employers.items()
        if not (real_employers_exist and normalized_name == "unknown")
    ]
    employer_counts.sort(key=lambda item: (-item["count"], item["company"].casefold()))

    return {
        "relevant_count": len(postings),
        "total_found_api": total_found_api,
        "posted_last_7_days": posted_last_7_days,
        "posted_last_30_days": posted_last_30_days,
        "older_or_unknown": older_or_unknown,
        "top_employers": employer_counts[:5],
    }


def _positive_salary(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(amount) or amount <= 0:
        return None
    return amount


def _percentile(sorted_values: list[float], percentile: float) -> float:
    """Calculate an inclusive, linearly interpolated percentile."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * percentile
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    fraction = position - lower_index
    return (
        sorted_values[lower_index] * (1 - fraction)
        + sorted_values[upper_index] * fraction
    )


def compute_compensation_stats(
    postings: list[dict], target_currency: str = "USD"
) -> dict:
    """Compute annual salary distribution using deterministic normalization.

    Static reference rates are used for reproducibility. They are assumptions,
    not live exchange rates; each applied normalization is recorded in notes.
    """
    currency = target_currency.strip().upper()
    notes: list[str] = []
    if currency not in _CURRENCY_UNITS_PER_USD:
        notes.append(
            f"Unsupported target currency {currency!r}; salary values were not converted."
        )
        return {
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "currency": currency,
            "period": "annual",
            "min_salary": None,
            "median_salary": None,
            "p25_salary": None,
            "p75_salary": None,
            "max_salary": None,
            "notes": notes,
        }

    annual_salaries: list[float] = []
    hourly_count = 0
    monthly_count = 0
    converted_count = 0
    missing_country_count = 0
    for posting in postings:
        low = _positive_salary(posting.get("salary_min"))
        high = _positive_salary(posting.get("salary_max"))
        available_bounds = [value for value in (low, high) if value is not None]
        if not available_bounds:
            continue
        midpoint = statistics.mean(available_bounds)

        source_country_value = posting.get("source_country")
        source_country = (
            str(source_country_value).strip().lower()
            if source_country_value is not None
            else ""
        )
        if source_country:
            source_currency = _NATIVE_CURRENCY_BY_COUNTRY.get(source_country)
            if source_currency is None:
                missing_country_count += 1
                continue
        else:
            source_currency = currency
            missing_country_count += 1

        if midpoint < 250:
            midpoint *= 2080
            hourly_count += 1
        elif (
            source_currency in {"USD", "GBP", "EUR"}
            and 250 <= midpoint <= 15000
        ):
            midpoint *= 12
            monthly_count += 1

        if source_currency != currency:
            midpoint = (
                midpoint
                / _CURRENCY_UNITS_PER_USD[source_currency]
                * _CURRENCY_UNITS_PER_USD[currency]
            )
            converted_count += 1
        annual_salaries.append(midpoint)

    if hourly_count:
        notes.append(
            f"Annualized {hourly_count} likely hourly salary midpoint(s) below 250 "
            "using 2,080 hours per year."
        )
    if monthly_count:
        notes.append(
            f"Annualized {monthly_count} likely monthly USD/GBP/EUR salary midpoint(s) "
            "between 250 and 15,000 using 12 months per year."
        )
    if converted_count:
        rates = ", ".join(
            f"1 USD = {_CURRENCY_UNITS_PER_USD[code]:g} {code}"
            for code in ("INR", "GBP", "EUR", "CAD", "AUD")
        )
        notes.append(
            f"Converted {converted_count} salary midpoint(s) using static FX reference "
            f"rates ({rates}); rates are assumptions, not live market quotes."
        )
    if missing_country_count:
        notes.append(
            f"{missing_country_count} posting(s) lacked a supported source country; "
            "currency was assumed to match the target when absent, and unsupported "
            "source currencies were excluded."
        )

    annual_salaries.sort()
    disclosed_count = len(annual_salaries)
    disclosure_rate_pct = (
        round(disclosed_count / len(postings) * 100, 1) if postings else 0.0
    )
    return {
        "disclosed_count": disclosed_count,
        "disclosure_rate_pct": disclosure_rate_pct,
        "currency": currency,
        "period": "annual",
        "min_salary": round(annual_salaries[0], 2) if annual_salaries else None,
        "median_salary": round(statistics.median(annual_salaries), 2)
        if annual_salaries
        else None,
        "p25_salary": round(_percentile(annual_salaries, 0.25), 2)
        if annual_salaries
        else None,
        "p75_salary": round(_percentile(annual_salaries, 0.75), 2)
        if annual_salaries
        else None,
        "max_salary": round(annual_salaries[-1], 2) if annual_salaries else None,
        "notes": notes,
    }


def aggregate_skills(
    skills_per_posting: list[list[str]], top_n: int = 15
) -> list[dict]:
    """Count each case-insensitively unique skill at most once per posting."""
    counts: Counter[str] = Counter()
    display_names: dict[str, str] = {}
    for skills in skills_per_posting:
        seen_in_posting: set[str] = set()
        for skill in skills:
            if not isinstance(skill, str):
                continue
            display_name = " ".join(skill.split())
            normalized_name = display_name.casefold()
            if not normalized_name or normalized_name in seen_in_posting:
                continue
            seen_in_posting.add(normalized_name)
            counts[normalized_name] += 1
            display_names.setdefault(normalized_name, display_name)

    posting_count = len(skills_per_posting)
    ranked_skills = sorted(
        counts,
        key=lambda name: (-counts[name], name),
    )[: max(top_n, 0)]
    return [
        {
            "skill": display_names[name],
            "count": counts[name],
            "pct_of_postings": round(counts[name] / posting_count * 100, 1)
            if posting_count
            else 0.0,
        }
        for name in ranked_skills
    ]

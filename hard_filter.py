"""
hard_filter.py  —  Stage 1: Structured Pre-Filtering
------------------------------------------------------
Takes the full company list + constraints from Stage 0 and applies
deterministic field-based filters.

Design principles:
  - No AI, no embeddings — pure logic, zero cost
  - Missing data is NEVER treated as a disqualifier — it becomes uncertainty
  - Returns three buckets: definite_pass, uncertain, definite_fail
  - Only definite_fail companies are removed from the pipeline

Why three buckets instead of binary pass/fail?
  A company with no employee_count can't be confirmed OR rejected on size.
  Dropping it silently would reduce recall. Keeping it labelled "uncertain"
  lets downstream stages make an informed decision.
"""

import json
import ast
from typing import Any

# ── Helpers ───────────────────────────────────────────────────────────────────

def safe_parse_dict(value: Any) -> dict:
    """Parse a field that may be a dict or a stringified dict."""
    if not value:
        return {}
    if isinstance(value, dict):
        return value
    try:
        return ast.literal_eval(value)
    except Exception:
        return {}


def get_country_code(company: dict) -> str | None:
    """Extract the ISO country code from the address field."""
    addr = safe_parse_dict(company.get("address"))
    code = addr.get("country_code")
    return code.lower().strip() if code else None


# ── Individual filter functions ────────────────────────────────────────────────
# Each returns: ("pass" | "fail" | "uncertain", reason_string)

def filter_is_public(company: dict, required: bool | None) -> tuple[str, str]:
    if required is None:
        return ("pass", "")  # not constrained

    actual = company.get("is_public")
    if actual is None:
        return ("uncertain", "is_public not available")

    if bool(actual) == required:
        return ("pass", "")
    else:
        label = "public" if required else "private"
        return ("fail", f"company is not {label}")


def filter_country(company: dict, required_codes: list[str]) -> tuple[str, str]:
    if not required_codes:
        return ("pass", "")  # no geographic constraint

    code = get_country_code(company)
    if code is None:
        # Try to find country mention in description as soft fallback
        desc = (company.get("description") or "").lower()
        blob = (company.get("_text_blob") or "").lower()

        # Map country codes to names for text search
        CODE_TO_NAMES = {
            "ro": ["romania", "romanian"],
            "fr": ["france", "french"],
            "us": ["united states", "usa", "american"],
            "de": ["germany", "german"],
            "ch": ["switzerland", "swiss"],
            "se": ["sweden", "swedish"],
            "no": ["norway", "norwegian"],
            "dk": ["denmark", "danish"],
            "fi": ["finland", "finnish"],
            "gb": ["united kingdom", "uk", "british", "england"],
            "es": ["spain", "spanish"],
            "it": ["italy", "italian"],
            "nl": ["netherlands", "dutch", "holland"],
            "pl": ["poland", "polish"],
            "pt": ["portugal", "portuguese"],
            "be": ["belgium", "belgian"],
            "at": ["austria", "austrian"],
            "cn": ["china", "chinese"],
            "jp": ["japan", "japanese"],
            "in": ["india", "indian"],
            "ca": ["canada", "canadian"],
            "au": ["australia", "australian"],
            "lu": ["luxembourg"],
        }

        for req_code in required_codes:
            names = CODE_TO_NAMES.get(req_code, [])
            if any(name in desc or name in blob for name in names):
                return ("pass", f"country inferred from description text ({req_code})")

        return ("uncertain", "country code missing, no text match found")

    if code in required_codes:
        return ("pass", "")
    else:
        return ("fail", f"country '{code}' not in required {required_codes}")


def filter_revenue(company: dict, rev_min: float | None, rev_max: float | None) -> tuple[str, str]:
    if rev_min is None and rev_max is None:
        return ("pass", "")

    revenue = company.get("revenue")
    if revenue is None:
        return ("uncertain", "revenue not available")

    revenue = float(revenue)
    if rev_min is not None and revenue < rev_min:
        return ("fail", f"revenue ${revenue:,.0f} below minimum ${rev_min:,.0f}")
    if rev_max is not None and revenue > rev_max:
        return ("fail", f"revenue ${revenue:,.0f} above maximum ${rev_max:,.0f}")
    return ("pass", "")


def filter_employees(company: dict, emp_min: int | None, emp_max: int | None) -> tuple[str, str]:
    if emp_min is None and emp_max is None:
        return ("pass", "")

    count = company.get("employee_count")
    if count is None:
        return ("uncertain", "employee count not available")

    count = int(count)
    if emp_min is not None and count < emp_min:
        return ("fail", f"only {count:,} employees, minimum is {emp_min:,}")
    if emp_max is not None and count > emp_max:
        return ("fail", f"{count:,} employees exceeds maximum of {emp_max:,}")
    return ("pass", "")


def filter_year_founded(company: dict, year_min: int | None, year_max: int | None) -> tuple[str, str]:
    if year_min is None and year_max is None:
        return ("pass", "")

    year = company.get("year_founded")
    if year is None:
        return ("uncertain", "year founded not available")

    year = int(year)
    if year_min is not None and year < year_min:
        return ("fail", f"founded {year}, required after {year_min}")
    if year_max is not None and year > year_max:
        return ("fail", f"founded {year}, required before {year_max}")
    return ("pass", "")


# ── Main filter engine ─────────────────────────────────────────────────────────

FILTERS = [
    ("is_public",    filter_is_public),
    ("country",      filter_country),
    ("revenue",      filter_revenue),
    ("employees",    filter_employees),
    ("year_founded", filter_year_founded),
]


def apply_hard_filters(companies: list[dict], constraints: dict) -> dict:
    """
    Apply all hard filters to the company list.

    Args:
        companies:   List of processed company dicts (from companies_processed.json)
        constraints: The hard_constraints dict from Stage 0 (query_analyzer output)

    Returns:
        {
          "pass":      [list of companies that clearly match],
          "uncertain": [list of companies with missing data — kept for downstream],
          "fail":      [list of companies that clearly don't match],
          "stats":     summary counts and filter breakdown,
        }
    """
    hc = constraints

    results = {"pass": [], "uncertain": [], "fail": []}
    filter_hit_counts = {name: 0 for name, _ in FILTERS}

    for company in companies:
        company_result = "pass"       # optimistic default
        fail_reasons   = []
        uncertain_reasons = []

        # Run each filter
        outcomes = {
            "is_public":    filter_is_public(company, hc.get("is_public")),
            "country":      filter_country(company, hc.get("country_codes", [])),
            "revenue":      filter_revenue(company, hc.get("revenue_min"), hc.get("revenue_max")),
            "employees":    filter_employees(company, hc.get("employee_min"), hc.get("employee_max")),
            "year_founded": filter_year_founded(company, hc.get("year_founded_min"), hc.get("year_founded_max")),
        }

        for filter_name, (verdict, reason) in outcomes.items():
            if verdict == "fail":
                company_result = "fail"
                fail_reasons.append(f"{filter_name}: {reason}")
                filter_hit_counts[filter_name] += 1
            elif verdict == "uncertain" and company_result != "fail":
                company_result = "uncertain"
                uncertain_reasons.append(f"{filter_name}: {reason}")

        # Attach filter metadata to the company record
        company["_filter_result"]   = company_result
        company["_filter_reasons"]  = fail_reasons or uncertain_reasons

        results[company_result].append(company)

    stats = {
        "total":     len(companies),
        "pass":      len(results["pass"]),
        "uncertain": len(results["uncertain"]),
        "fail":      len(results["fail"]),
        "filter_hits": filter_hit_counts,
    }

    return {**results, "stats": stats}


def get_candidates(filter_output: dict) -> list[dict]:
    """
    Return companies that should proceed to semantic ranking (Stage 2).
    This is the union of 'pass' and 'uncertain' — we keep uncertain rather
    than silently dropping companies with missing data.
    """
    return filter_output["pass"] + filter_output["uncertain"]


# ── Standalone test ────────────────────────────────────────────────────────────

def load_companies(path: str = "data/companies_processed.json") -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    import sys

    companies = load_companies()
    print(f"Loaded {len(companies)} companies")
    print()

    # Test cases — mirroring real query analyzer outputs
    test_cases = [
        {
            "name": "Public software companies with more than 1,000 employees",
            "constraints": {
                "is_public": True, "country_codes": [],
                "revenue_min": None, "revenue_max": None,
                "employee_min": 1000, "employee_max": None,
                "year_founded_min": None, "year_founded_max": None,
            }
        },
        {
            "name": "Logistic companies in Romania",
            "constraints": {
                "is_public": None, "country_codes": ["ro"],
                "revenue_min": None, "revenue_max": None,
                "employee_min": None, "employee_max": None,
                "year_founded_min": None, "year_founded_max": None,
            }
        },
        {
            "name": "Construction companies in the United States with revenue over $50 million",
            "constraints": {
                "is_public": None, "country_codes": ["us"],
                "revenue_min": 50_000_000, "revenue_max": None,
                "employee_min": None, "employee_max": None,
                "year_founded_min": None, "year_founded_max": None,
            }
        },
        {
            "name": "Clean energy startups founded after 2018 with fewer than 200 employees",
            "constraints": {
                "is_public": None, "country_codes": [],
                "revenue_min": None, "revenue_max": None,
                "employee_min": None, "employee_max": 200,
                "year_founded_min": 2018, "year_founded_max": None,
            }
        },
        {
            "name": "Packaging supplier for cosmetics (no geographic constraint)",
            "constraints": {
                "is_public": None, "country_codes": [],
                "revenue_min": None, "revenue_max": None,
                "employee_min": None, "employee_max": None,
                "year_founded_min": None, "year_founded_max": None,
            }
        },
    ]

    for tc in test_cases:
        output = apply_hard_filters(companies, tc["constraints"])
        s = output["stats"]
        candidates = get_candidates(output)
        print(f"Query : {tc['name']}")
        print(f"  Pass      : {s['pass']:3d}  |  Uncertain: {s['uncertain']:3d}  |  Fail: {s['fail']:3d}")
        print(f"  Candidates for Stage 2: {len(candidates)}")
        print(f"  Filter hits: { {k:v for k,v in s['filter_hits'].items() if v > 0} }")

        # Show a sample of what failed
        if output["fail"]:
            sample_fail = output["fail"][0]
            print(f"  Sample fail: {sample_fail.get('operational_name')} — {sample_fail['_filter_reasons']}")
        print()

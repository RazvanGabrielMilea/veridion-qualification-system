"""
query_analyzer.py  —  Stage 0: Query Understanding
----------------------------------------------------
Takes a raw user query and uses a local LLM (llama3.1:8b via Ollama) to produce
a structured understanding of what's being asked.

This runs ONCE per query (not per company), so it can afford to be thorough.

Output schema:
  hard_constraints  — deterministic filters (country, revenue, employees, etc.)
  query_type        — "structured" | "semantic" | "mixed"
  target_profile    — a rich description of the ideal matching company
  key_terms         — important industry/domain keywords
  implied_role      — the role the target company plays in its ecosystem
  reasoning         — how the query was interpreted

Can be used as a module (import analyze_query) or run standalone for testing.
"""

import json
import re
import requests

# ── Configuration ─────────────────────────────────────────────────────────────

OLLAMA_URL   = "http://localhost:11434"
LLM_MODEL    = "llama3.1:8b"
TIMEOUT      = 120  # seconds — LLM can be slow on first call (model cold-start)

# Country name → ISO code mapping (covers the dataset's countries + common ones)
COUNTRY_NAME_TO_CODE = {
    "united states": "us", "usa": "us", "us": "us", "america": "us",
    "germany": "de", "deutschland": "de",
    "france": "fr",
    "romania": "ro",
    "switzerland": "ch",
    "sweden": "se",
    "norway": "no",
    "denmark": "dk",
    "finland": "fi",
    "scandinavia": ["se", "no", "dk"],        # expands to multiple
    "nordic": ["se", "no", "dk", "fi"],       # expands to multiple
    "united kingdom": "gb", "uk": "gb", "england": "gb", "britain": "gb",
    "spain": "es",
    "italy": "it",
    "netherlands": "nl", "holland": "nl",
    "belgium": "be",
    "austria": "at",
    "poland": "pl",
    "portugal": "pt",
    "china": "cn",
    "japan": "jp",
    "india": "in",
    "canada": "ca",
    "australia": "au",
    "luxembourg": "lu",
    "europe": ["de", "fr", "gb", "it", "es", "nl", "se", "no", "dk",
               "fi", "ch", "pl", "be", "at", "ro", "pt", "lu"],
}

# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a query understanding system for a B2B company database search engine.
Your job is to analyze a user's natural language query and extract structured information
that will be used to find matching companies from a database.

The database contains company records with fields like: website, name, address (country/city),
employee_count, revenue, year_founded, description, business_model, core_offerings,
target_markets, primary_naics industry code, and is_public (boolean).

You must return ONLY valid JSON — no explanation, no markdown, no extra text."""

def build_prompt(query: str) -> str:
    return f"""Analyze this company search query and return a JSON object.

Query: "{query}"

Return EXACTLY this JSON structure (no extra fields, no comments):

{{
  "hard_constraints": {{
    "is_public": <true | false | null>,
    "country_codes": <array of ISO 2-letter codes — ONLY if a country/region is EXPLICITLY named in the query, otherwise MUST be []>,
    "revenue_min": <number in USD or null — e.g. 50000000 for $50M>,
    "revenue_max": <number in USD or null>,
    "employee_min": <integer or null>,
    "employee_max": <integer or null>,
    "year_founded_min": <integer or null — e.g. 2018 for "founded after 2018">,
    "year_founded_max": <integer or null>
  }},
  "query_type": <"structured" if mainly field filters | "semantic" if mainly meaning/role | "mixed" if both>,
  "target_profile": "<REQUIRED — 2-4 sentences describing the ideal matching company. What does it do? Who does it serve? What sector? What role does it play? Be concrete — never leave this empty.>",
  "key_terms": <array of 3-8 important domain/industry keywords extracted from the query>,
  "implied_role": <"manufacturer" | "supplier" | "service_provider" | "competitor" | "platform" | "direct">,
  "reasoning": "<REQUIRED — 1-2 sentences explaining how you interpreted the query and any ambiguities. Never leave this empty.>"
}}

Critical rules:
- country_codes MUST be [] unless the query explicitly names a geography (country, region, or continent)
  BAD: adding "ro" because the query mentions cosmetics brands (no geography mentioned)
  GOOD: adding "fr" for "companies in France"
- Scandinavia = ["se","no","dk"] | Nordic = ["se","no","dk","fi"] | Europe = ["de","fr","gb","it","es","nl","se","no","dk","fi","ch","pl","be","at","ro","pt","lu"]
- "startup" → year_founded_min: 2018 | "large company" → employee_min: 1000 | "SME/small" → employee_max: 250
- Revenue: $50M = 50000000, $1B = 1000000000
- implied_role = "supplier" when query asks for companies that supply/provide materials TO another industry
- implied_role = "competitor" when query asks for companies competing with another type
- implied_role = "manufacturer" when query asks for companies that make/produce physical goods
- implied_role = "direct" when the company itself IS what's being described (most common)
- is_public must be null unless the query explicitly uses words like "public", "listed", "traded", "private" — never infer it from company size or industry
- target_profile and reasoning are ALWAYS required — never return empty strings for these fields

Query: "{query}"
"""

# ── LLM call ──────────────────────────────────────────────────────────────────

def call_llm(prompt: str) -> str | None:
    """
    Call Ollama chat API with JSON mode enabled.
    Returns the raw response string or None on failure.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                "stream": False,
                "format": "json",       # Ollama forces valid JSON output
                "options": {
                    "temperature": 0.1, # Low temperature = consistent, deterministic
                    "num_predict": 800,
                }
            },
            timeout=TIMEOUT
        )
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"]
    except requests.exceptions.Timeout:
        print(f"  Warning: LLM call timed out after {TIMEOUT}s")
        return None
    except Exception as e:
        print(f"  Warning: LLM call failed — {e}")
        return None


# ── JSON parsing & validation ─────────────────────────────────────────────────

def parse_llm_response(raw: str) -> dict | None:
    """
    Parse and validate the LLM's JSON response.
    Tries multiple extraction strategies before giving up.
    """
    if not raw:
        return None

    # Strategy 1: direct parse (works when format=json is respected)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strategy 2: extract first JSON object from response
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    print(f"  Warning: could not parse LLM response as JSON")
    return None


def expand_country_codes(codes: list) -> list:
    """
    Expand any regional codes (e.g. 'scandinavia') into individual country codes.
    The LLM might use full names despite instructions — normalise them.
    """
    result = set()
    for code in codes:
        code_lower = code.lower().strip()
        mapped = COUNTRY_NAME_TO_CODE.get(code_lower, code_lower)
        if isinstance(mapped, list):
            result.update(mapped)
        else:
            result.add(mapped)
    return sorted(result)


def validate_and_normalise(parsed: dict, query: str) -> dict:
    """
    Validate the parsed response, fill in defaults for missing fields,
    and normalise values to expected types.
    """
    # Ensure top-level keys exist
    result = {
        "query": query,
        "hard_constraints": {},
        "query_type": "mixed",
        "target_profile": "",
        "key_terms": [],
        "implied_role": "direct",
        "reasoning": "",
    }

    # Merge what the LLM provided
    result.update({k: v for k, v in parsed.items() if k in result})

    # ── hard_constraints ──────────────────────────────────────────
    hc = parsed.get("hard_constraints", {})
    if not isinstance(hc, dict):
        hc = {}

    constraints = {}

    # is_public: keep as bool or None
    ip = hc.get("is_public")
    constraints["is_public"] = bool(ip) if ip is not None else None

    # country_codes: normalise and expand
    raw_codes = hc.get("country_codes", [])
    if isinstance(raw_codes, str):
        raw_codes = [raw_codes]
    constraints["country_codes"] = expand_country_codes(raw_codes) if raw_codes else []

    # numeric constraints: ensure they're numbers or None
    for field in ["revenue_min", "revenue_max", "employee_min", "employee_max",
                  "year_founded_min", "year_founded_max"]:
        val = hc.get(field)
        if val is not None:
            try:
                constraints[field] = float(val) if "revenue" in field else int(val)
            except (ValueError, TypeError):
                constraints[field] = None
        else:
            constraints[field] = None

    result["hard_constraints"] = constraints

    # ── query_type ────────────────────────────────────────────────
    qt = result.get("query_type", "mixed")
    if qt not in ("structured", "semantic", "mixed"):
        result["query_type"] = "mixed"

    # ── key_terms ─────────────────────────────────────────────────
    kt = result.get("key_terms", [])
    if isinstance(kt, str):
        kt = [t.strip() for t in kt.split(",")]
    result["key_terms"] = [str(t) for t in kt if t]

    # ── implied_role ──────────────────────────────────────────────
    valid_roles = {"manufacturer", "supplier", "service_provider",
                   "competitor", "platform", "direct"}
    if result.get("implied_role") not in valid_roles:
        result["implied_role"] = "direct"

    # ── safety guards: never allow empty profile or reasoning ─────
    if not result.get("target_profile", "").strip():
        result["target_profile"] = build_fallback_profile(query, result.get("key_terms", []))

    if not result.get("reasoning", "").strip():
        result["reasoning"] = f"Query interpreted as a {result['query_type']} search for {result['implied_role']} companies."

    return result


def build_fallback_profile(query: str, key_terms: list) -> str:
    """
    Build a minimal but useful target profile when the LLM fails.
    Better than just echoing the query — adds some structure.
    """
    terms_str = ", ".join(key_terms[:5]) if key_terms else query
    return (
        f"A company operating in the following domain: {query}. "
        f"Key characteristics to look for: {terms_str}. "
        f"The company should directly match the described industry, geography, and role."
    )


def fallback_analysis(query: str) -> dict:
    """
    Rule-based fallback when the LLM fails completely.
    Extracts basic constraints using keyword matching.
    """
    print("  Using rule-based fallback analysis...")
    query_lower = query.lower()

    hc = {
        "is_public": None,
        "country_codes": [],
        "revenue_min": None, "revenue_max": None,
        "employee_min": None, "employee_max": None,
        "year_founded_min": None, "year_founded_max": None,
    }

    # Public/private
    if "public" in query_lower:
        hc["is_public"] = True
    elif "private" in query_lower:
        hc["is_public"] = False

    # Countries (simple keyword scan)
    for name, code in COUNTRY_NAME_TO_CODE.items():
        if name in query_lower:
            if isinstance(code, list):
                hc["country_codes"].extend(code)
            else:
                hc["country_codes"].append(code)
    hc["country_codes"] = sorted(set(hc["country_codes"]))

    # Employee thresholds ("more than 1,000 employees")
    emp_match = re.search(r'(\d[\d,]*)\s*employees', query_lower)
    if emp_match:
        emp_val = int(emp_match.group(1).replace(",", ""))
        if "more than" in query_lower or "over" in query_lower or "greater" in query_lower:
            hc["employee_min"] = emp_val
        elif "fewer than" in query_lower or "under" in query_lower or "less than" in query_lower:
            hc["employee_max"] = emp_val

    # Revenue thresholds ("revenue over $50 million")
    rev_match = re.search(r'\$?([\d.]+)\s*(million|billion|m|b)\b', query_lower)
    if rev_match:
        amount = float(rev_match.group(1))
        unit = rev_match.group(2).lower()
        multiplier = 1_000_000_000 if unit in ("billion", "b") else 1_000_000
        rev_val = amount * multiplier
        if "over" in query_lower or "more than" in query_lower:
            hc["revenue_min"] = rev_val
        elif "under" in query_lower or "less than" in query_lower:
            hc["revenue_max"] = rev_val

    # Year founded
    year_match = re.search(r'(?:after|since|founded.*?)\b(20\d{2})\b', query_lower)
    if year_match:
        hc["year_founded_min"] = int(year_match.group(1))

    # Implied role
    role = "direct"
    if any(w in query_lower for w in ["supply", "supplier", "supplying", "provides materials"]):
        role = "supplier"
    elif any(w in query_lower for w in ["competing", "competitor", "compete", "rival"]):
        role = "competitor"
    elif any(w in query_lower for w in ["manufacture", "manufacturer", "manufacturing"]):
        role = "manufacturer"

    key_terms = [w.strip(".,") for w in query.split() if len(w) > 4]
    return {
        "query": query,
        "hard_constraints": hc,
        "query_type": "mixed",
        "target_profile": build_fallback_profile(query, key_terms),
        "key_terms": key_terms,
        "implied_role": role,
        "reasoning": "Rule-based fallback analysis (LLM unavailable or timed out).",
    }


# ── Public API ────────────────────────────────────────────────────────────────

def analyze_query(query: str, verbose: bool = False) -> dict:
    """
    Main entry point. Analyzes a query and returns structured understanding.

    Args:
        query:   The raw user query string
        verbose: If True, print intermediate steps

    Returns:
        A dict with keys: query, hard_constraints, query_type,
        target_profile, key_terms, implied_role, reasoning
    """
    if verbose:
        print(f"\n  Analyzing: \"{query}\"")

    prompt   = build_prompt(query)
    raw      = call_llm(prompt)
    parsed   = parse_llm_response(raw)

    if parsed is None:
        return fallback_analysis(query)

    result = validate_and_normalise(parsed, query)

    if verbose:
        print(f"  Type:     {result['query_type']}")
        print(f"  Role:     {result['implied_role']}")
        print(f"  Countries:{result['hard_constraints']['country_codes']}")
        print(f"  Profile:  {result['target_profile'][:120]}...")

    return result


# ── Standalone test ───────────────────────────────────────────────────────────

TEST_QUERIES = [
    "Logistic companies in Romania",
    "Public software companies with more than 1,000 employees.",
    "Food and beverage manufacturers in France",
    "Companies that could supply packaging materials for a direct-to-consumer cosmetics brand",
    "Construction companies in the United States with revenue over $50 million",
    "Pharmaceutical companies in Switzerland",
    "B2B SaaS companies providing HR solutions in Europe",
    "Clean energy startups founded after 2018 with fewer than 200 employees",
    "Fast-growing fintech companies competing with traditional banks in Europe.",
    "E-commerce companies using Shopify or similar platforms",
    "Renewable energy equipment manufacturers in Scandinavia",
    "Companies that manufacture or supply critical components for electric vehicle battery production",
]

def print_analysis(result: dict):
    hc = result["hard_constraints"]
    print(f"\n{'─'*60}")
    print(f"Query     : {result['query']}")
    print(f"Type      : {result['query_type']}  |  Role: {result['implied_role']}")
    print(f"Countries : {hc['country_codes'] or '(any)'}")
    print(f"Public    : {hc['is_public']}")
    print(f"Employees : {hc['employee_min']} – {hc['employee_max']}")
    print(f"Revenue   : {hc['revenue_min']} – {hc['revenue_max']}")
    print(f"Founded   : {hc['year_founded_min']} – {hc['year_founded_max']}")
    print(f"Key terms : {result['key_terms']}")
    print(f"Profile   : {result['target_profile']}")
    print(f"Reasoning : {result['reasoning']}")


if __name__ == "__main__":
    print("=" * 60)
    print("  STAGE 0 — Query Analyzer Test")
    print("=" * 60)
    print(f"  Model: {LLM_MODEL}")
    print(f"  Testing {len(TEST_QUERIES)} queries...\n")

    results = []
    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"[{i:2d}/{len(TEST_QUERIES)}] Processing...", end="\r")
        result = analyze_query(query)
        results.append(result)
        print_analysis(result)

    print(f"\n{'='*60}")
    print(f"  Done. All {len(TEST_QUERIES)} queries analyzed.")
    print(f"{'='*60}")

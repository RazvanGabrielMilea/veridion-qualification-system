"""
llm_qualifier.py  —  Stage 3: LLM-Based Qualification & Final Ranking
----------------------------------------------------------------------
Takes the top candidates from Stage 2 and uses a local LLM to make a
final, reasoned qualification decision for each company.

Key design decisions:

  BATCHING: We send 10 companies per LLM call instead of 1. This is 10x
  cheaper and often produces better results because the model can compare
  companies relatively rather than evaluating each in isolation.

  CONFIDENCE THRESHOLDS: Each company gets a score 1-10. We split into:
    - score >= 7  → QUALIFIED   (high confidence match)
    - score 4-6   → BORDERLINE  (uncertain — included but flagged)
    - score <= 3  → REJECTED    (high confidence non-match)

  STRUCTURED OUTPUT: We ask for JSON so results are machine-parseable.
  The model also provides a brief reason for each score — useful for
  debugging and the writeup.

  GRACEFUL DEGRADATION: If the LLM call fails, we fall back to the
  semantic similarity score from Stage 2 to preserve the ranking.
"""

import json
import re
import time
import requests
from typing import Any

# ── Configuration ─────────────────────────────────────────────────────────────

OLLAMA_URL  = "http://localhost:11434"
LLM_MODEL   = "llama3.1:8b"
TIMEOUT     = 120

BATCH_SIZE  = 8     # companies per LLM call (smaller = more reliable JSON)
CALL_DELAY  = 0.2   # seconds between batch calls

# Confidence thresholds
QUALIFIED_THRESHOLD  = 7   # score >= this → QUALIFIED
REJECTED_THRESHOLD   = 3   # score <= this → REJECTED
# Between REJECTED_THRESHOLD and QUALIFIED_THRESHOLD → BORDERLINE


# ── Prompt construction ────────────────────────────────────────────────────────

def build_batch_prompt(query: str, query_analysis: dict, companies: list[dict]) -> str:
    """
    Build a prompt that asks the LLM to score a batch of companies.
    """
    profile    = query_analysis.get("target_profile", query)
    key_terms  = ", ".join(query_analysis.get("key_terms", []))
    role       = query_analysis.get("implied_role", "direct")

    # Build compact company summaries for the prompt
    company_summaries = []
    for i, company in enumerate(companies):
        name     = company.get("operational_name") or company.get("website") or "Unknown"
        location = company.get("_location") or "Unknown location"
        desc     = (company.get("description") or "")[:200]
        offerings = ", ".join((company.get("core_offerings") or [])[:4])
        markets   = ", ".join((company.get("target_markets") or [])[:3])
        biz_model = ", ".join((company.get("business_model") or [])[:3])

        summary = f"""[{i+1}] {name} | {location}
  Description: {desc}
  Offerings: {offerings}
  Markets: {markets}
  Model: {biz_model}"""
        company_summaries.append(summary)

    companies_text = "\n\n".join(company_summaries)

    role_instruction = {
        "supplier":         "These companies must SUPPLY or PROVIDE the described materials/services TO the target industry. They should NOT be end-users of the product.",
        "competitor":       "These companies must COMPETE with the described type of company, offering similar or substitute services in the same market.",
        "manufacturer":     "These companies must MANUFACTURE or PRODUCE physical goods relevant to the described domain.",
        "service_provider": "These companies must PROVIDE SERVICES (not products) in the described domain.",
        "platform":         "These companies must OPERATE A PLATFORM connecting buyers and sellers or enabling digital transactions in this domain.",
        "direct":           "These companies must directly BE what the query describes — operating in the described industry and geography.",
    }.get(role, "These companies must directly match the described industry and context.")

    return f"""You are evaluating whether companies match a specific search query.

SEARCH QUERY: "{query}"

IDEAL COMPANY PROFILE:
{profile}

KEY TERMS: {key_terms}

MATCHING RULE: {role_instruction}

COMPANIES TO EVALUATE:

{companies_text}

For each company, provide a score from 1 to 10:
  9-10: Perfect match — clearly and directly satisfies the query
  7-8:  Good match — satisfies the main intent with minor gaps
  4-6:  Borderline — partially matches but with significant uncertainty
  2-3:  Weak match — tangentially related but does not satisfy the query
  1:    No match — clearly irrelevant

Return a JSON object with a "scores" key containing an array — one entry per company.
You MUST include ALL {len(companies)} companies. Do not skip any.

Example format (for 3 companies):
{{"scores": [
  {{"id": 1, "score": 8, "reason": "Directly provides logistics services in Romania."}},
  {{"id": 2, "score": 2, "reason": "Oil refinery, unrelated to logistics."}},
  {{"id": 3, "score": 5, "reason": "Distributes goods but is not a logistics company."}}
]}}

Now return the same structure for all {len(companies)} companies above."""


# ── LLM call ──────────────────────────────────────────────────────────────────

def call_llm_batch(prompt: str, debug: bool = False) -> str | None:
    """Call Ollama and return raw response string."""
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0.1,
                    "num_predict": 2000,  # increased to handle full batches
                }
            },
            timeout=TIMEOUT
        )
        resp.raise_for_status()
        raw = resp.json()["message"]["content"]
        if debug:
            print(f"\n    [DEBUG] Raw LLM response ({len(raw)} chars):")
            print(f"    {raw[:600]}")
        return raw
    except Exception as e:
        print(f"    Warning: LLM batch call failed — {e}")
        return None


def parse_batch_response(raw: str, expected_count: int) -> list[dict]:
    """
    Parse LLM JSON response into a list of {id, score, reason} dicts.
    Tries multiple strategies in order of reliability.
    """
    if not raw:
        return []

    # Strategy 1: direct JSON parse — handle array and common wrapper objects
    try:
        parsed = json.loads(raw)

        # Bare array: [{...}, {...}]
        if isinstance(parsed, list):
            return _normalise_items(parsed)

        # Object with a list value — check many possible key names
        list_keys = ("scores", "results", "companies", "evaluations",
                     "company_scores", "data", "items", "output")
        for key in list_keys:
            if key in parsed and isinstance(parsed[key], list):
                return _normalise_items(parsed[key])

        # Object where values are dicts (keyed by "1", "2", ... or "company_1", etc.)
        # e.g. {"1": {"score": 5, "reason": "..."}, "2": {...}}
        if all(isinstance(v, dict) for v in parsed.values()):
            items = []
            for k, v in parsed.items():
                # Try to extract numeric id from key
                num = re.search(r'\d+', str(k))
                if num and "score" in v:
                    v["id"] = int(num.group())
                    items.append(v)
            if items:
                return _normalise_items(sorted(items, key=lambda x: x.get("id", 0)))

        # Single object — LLM only returned one company's result
        if "score" in parsed:
            return _normalise_items([parsed])

    except json.JSONDecodeError:
        pass

    # Strategy 2: extract any JSON array from the response text
    match = re.search(r'\[.*?\]', raw, re.DOTALL)
    if match:
        try:
            return _normalise_items(json.loads(match.group()))
        except json.JSONDecodeError:
            pass

    # Strategy 3: extract individual score objects using regex
    # Handles non-JSON-parseable responses by finding {score: N} patterns
    objects = re.findall(r'\{[^{}]{5,500}\}', raw, re.DOTALL)
    found = []
    for obj_str in objects:
        try:
            obj = json.loads(obj_str)
            if "score" in obj:
                found.append(obj)
        except json.JSONDecodeError:
            # Try fixing common issues: trailing commas, single quotes
            try:
                fixed = re.sub(r',\s*([}\]])', r'\1', obj_str)
                fixed = fixed.replace("'", '"')
                obj = json.loads(fixed)
                if "score" in obj:
                    found.append(obj)
            except Exception:
                pass
    if found:
        return _normalise_items(found)

    # Strategy 4: extract just scores and reasons with regex — last resort
    scores  = re.findall(r'"score"\s*:\s*(\d+)', raw)
    reasons = re.findall(r'"reason"\s*:\s*"([^"]{5,200})"', raw)
    if scores:
        fallback = []
        for i, s in enumerate(scores[:expected_count]):
            fallback.append({
                "id": i + 1,
                "score": int(s),
                "reason": reasons[i] if i < len(reasons) else "extracted via regex fallback",
            })
        return fallback

    print(f"    Warning: all parse strategies failed ({len(raw)} chars)")
    return []


def _normalise_items(items: list) -> list[dict]:
    """
    Normalise a list of raw parsed items into consistent dicts.
    Assigns sequential ids if missing.
    """
    result = []
    auto_id = 1
    for item in items:
        if not isinstance(item, dict):
            continue
        if "id" not in item:
            item["id"] = auto_id
        try:
            item["id"] = int(item["id"])
        except (ValueError, TypeError):
            item["id"] = auto_id
        auto_id = item["id"] + 1
        result.append(item)
    return result


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_to_label(score: int | float) -> str:
    if score >= QUALIFIED_THRESHOLD:
        return "QUALIFIED"
    elif score <= REJECTED_THRESHOLD:
        return "REJECTED"
    else:
        return "BORDERLINE"


def fallback_score(company: dict) -> dict:
    """
    When LLM fails, convert the Stage 2 similarity score to a rough
    qualification score so the pipeline can continue.
    """
    sim = company.get("_similarity_score", 0.5)
    # Map similarity [0.3, 1.0] → score [2, 8]
    score = max(1, min(10, int((sim - 0.3) / 0.7 * 6) + 2))
    return {
        "score": score,
        "label": score_to_label(score),
        "reason": f"Fallback: similarity score {sim:.3f} (LLM unavailable)",
        "source": "fallback",
    }


# ── Main qualification function ────────────────────────────────────────────────

def qualify_candidates(
    candidates: list[dict],
    query: str,
    query_analysis: dict,
    verbose: bool = True,
) -> list[dict]:
    """
    Run LLM qualification on a list of candidate companies.

    Processes companies in batches of BATCH_SIZE.
    Returns the full list with qualification scores attached,
    sorted by final score descending.

    Args:
        candidates:     Companies from Stage 2 (already ranked by similarity)
        query:          Original user query string
        query_analysis: Full Stage 0 output
        verbose:        Print progress

    Returns:
        List of companies sorted by LLM score, each with:
          _llm_score      — int 1-10
          _llm_label      — "QUALIFIED" | "BORDERLINE" | "REJECTED"
          _llm_reason     — one-sentence explanation
          _final_score    — combined score (LLM primary, similarity tiebreaker)
    """
    if not candidates:
        return []

    results = []
    total_batches = (len(candidates) + BATCH_SIZE - 1) // BATCH_SIZE

    if verbose:
        print(f"  Qualifying {len(candidates)} candidates in {total_batches} batch(es) of {BATCH_SIZE}...")

    for batch_idx in range(0, len(candidates), BATCH_SIZE):
        batch = candidates[batch_idx : batch_idx + BATCH_SIZE]
        batch_num = batch_idx // BATCH_SIZE + 1

        if verbose:
            print(f"  Batch {batch_num}/{total_batches}: {len(batch)} companies...", end=" ")

        prompt   = build_batch_prompt(query, query_analysis, batch)
        raw      = call_llm_batch(prompt, debug=(batch_num == 1 and verbose))
        parsed   = parse_batch_response(raw, len(batch))

        # Build a lookup from id → result
        score_map = {}
        for item in parsed:
            item_id = item.get("id")
            if item_id is not None:
                score_map[int(item_id)] = item

        # Attach scores to companies
        qualified_count = 0
        for local_idx, company in enumerate(batch, 1):
            score_data = score_map.get(local_idx)

            if score_data:
                score  = int(score_data.get("score", 5))
                score  = max(1, min(10, score))  # clamp to [1, 10]
                label  = score_to_label(score)
                reason = score_data.get("reason", "")
                source = "llm"
            else:
                # LLM didn't return a score for this company — use fallback
                fallback = fallback_score(company)
                score  = fallback["score"]
                label  = fallback["label"]
                reason = fallback["reason"]
                source = "fallback"

            company["_llm_score"]   = score
            company["_llm_label"]   = label
            company["_llm_reason"]  = reason
            company["_score_source"] = source

            # Final score combines LLM score (primary) with similarity (tiebreaker)
            sim = company.get("_similarity_score", 0.5)
            company["_final_score"] = score + (sim * 0.1)  # similarity worth < 1 point

            if label == "QUALIFIED":
                qualified_count += 1

            results.append(company)

        if verbose:
            print(f"✓ ({qualified_count} qualified)")

        if batch_idx + BATCH_SIZE < len(candidates):
            time.sleep(CALL_DELAY)

    # Sort by final score descending
    results.sort(key=lambda c: c["_final_score"], reverse=True)

    return results


def get_qualified(results: list[dict]) -> list[dict]:
    """Return only QUALIFIED companies (score >= threshold)."""
    return [c for c in results if c.get("_llm_label") == "QUALIFIED"]


def get_qualified_and_borderline(results: list[dict]) -> list[dict]:
    """Return QUALIFIED + BORDERLINE companies."""
    return [c for c in results if c.get("_llm_label") in ("QUALIFIED", "BORDERLINE")]


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    import sys
    sys.path.insert(0, ".")
    from hard_filter import apply_hard_filters, get_candidates, load_companies
    from semantic_ranker import rank_candidates, load_embeddings

    print("=" * 60)
    print("  STAGE 3 — LLM Qualifier Test")
    print("=" * 60)

    companies  = load_companies()
    embeddings = load_embeddings()
    print(f"  Loaded {len(companies)} companies\n")

    # Test on the hardest query: Romania logistics
    # (Stage 2 scored it weakly — Stage 3 should fix the ranking)
    test_query = "Logistic companies in Romania"
    test_analysis = {
        "query": test_query,
        "target_profile": (
            "A company that specializes in logistics services, serving clients across "
            "various industries by providing transportation, freight forwarding, "
            "warehousing, and supply chain management solutions in Romania."
        ),
        "key_terms": ["logistics", "freight", "transportation", "warehousing", "supply chain"],
        "implied_role": "direct",
        "hard_constraints": {
            "is_public": None, "country_codes": ["ro"],
            "revenue_min": None, "revenue_max": None,
            "employee_min": None, "employee_max": None,
            "year_founded_min": None, "year_founded_max": None,
        }
    }

    # Stage 1
    filter_output = apply_hard_filters(companies, test_analysis["hard_constraints"])
    stage1_candidates = get_candidates(filter_output)
    print(f"Stage 1: {len(stage1_candidates)} candidates after hard filter")

    # Stage 2
    stage2_ranked = rank_candidates(
        candidates=stage1_candidates,
        query_analysis=test_analysis,
        all_companies=companies,
        all_embeddings=embeddings,
        top_n=20,
    )
    print(f"Stage 2: top {len(stage2_ranked)} after semantic ranking")

    # Stage 3
    print()
    stage3_results = qualify_candidates(
        candidates=stage2_ranked,
        query=test_query,
        query_analysis=test_analysis,
        verbose=True,
    )

    print(f"\n{'─'*60}")
    print(f"FINAL RESULTS for: \"{test_query}\"")
    print(f"{'─'*60}")

    qualified    = get_qualified(stage3_results)
    borderline   = [c for c in stage3_results if c.get("_llm_label") == "BORDERLINE"]
    rejected     = [c for c in stage3_results if c.get("_llm_label") == "REJECTED"]

    print(f"  QUALIFIED  : {len(qualified)}")
    print(f"  BORDERLINE : {len(borderline)}")
    print(f"  REJECTED   : {len(rejected)}")
    print()

    print("TOP QUALIFIED COMPANIES:")
    for c in qualified[:10]:
        print(f"  [{c['_llm_score']:2d}/10] {c.get('operational_name'):35s} | {c.get('_location', '?'):20s}")
        print(f"         {c['_llm_reason']}")

    if borderline:
        print("\nBORDERLINE:")
        for c in borderline[:5]:
            print(f"  [{c['_llm_score']:2d}/10] {c.get('operational_name'):35s} | {c.get('_location', '?'):20s}")
            print(f"         {c['_llm_reason']}")

    if rejected:
        print(f"\nREJECTED (sample):")
        for c in rejected[:3]:
            print(f"  [{c['_llm_score']:2d}/10] {c.get('operational_name'):35s}")
            print(f"         {c['_llm_reason']}")

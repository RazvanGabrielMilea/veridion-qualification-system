"""
solution.py  —  Main Pipeline Orchestrator
-------------------------------------------
Wires all four stages together into a single end-to-end system.

Pipeline:
  Stage 0  query_analyzer   → understand the query (1 LLM call)
  Stage 1  hard_filter      → deterministic field filters (0 LLM calls)
  Stage 2  semantic_ranker  → embedding similarity (1 embedding call)
  Stage 3  llm_qualifier    → LLM batch qualification (N/BATCH_SIZE calls)

Usage:
  # Run all 12 test queries and save results
  python solution.py

  # Run a single custom query
  python solution.py --query "B2B SaaS HR companies in Europe"

  # Run without Stage 3 (faster, embedding-only)
  python solution.py --no-llm

Output:
  results/results.json   — full structured results for all queries
  results/summary.txt    — human-readable summary
"""

import json
import os
import time
import argparse
import numpy as np

from query_analyzer import analyze_query
from hard_filter    import apply_hard_filters, get_candidates, load_companies
from semantic_ranker import rank_candidates, load_embeddings
from llm_qualifier  import qualify_candidates, get_qualified, get_qualified_and_borderline

# ── Configuration ─────────────────────────────────────────────────────────────

COMPANIES_FILE  = "data/companies_processed.json"
EMBEDDINGS_FILE = "data/embeddings.npy"
RESULTS_DIR     = "results"

# Stage 2: how many candidates pass to Stage 3
SEMANTIC_TOP_N  = 50

# Final output: include borderline companies (flagged) alongside qualified
INCLUDE_BORDERLINE = True

# The 12 test queries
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


# ── Core pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    query: str,
    companies: list[dict],
    embeddings: np.ndarray,
    use_llm: bool = True,
    verbose: bool = True,
    top_n: int = SEMANTIC_TOP_N,
) -> dict:
    """
    Run the full 4-stage pipeline for a single query.

    Returns a dict with:
      query           — original query string
      query_analysis  — Stage 0 structured output
      stage1_stats    — filter counts
      results         — final ranked list of matching companies
      timing          — seconds per stage
    """
    if verbose:
        print(f"\n{'═'*65}")
        print(f"  QUERY: {query}")
        print(f"{'═'*65}")

    timing = {}

    # ── Stage 0: Query Understanding ──────────────────────────────────────────
    t0 = time.time()
    if verbose:
        print(f"\n[Stage 0] Analyzing query...")
    query_analysis = analyze_query(query, verbose=False)
    timing["stage0"] = round(time.time() - t0, 2)

    hc = query_analysis["hard_constraints"]
    if verbose:
        print(f"  Type     : {query_analysis['query_type']}  |  Role: {query_analysis['implied_role']}")
        print(f"  Countries: {hc['country_codes'] or '(any)'}")
        print(f"  Filters  : public={hc['is_public']} | "
              f"emp={hc['employee_min']}-{hc['employee_max']} | "
              f"rev={hc['revenue_min']}-{hc['revenue_max']} | "
              f"yr={hc['year_founded_min']}-{hc['year_founded_max']}")
        print(f"  Profile  : {query_analysis['target_profile'][:100]}...")

    # ── Stage 1: Hard Filtering ────────────────────────────────────────────────
    t1 = time.time()
    if verbose:
        print(f"\n[Stage 1] Applying hard filters...")
    filter_output   = apply_hard_filters(companies, hc)
    stage1_candidates = get_candidates(filter_output)
    timing["stage1"] = round(time.time() - t1, 2)

    s = filter_output["stats"]
    if verbose:
        print(f"  Pass: {s['pass']}  |  Uncertain: {s['uncertain']}  |  "
              f"Fail: {s['fail']}  |  Candidates: {len(stage1_candidates)}")

    if not stage1_candidates:
        if verbose:
            print("  No candidates after Stage 1 — returning empty results")
        return _build_result(query, query_analysis, filter_output["stats"], [], timing)

    # ── Stage 2: Semantic Ranking ──────────────────────────────────────────────
    t2 = time.time()
    if verbose:
        print(f"\n[Stage 2] Semantic ranking {len(stage1_candidates)} candidates...")
    stage2_ranked = rank_candidates(
        candidates     = stage1_candidates,
        query_analysis = query_analysis,
        all_companies  = companies,
        all_embeddings = embeddings,
        top_n          = top_n,
    )
    timing["stage2"] = round(time.time() - t2, 2)

    if verbose:
        print(f"  Top {len(stage2_ranked)} candidates selected")
        if stage2_ranked:
            top = stage2_ranked[0]
            print(f"  Best match: {top.get('operational_name')} "
                  f"(sim={top.get('_similarity_score', 0):.3f})")

    # ── Stage 3: LLM Qualification ────────────────────────────────────────────
    if use_llm and stage2_ranked:
        t3 = time.time()
        if verbose:
            print(f"\n[Stage 3] LLM qualification...")
        stage3_results = qualify_candidates(
            candidates     = stage2_ranked,
            query          = query,
            query_analysis = query_analysis,
            verbose        = verbose,
        )
        timing["stage3"] = round(time.time() - t3, 2)

        if INCLUDE_BORDERLINE:
            final_companies = get_qualified_and_borderline(stage3_results)
        else:
            final_companies = get_qualified(stage3_results)

    else:
        # Skip Stage 3 — use Stage 2 ranking directly
        # Assign pseudo-scores based on similarity for consistent output format
        for i, c in enumerate(stage2_ranked):
            sim = c.get("_similarity_score", 0.5)
            c["_llm_score"]  = round(sim * 10, 1)
            c["_llm_label"]  = "QUALIFIED" if sim >= 0.75 else "BORDERLINE"
            c["_llm_reason"] = f"Similarity score: {sim:.3f} (LLM stage skipped)"
            c["_final_score"] = sim
        final_companies = stage2_ranked
        timing["stage3"] = 0.0

    timing["total"] = round(sum(timing.values()), 2)

    if verbose:
        qualified_count  = sum(1 for c in final_companies if c.get("_llm_label") == "QUALIFIED")
        borderline_count = sum(1 for c in final_companies if c.get("_llm_label") == "BORDERLINE")
        print(f"\n{'─'*65}")
        print(f"  RESULTS: {qualified_count} qualified, {borderline_count} borderline")
        print(f"  Timing : Stage0={timing['stage0']}s | Stage1={timing['stage1']}s | "
              f"Stage2={timing['stage2']}s | Stage3={timing.get('stage3', 0)}s")
        print(f"  Total  : {timing['total']}s")
        _print_top_results(final_companies, n=8)

    return _build_result(query, query_analysis, filter_output["stats"], final_companies, timing)


# ── Output helpers ─────────────────────────────────────────────────────────────

def _build_result(query, analysis, stage1_stats, companies, timing) -> dict:
    """Construct the structured result dict for a single query."""
    return {
        "query":          query,
        "query_analysis": {
            "query_type":   analysis.get("query_type"),
            "implied_role": analysis.get("implied_role"),
            "key_terms":    analysis.get("key_terms"),
            "hard_constraints": analysis.get("hard_constraints"),
            "target_profile":   analysis.get("target_profile"),
        },
        "stage1_stats": stage1_stats,
        "summary": {
            "total_results":     len(companies),
            "qualified_count":   sum(1 for c in companies if c.get("_llm_label") == "QUALIFIED"),
            "borderline_count":  sum(1 for c in companies if c.get("_llm_label") == "BORDERLINE"),
        },
        "results": [_company_to_output(c) for c in companies],
        "timing":  timing,
    }


def _company_to_output(company: dict) -> dict:
    """Serialise a company dict to clean output format."""
    return {
        "name":             company.get("operational_name") or company.get("website"),
        "website":          company.get("website"),
        "location":         company.get("_location"),
        "description":      (company.get("description") or "")[:300],
        "core_offerings":   (company.get("core_offerings") or [])[:5],
        "target_markets":   company.get("target_markets") or [],
        "business_model":   company.get("business_model") or [],
        "employee_count":   company.get("employee_count"),
        "revenue":          company.get("revenue"),
        "year_founded":     company.get("year_founded"),
        "is_public":        company.get("is_public"),
        "qualification": {
            "label":            company.get("_llm_label", "UNKNOWN"),
            "score":            company.get("_llm_score"),
            "reason":           company.get("_llm_reason", ""),
            "similarity_score": round(company.get("_similarity_score", 0), 4),
            "filter_result":    company.get("_filter_result"),
        },
    }


def _print_top_results(companies: list[dict], n: int = 8):
    """Print a formatted preview of the top results."""
    print()
    for c in companies[:n]:
        label  = c.get("_llm_label", "?")
        score  = c.get("_llm_score", "?")
        name   = (c.get("operational_name") or "?")[:35]
        loc    = (c.get("_location") or "?")[:25]
        reason = (c.get("_llm_reason") or "")[:80]
        marker = "✓" if label == "QUALIFIED" else "~" if label == "BORDERLINE" else "✗"
        print(f"  {marker} [{score:>4}] {name:<35} | {loc}")
        if reason:
            print(f"           {reason}")


def save_results(all_results: list[dict], output_dir: str = RESULTS_DIR):
    """Save results to JSON and a human-readable summary."""
    os.makedirs(output_dir, exist_ok=True)

    # Full JSON output
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # Human-readable summary
    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("VERIDION COMPANY QUALIFICATION RESULTS\n")
        f.write("=" * 70 + "\n\n")

        for r in all_results:
            f.write(f"QUERY: {r['query']}\n")
            f.write(f"  Type: {r['query_analysis']['query_type']} | "
                    f"Role: {r['query_analysis']['implied_role']}\n")
            f.write(f"  Results: {r['summary']['qualified_count']} qualified, "
                    f"{r['summary']['borderline_count']} borderline\n")
            f.write(f"  Time: {r['timing']['total']}s\n")
            f.write("\n  TOP QUALIFIED:\n")
            for company in r["results"]:
                if company["qualification"]["label"] == "QUALIFIED":
                    f.write(f"    ✓ {company['name']} ({company['location']})\n")
                    if company["qualification"]["reason"]:
                        f.write(f"      {company['qualification']['reason']}\n")
            f.write("\n  BORDERLINE:\n")
            for company in r["results"]:
                if company["qualification"]["label"] == "BORDERLINE":
                    f.write(f"    ~ {company['name']} ({company['location']})\n")
                    if company["qualification"]["reason"]:
                        f.write(f"      {company['qualification']['reason']}\n")
            f.write("\n" + "─" * 70 + "\n\n")

    print(f"\n  Results saved to:")
    print(f"    {json_path}")
    print(f"    {summary_path}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Veridion Company Qualification System")
    parser.add_argument("--query",  type=str, default=None, help="Run a single custom query")
    parser.add_argument("--no-llm", action="store_true",    help="Skip Stage 3 LLM qualification")
    parser.add_argument("--top-n",  type=int, default=SEMANTIC_TOP_N, help="Stage 2 top-N cutoff")
    args = parser.parse_args()

    use_llm = not args.no_llm
    top_n   = args.top_n

    print("=" * 65)
    print("  VERIDION COMPANY QUALIFICATION SYSTEM")
    print("=" * 65)
    print(f"  LLM qualification: {'enabled' if use_llm else 'DISABLED (--no-llm)'}")
    print(f"  Stage 2 top-N    : {top_n}")

    # Load pre-computed data
    print(f"\n  Loading companies and embeddings...")
    companies  = load_companies(COMPANIES_FILE)
    embeddings = load_embeddings(EMBEDDINGS_FILE)
    print(f"  Loaded {len(companies)} companies, embeddings shape: {embeddings.shape}")

    # Determine queries to run
    queries = [args.query] if args.query else TEST_QUERIES

    # Run pipeline for each query
    all_results = []
    for i, query in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}]", end="")
        result = run_pipeline(
            query      = query,
            companies  = companies,
            embeddings = embeddings,
            use_llm    = use_llm,
            verbose    = True,
            top_n      = top_n,
        )
        all_results.append(result)

    # Save all results
    print(f"\n{'═'*65}")
    print(f"  ALL QUERIES COMPLETE")
    print(f"{'═'*65}")

    total_qualified  = sum(r["summary"]["qualified_count"]  for r in all_results)
    total_borderline = sum(r["summary"]["borderline_count"] for r in all_results)
    total_time       = sum(r["timing"]["total"]             for r in all_results)

    print(f"\n  Total qualified  : {total_qualified}")
    print(f"  Total borderline : {total_borderline}")
    print(f"  Total time       : {total_time:.1f}s")
    print(f"  Avg per query    : {total_time/len(queries):.1f}s")

    save_results(all_results)


if __name__ == "__main__":
    main()

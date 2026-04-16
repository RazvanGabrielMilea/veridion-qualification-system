"""
semantic_ranker.py  —  Stage 2: Embedding-Based Semantic Ranking
-----------------------------------------------------------------
Takes the candidates from Stage 1 and ranks them by semantic similarity
to the query's target profile.

How it works:
  1. Embed the target_profile (from Stage 0) using nomic-embed-text via Ollama
  2. Load the pre-computed company embeddings (from prepare_data.py)
  3. Compute cosine similarity between the query embedding and each candidate
  4. Return the top-N candidates ranked by similarity score

Why target_profile and not the raw query?
  The raw query "logistic companies in Romania" is short and ambiguous.
  The target_profile is a rich 2-4 sentence description of the ideal company —
  much better embedding target with more semantic signal.

Why cosine similarity?
  It measures the angle between vectors, not their magnitude — so a short
  description and a long one can still match well if they're about the same topic.

This stage is cheap (one embedding call) and fast (vectorised numpy math).
"""

import json
import numpy as np
import requests
import os

# ── Configuration ─────────────────────────────────────────────────────────────

OLLAMA_URL      = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDINGS_FILE = "data/embeddings.npy"
COMPANIES_FILE  = "data/companies_processed.json"

# Default number of candidates to pass to Stage 3
# Large enough to preserve recall, small enough to keep Stage 3 cheap
DEFAULT_TOP_N = 50

# Minimum similarity score — below this, companies are very unlikely to match
MIN_SIMILARITY_THRESHOLD = 0.30


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_text(text: str) -> np.ndarray | None:
    """
    Embed a text string using Ollama's nomic-embed-text model.
    Returns a normalised numpy array or None on failure.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
            timeout=30,
        )
        resp.raise_for_status()
        vec = resp.json().get("embedding")
        if vec:
            arr = np.array(vec, dtype=np.float32)
            # L2 normalise so cosine similarity = dot product
            norm = np.linalg.norm(arr)
            return arr / norm if norm > 0 else arr
        return None
    except Exception as e:
        print(f"  Warning: embedding failed — {e}")
        return None


# ── Cosine similarity ─────────────────────────────────────────────────────────

def cosine_similarity_batch(query_vec: np.ndarray,
                             company_vecs: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between a single query vector and a matrix
    of company vectors.

    Args:
        query_vec:    Shape (D,)    — already L2-normalised
        company_vecs: Shape (N, D)  — pre-computed, may not be normalised

    Returns:
        Shape (N,) — similarity scores in [-1, 1], higher = more similar
    """
    # Normalise company vectors (they were stored unnormalised from Ollama)
    norms = np.linalg.norm(company_vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
    normalised = company_vecs / norms

    # Dot product of query against all company vectors simultaneously
    return normalised @ query_vec


# ── Main ranking function ──────────────────────────────────────────────────────

def rank_candidates(
    candidates: list[dict],
    query_analysis: dict,
    all_companies: list[dict],
    all_embeddings: np.ndarray,
    top_n: int = DEFAULT_TOP_N,
) -> list[dict]:
    """
    Rank a list of candidate companies by semantic similarity to the query.

    Args:
        candidates:     Companies from Stage 1 (pass + uncertain)
        query_analysis: Full output from Stage 0 (query_analyzer)
        all_companies:  Full company list (used to map indices)
        all_embeddings: Pre-computed embeddings for all companies, shape (N, D)
        top_n:          Maximum number of results to return

    Returns:
        List of companies sorted by similarity score (descending),
        each enriched with '_similarity_score' and '_rank' fields.
    """

    # ── Build a map from company identifier to embedding index ──────────────
    # We use website as the unique key (99.6% coverage in our dataset)
    website_to_idx = {
        c.get("website", f"__idx_{i}__"): i
        for i, c in enumerate(all_companies)
    }

    # ── Determine what to embed ──────────────────────────────────────────────
    # Primary: use the rich target_profile from Stage 0
    # Fallback: combine query text with key_terms for a richer signal
    profile = query_analysis.get("target_profile", "").strip()
    if not profile:
        key_terms = " ".join(query_analysis.get("key_terms", []))
        profile = f"{query_analysis['query']} {key_terms}"

    print(f"  Embedding target profile ({len(profile)} chars)...")
    query_vec = embed_text(profile)

    if query_vec is None:
        print("  Warning: embedding failed — falling back to raw query text")
        query_vec = embed_text(query_analysis["query"])

    if query_vec is None:
        # Total embedding failure — return candidates in original order with score 0
        print("  Error: all embedding attempts failed. Returning unranked candidates.")
        for i, c in enumerate(candidates):
            c["_similarity_score"] = 0.0
            c["_rank"] = i + 1
        return candidates[:top_n]

    # ── Extract embeddings for candidates only ───────────────────────────────
    candidate_indices = []
    candidate_companies = []

    for company in candidates:
        key = company.get("website", "")
        idx = website_to_idx.get(key)
        if idx is not None:
            candidate_indices.append(idx)
            candidate_companies.append(company)
        else:
            # Company not found in embedding index — use a zero vector
            company["_similarity_score"] = 0.0
            company["_rank"] = 999

    if not candidate_indices:
        return candidates[:top_n]

    candidate_embeddings = all_embeddings[candidate_indices]  # shape (M, D)

    # ── Compute similarities ─────────────────────────────────────────────────
    similarities = cosine_similarity_batch(query_vec, candidate_embeddings)

    # ── Sort by similarity ───────────────────────────────────────────────────
    ranked_pairs = sorted(
        zip(similarities, candidate_companies),
        key=lambda x: x[0],
        reverse=True,
    )

    # ── Attach scores and filter below threshold ─────────────────────────────
    results = []
    for rank, (score, company) in enumerate(ranked_pairs, 1):
        company["_similarity_score"] = float(score)
        company["_rank"] = rank
        company["_below_threshold"] = bool(score < MIN_SIMILARITY_THRESHOLD)
        results.append(company)

    # ── Deduplicate by operational_name (keep highest-scoring entry) ────────
    # Some companies appear multiple times in the dataset (different websites).
    # After ranking, we keep only the best-scoring entry per company name.
    seen_names = {}
    deduplicated = []
    for company in results:
        name = (company.get("operational_name") or company.get("website") or "").strip().lower()
        if name not in seen_names:
            seen_names[name] = True
            deduplicated.append(company)

    results = deduplicated

    # Re-assign ranks after deduplication
    for i, c in enumerate(results, 1):
        c["_rank"] = i

    # Return top_n, but always include companies above threshold even if > top_n
    above_threshold = [c for c in results if not c["_below_threshold"]]
    below_threshold = [c for c in results if c["_below_threshold"]]

    if len(above_threshold) >= top_n:
        return above_threshold[:top_n]
    else:
        # Fill remaining slots with best below-threshold companies
        slots_remaining = top_n - len(above_threshold)
        return above_threshold + below_threshold[:slots_remaining]


# ── Loader helpers ─────────────────────────────────────────────────────────────

def load_embeddings(path: str = EMBEDDINGS_FILE) -> np.ndarray:
    return np.load(path)


def load_companies(path: str = COMPANIES_FILE) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  STAGE 2 — Semantic Ranker Test")
    print("=" * 60)

    companies  = load_companies()
    embeddings = load_embeddings()
    print(f"  Loaded {len(companies)} companies, embeddings shape: {embeddings.shape}")

    # Simulate the full pipeline for 3 representative queries
    test_cases = [
        {
            "query": "Logistic companies in Romania",
            "query_analysis": {
                "query": "Logistic companies in Romania",
                "target_profile": "A company that specializes in logistics services, serving clients across various industries by providing transportation and supply chain management solutions.",
                "key_terms": ["logistics", "freight", "transportation", "supply chain"],
                "hard_constraints": {"country_codes": ["ro"], "is_public": None,
                                     "revenue_min": None, "revenue_max": None,
                                     "employee_min": None, "employee_max": None,
                                     "year_founded_min": None, "year_founded_max": None}
            },
            # Simulate Stage 1: only Romanian companies pass
            "pre_filter": lambda c: c.get("_location", "").lower().endswith("romania"),
        },
        {
            "query": "Companies that supply packaging materials for cosmetics",
            "query_analysis": {
                "query": "Companies that could supply packaging materials for a direct-to-consumer cosmetics brand",
                "target_profile": "Companies that supply packaging materials to direct-to-consumer cosmetics brands. These companies likely provide materials such as bottles, tubes, or containers to cosmetics manufacturers or brands.",
                "key_terms": ["packaging", "materials", "cosmetics", "containers"],
                "hard_constraints": {"country_codes": [], "is_public": None,
                                     "revenue_min": None, "revenue_max": None,
                                     "employee_min": None, "employee_max": None,
                                     "year_founded_min": None, "year_founded_max": None}
            },
            # All companies pass (no geographic constraint)
            "pre_filter": lambda c: True,
        },
        {
            "query": "Renewable energy equipment manufacturers in Scandinavia",
            "query_analysis": {
                "query": "Renewable energy equipment manufacturers in Scandinavia",
                "target_profile": "Companies that specialize in manufacturing equipment for renewable energy sources, serving the Scandinavian market. They produce physical goods such as solar panels, wind turbines, or hydroelectric power systems.",
                "key_terms": ["renewable", "energy", "equipment", "manufacturers", "solar", "wind"],
                "hard_constraints": {"country_codes": ["dk", "no", "se"], "is_public": None,
                                     "revenue_min": None, "revenue_max": None,
                                     "employee_min": None, "employee_max": None,
                                     "year_founded_min": None, "year_founded_max": None}
            },
            # Only Scandinavian companies
            "pre_filter": lambda c: any(
                x in (c.get("_location") or "") for x in ["Sweden", "Norway", "Denmark"]
            ),
        },
    ]

    import ast as ast_mod
    from hard_filter import apply_hard_filters, get_candidates

    for tc in test_cases:
        print(f"\n{'─'*60}")
        print(f"Query: {tc['query']}")

        # Stage 1 simulation
        candidates = [c for c in companies if tc["pre_filter"](c)]
        print(f"  Stage 1 candidates: {len(candidates)}")

        # Stage 2 ranking
        ranked = rank_candidates(
            candidates=candidates,
            query_analysis=tc["query_analysis"],
            all_companies=companies,
            all_embeddings=embeddings,
            top_n=10,
        )

        print(f"  Stage 2 top {len(ranked)} results:")
        for c in ranked[:8]:
            score = c.get("_similarity_score", 0)
            loc   = c.get("_location", "?")
            name  = c.get("operational_name", "?")
            desc  = (c.get("description") or "")[:80]
            print(f"    [{score:.3f}] {name} ({loc})")
            print(f"           {desc}...")

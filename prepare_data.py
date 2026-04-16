"""
prepare_data.py
---------------
Step 2: Data preparation pipeline.

What this script does:
  1. Reads companies.jsonl
  2. Parses and cleans each company record
  3. Builds a unified text blob per company (used for embeddings + LLM input)
  4. Calls Ollama's nomic-embed-text to compute embeddings for all companies
  5. Saves:
       - data/companies_processed.json  -> cleaned company records + text blobs
       - data/embeddings.npy            -> numpy array of shape (N, embedding_dim)

Run once before anything else. Safe to re-run (overwrites cache).

Requirements:
  - Ollama running locally (ollama serve)
  - nomic-embed-text pulled (ollama pull nomic-embed-text)
  - pip install numpy requests tqdm
"""

import json
import ast
import os
import time
import numpy as np
import requests
from tqdm import tqdm

# ── Configuration ─────────────────────────────────────────────────────────────

INPUT_FILE   = "companies.jsonl"
OUTPUT_DIR   = "data"
PROCESSED_FILE = os.path.join(OUTPUT_DIR, "companies_processed.json")
EMBEDDINGS_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")

OLLAMA_URL        = "http://localhost:11434"
EMBEDDING_MODEL   = "nomic-embed-text"
EMBED_BATCH_DELAY = 0.05   # small pause between calls to avoid overwhelming Ollama

# ── Helpers ───────────────────────────────────────────────────────────────────

def safe_parse_dict(value):
    """
    Parse a field that is stored as a stringified Python dict.
    Returns a dict, or {} if parsing fails.
    """
    if not value:
        return {}
    if isinstance(value, dict):
        return value
    try:
        return ast.literal_eval(value)
    except Exception:
        return {}


def safe_join_list(value, separator=", "):
    """
    Join a list of strings into a single string.
    Handles None, empty lists, and already-string values.
    """
    if not value:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return separator.join(str(v) for v in value if v)
    return str(value)


def extract_location(address_raw):
    """
    Extract human-readable location from the address field.
    Returns a string like 'Bucharest, Romania' or '' if not available.
    """
    addr = safe_parse_dict(address_raw)
    parts = []

    town = addr.get("town") or addr.get("city") or addr.get("region_name")
    country_code = addr.get("country_code")

    # Map common country codes to readable names
    COUNTRY_NAMES = {
        "ro": "Romania", "fr": "France", "us": "United States",
        "de": "Germany", "gb": "United Kingdom", "it": "Italy",
        "es": "Spain",   "nl": "Netherlands",    "ch": "Switzerland",
        "se": "Sweden",  "no": "Norway",         "dk": "Denmark",
        "fi": "Finland", "pl": "Poland",          "pt": "Portugal",
        "be": "Belgium", "at": "Austria",         "in": "India",
        "ca": "Canada",  "au": "Australia",       "jp": "Japan",
        "lu": "Luxembourg",
    }

    if town:
        parts.append(town)
    if country_code:
        parts.append(COUNTRY_NAMES.get(country_code.lower(), country_code.upper()))

    return ", ".join(parts)


def format_revenue(revenue):
    """Format revenue as a human-readable string."""
    if not revenue:
        return ""
    if revenue >= 1_000_000_000:
        return f"${revenue/1_000_000_000:.1f}B"
    if revenue >= 1_000_000:
        return f"${revenue/1_000_000:.1f}M"
    return f"${revenue:,.0f}"


def build_text_blob(company):
    """
    Build a single unified text representation of a company.

    This is the most important function in the pipeline.
    The text blob is used for:
      - Embedding (semantic similarity)
      - LLM input (qualification stage)

    Design principles:
      - Prioritise description (richest signal, 100% coverage)
      - Include structured fields as natural language
      - Skip missing fields entirely (don't add noise)
      - Keep it dense but readable
    """
    parts = []

    # Company name
    name = company.get("operational_name") or company.get("website") or "Unknown Company"
    parts.append(f"Company: {name}")

    # Location (structured if available)
    location = company.get("_location", "")
    if location:
        parts.append(f"Location: {location}")

    # Industry from NAICS (only if label is not 'unknown')
    naics = safe_parse_dict(company.get("primary_naics"))
    naics_label = naics.get("label", "")
    if naics_label and naics_label.lower() != "unknown":
        parts.append(f"Industry classification: {naics_label}")

    # Core description — the richest field
    description = company.get("description", "").strip()
    if description:
        parts.append(f"Description: {description}")

    # What they sell / do
    core_offerings = safe_join_list(company.get("core_offerings"))
    if core_offerings:
        parts.append(f"Products and services: {core_offerings}")

    # Who they sell to
    target_markets = safe_join_list(company.get("target_markets"))
    if target_markets:
        parts.append(f"Target markets: {target_markets}")

    # How they operate
    business_model = safe_join_list(company.get("business_model"))
    if business_model:
        parts.append(f"Business model: {business_model}")

    # Structured metadata as natural language (only if present)
    meta = []
    if company.get("is_public"):
        meta.append("publicly traded")
    if company.get("employee_count"):
        meta.append(f"approximately {int(company['employee_count']):,} employees")
    if company.get("revenue"):
        meta.append(f"revenue {format_revenue(company['revenue'])}")
    if company.get("year_founded"):
        meta.append(f"founded {int(company['year_founded'])}")
    if meta:
        parts.append("Additional: " + ", ".join(meta))

    return "\n".join(parts)


# ── Ollama API ─────────────────────────────────────────────────────────────────

def check_ollama_running():
    """Verify Ollama is running and the embedding model is available."""
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        available = any(EMBEDDING_MODEL in m for m in models)
        if not available:
            print(f"  ✗ Model '{EMBEDDING_MODEL}' not found.")
            print(f"    Run: ollama pull {EMBEDDING_MODEL}")
            return False
        print(f"  ✓ Ollama is running")
        print(f"  ✓ Model '{EMBEDDING_MODEL}' is available")
        return True
    except requests.exceptions.ConnectionError:
        print("  ✗ Cannot connect to Ollama.")
        print("    Make sure Ollama is running: start the Ollama app or run 'ollama serve'")
        return False


def get_embedding(text):
    """
    Get embedding vector for a text string via Ollama API.
    Returns a numpy array or None on failure.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
            timeout=30
        )
        resp.raise_for_status()
        embedding = resp.json().get("embedding")
        if embedding:
            return np.array(embedding, dtype=np.float32)
        return None
    except Exception as e:
        print(f"\n  Warning: embedding failed — {e}")
        return None


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def parse_companies(input_file):
    """Load and do initial cleaning of all company records."""
    companies = []
    with open(input_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                company = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  Warning: skipping line {i+1} — JSON parse error: {e}")
                continue

            # Attach computed location string for easy access later
            company["_location"] = extract_location(company.get("address"))

            # Normalise employee_count and revenue to float or None
            for numeric_field in ["employee_count", "revenue", "year_founded"]:
                val = company.get(numeric_field)
                if val is not None:
                    try:
                        company[numeric_field] = float(val)
                    except (ValueError, TypeError):
                        company[numeric_field] = None

            companies.append(company)

    return companies


def compute_all_embeddings(companies):
    """
    Compute embeddings for all companies.
    Returns a numpy array of shape (N, embedding_dim).
    """
    embeddings = []
    failed_indices = []

    for i, company in enumerate(tqdm(companies, desc="  Embedding companies")):
        text_blob = company.get("_text_blob", "")
        embedding = get_embedding(text_blob)

        if embedding is not None:
            embeddings.append(embedding)
        else:
            # On failure, use a zero vector as placeholder and record it
            failed_indices.append(i)
            # We'll fill with zeros for now; we know the dim from previous embeddings
            embeddings.append(None)

        time.sleep(EMBED_BATCH_DELAY)

    # Determine embedding dimension from first successful result
    dim = next((e.shape[0] for e in embeddings if e is not None), 768)

    # Replace None (failed) embeddings with zero vectors
    for i in failed_indices:
        embeddings[i] = np.zeros(dim, dtype=np.float32)
        print(f"  Warning: used zero vector for company index {i} ({companies[i].get('operational_name', '?')})")

    return np.array(embeddings, dtype=np.float32)


def main():
    print("=" * 60)
    print("  STEP 2 — Data Preparation")
    print("=" * 60)

    # ── Preflight checks ──────────────────────────────────────────
    print("\n[1/5] Checking Ollama...")
    if not check_ollama_running():
        return

    # ── Load data ─────────────────────────────────────────────────
    print(f"\n[2/5] Loading companies from '{INPUT_FILE}'...")
    companies = parse_companies(INPUT_FILE)
    print(f"  ✓ Loaded {len(companies)} companies")

    # ── Build text blobs ──────────────────────────────────────────
    print("\n[3/5] Building unified text blobs...")
    for company in companies:
        company["_text_blob"] = build_text_blob(company)

    # Sanity check: show a sample
    sample = companies[0]
    print(f"\n  Sample text blob for: {sample.get('operational_name')}")
    print("  " + "-" * 50)
    for line in sample["_text_blob"].split("\n"):
        print(f"  {line}")
    print("  " + "-" * 50)

    # ── Output directory ──────────────────────────────────────────
    print(f"\n[4/5] Saving processed companies to '{PROCESSED_FILE}'...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(PROCESSED_FILE, "w", encoding="utf-8") as f:
        json.dump(companies, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Saved {len(companies)} records")

    # ── Compute embeddings ────────────────────────────────────────
    print(f"\n[5/5] Computing embeddings with '{EMBEDDING_MODEL}'...")
    print(f"  This will take ~{len(companies) * EMBED_BATCH_DELAY + len(companies) * 0.5:.0f}s — go grab a coffee ☕")
    embeddings = compute_all_embeddings(companies)

    np.save(EMBEDDINGS_FILE, embeddings)
    print(f"\n  ✓ Embeddings shape: {embeddings.shape}")
    print(f"  ✓ Saved to '{EMBEDDINGS_FILE}'")

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✓ Data preparation complete!")
    print(f"  Companies processed : {len(companies)}")
    print(f"  Embedding dimension : {embeddings.shape[1]}")
    print(f"  Output directory    : {OUTPUT_DIR}/")
    print("=" * 60)
    print("\nNext step: run query_analyzer.py (Stage 0)")


if __name__ == "__main__":
    main()

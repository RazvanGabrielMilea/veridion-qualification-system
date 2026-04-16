# Veridion Company Qualification System — Writeup

---

## 3.1 Approach

### System Architecture

The system is a four-stage cascade pipeline. The core design principle is *cost gating*: each stage is as cheap as possible while preserving recall, so that expensive operations only run on the smallest viable candidate set.

```
User Query
    │
    ▼
┌──────────────────────────────────────────────┐
│  Stage 0 — Query Analyzer                    │
│  1 LLM call per query                        │
│  Extracts: hard constraints, target profile, │
│  query type, implied role                    │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 1 — Hard Filter Engine                │
│  Zero AI cost — pure logic                   │
│  Filters on: country, is_public, revenue,    │
│  employee count, year founded                │
│  Returns: pass / uncertain / fail buckets    │
└──────────────────┬───────────────────────────┘
                   │ (pass + uncertain)
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 2 — Semantic Ranker                   │
│  1 embedding call per query                  │
│  Embeds target profile → cosine similarity   │
│  against pre-computed company embeddings     │
│  Returns: top-N candidates                   │
└──────────────────┬───────────────────────────┘
                   │ (top-N, default 50)
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 3 — LLM Qualifier                     │
│  N/8 LLM calls per query (batched)           │
│  Scores each company 1–10 with reasoning     │
│  Applies confidence thresholds               │
│  Returns: QUALIFIED / BORDERLINE / REJECTED  │
└──────────────────┘
```

### Component Breakdown

**Stage 0 — Query Understanding**

One LLM call per query. The output is a structured object containing:

- **Hard constraints**: numeric and boolean filters directly mappable to structured fields (country codes, revenue thresholds, employee count, founding year, public status).
- **Target profile**: a 2–4 sentence description of the ideal matching company. This is the most architecturally significant output. The difference between embedding "logistics companies in Romania" and embedding "a company specialising in logistics services, providing transportation, freight forwarding, warehousing, and supply chain management solutions, operating within Romania" is measurable in cosine similarity space. The richer description produces meaningfully better retrieval.
- **Implied role**: whether the target company *is* what the query describes (`direct`), *supplies* something to another industry (`supplier`), *manufactures* physical goods (`manufacturer`), *competes* with another type (`competitor`), or *provides* a service (`service_provider`). This governs the matching instruction given to the LLM in Stage 3 and is what correctly surfaces packaging companies for a cosmetics query, rather than cosmetics companies themselves.
- **Query type classification**: `structured` (mostly field filters), `semantic` (mostly reasoning), or `mixed`.

Running this once per query rather than per company is the key architectural decision — the LLM is expensive but runs exactly once here regardless of dataset size.

**Stage 1 — Hard Filter Engine**

Pure deterministic logic. No AI, zero variable cost per company. Constraints from Stage 0 are evaluated independently against structured fields:

- Country: matched against the address dict, with fallback to text search in the company description for companies whose address isn't structured.
- Revenue, employee count, year founded: direct numeric comparisons.
- is_public: exact boolean match.

Critically, the system uses **three buckets** rather than binary pass/fail: `pass`, `uncertain`, and `fail`. A company with a missing employee count cannot be confirmed *or* rejected on size — it is held as uncertain and passed forward. Only definite failures are dropped. This preserves recall at the cost of processing slightly more candidates in Stage 2, which is the correct tradeoff when the dataset has incomplete records.

**Stage 2 — Semantic Ranker**

All company embeddings are pre-computed once at setup (using `nomic-embed-text` via Ollama) and stored as a numpy array. At query time, the target profile (from Stage 0) is embedded in a single call, then cosine similarity is computed as a single vectorised matrix operation against all candidate embeddings simultaneously. This is effectively instantaneous at current scale.

Stage 2 applies a minimum similarity threshold (0.30) and deduplicates by company name to handle entries that appear multiple times with different websites.

**Stage 3 — LLM Qualifier**

The top-N candidates from Stage 2 are evaluated by an LLM. Companies are processed 8 at a time in a single prompt — approximately 8× cheaper than one company per call and more consistent because the LLM can make relative comparisons within the batch. Each company receives a score from 1–10. Scores ≥ 7 are `QUALIFIED`, ≤ 3 are `REJECTED`, and 4–6 are `BORDERLINE`. Borderline companies are included in results but clearly flagged.

### Why This Design

The cascade is the right architecture because the cost and accuracy of operations are inversely correlated: cheap operations (field filters, cosine similarity) are fast but imprecise; expensive operations (LLM reasoning) are slow but accurate. By putting cheap operations first and using them purely to *narrow* rather than *decide*, the expensive final step only runs on a small, high-quality candidate set. The number of Stage 3 calls is bounded by top-N (50) regardless of how large the dataset grows. This is the core scalability property of the design.

---

## 3.2 Tradeoffs

### What Was Optimised For

**Accuracy over speed.** Stage 3 LLM qualification takes most of the per-query time (2–4 minutes locally) but it is what catches false positives that embedding similarity cannot distinguish. The packaging cosmetics query is the clearest demonstration: without Stage 3, Decathlon and Unilever appear near the top on embedding similarity; Stage 3 correctly surfaces only packaging manufacturers.

**Recall over precision in early stages.** Stage 1 deliberately passes uncertain cases. Stage 2 passes a generous top-50. Both decisions mean Stage 3 sees more companies than strictly necessary, but genuine matches are not silently dropped by a cheap filter making the wrong call on incomplete data.

**Local inference over API cost.** The entire system runs on a local Ollama instance (llama3.1:8b + nomic-embed-text). This eliminates per-query API costs. The cost is speed and output quality: a frontier cloud API would run Stage 0 in ~1s and each Stage 3 batch in ~2s. Locally, Stage 0 takes ~5s and each batch ~20–30s.

**Modular design over monolithic simplicity.** Each stage is independently testable and replaceable. When Stage 3 had a JSON parsing failure, it was isolated and fixed without touching Stage 0 or Stage 2. The tradeoff is more boilerplate and inter-module contracts.

### Intentional Limitations

The system does not crawl websites or retrieve real-time data. All decisions are based on the structured company record. This limits signal depth but makes the system fast, reproducible, and privacy-compliant.

The system does not cache queries. Running the same query twice produces two separate LLM calls. A production deployment would cache Stage 0 and Stage 3 outputs keyed by query text.

### What Was Sacrificed

**LLM output consistency.** `llama3.1:8b` has significantly higher output variance than frontier models. The five-strategy JSON parser in Stage 3 exists entirely because the local model doesn't reliably follow format instructions. This is technical debt created by the choice to run locally. A cloud model (GPT-4o-mini, Claude Haiku) would reduce this to a single parsing strategy.

**Cross-batch calibration.** Scores aren't globally consistent — a company that would be BORDERLINE against the strongest candidates in Batch 1 might score QUALIFIED in Batch 3 where comparators are weaker. There is no normalisation step across batches, so the threshold of 7 for QUALIFIED carries different effective meaning depending on which companies happen to be in the same batch.

**Temporal reasoning.** The dataset is a static snapshot. "Fast-growing," "recently funded," "emerging" — none of these can be assessed. The system can only answer "is this company in the right industry," not "is it growing." This is a fundamental data limitation, not a system limitation, but it is a real ceiling on what the system can promise.

---

## 3.3 Error Analysis

### False Positives (Companies Incorrectly Qualified)

**Dior — "Food and beverage manufacturers in France"**

Dior is a luxury fashion and beauty company. The LLM reasoned that "luxury goods including fashion and beauty products is a type of food and beverage product." This is a hallucination where the model constructed a plausible-sounding connection rather than simply rejecting. The root cause is that `llama3.1:8b` occasionally prioritises finding *some* connection over correctly outputting "no match." Frontier models are significantly more reliable at hard rejection.

**Sola Markis & Persienn — "Renewable energy equipment manufacturers in Scandinavia"**

This company produces window blinds and awnings. The word "Sola" means "sun" in Swedish and Norwegian. This produced high cosine similarity with solar energy companies in Stage 2, and Stage 3 then hallucinated that the company manufactured solar panels. The company's description clearly states "blinds and awnings" but the name's proximity to "solar" in embedding space was sufficient to rank it highly. This is a two-stage failure: Stage 2 retrieved incorrectly, and Stage 3 fabricated a justification rather than recognising the mismatch. The signal the system relied on most — embedding of company name and description — failed because a non-industry word dominated the embedding.

**Walmart — "Companies that supply packaging materials for cosmetics"**

The LLM reasoned: "retail corporation with a broad range of products, including packaging materials." Technically accurate, completely wrong in intent. Walmart sells packaging materials the same way it sells every consumer product — it is not a packaging supplier. This is a category-level failure where the model is too literal about what a company *sells* rather than what it *is*. The `supplier` role instruction in the prompt reduced but did not eliminate this failure.

**Siemens Energy (Finland) and Enercon (Sweden) — "Clean energy startups founded after 2018"**

Both are large, established corporations — not startups. The records in the dataset represent regional offices or subsidiaries. The local entity passed Stage 1's employee count and year_founded filters (the subsidiary-level record had missing or small values), but Stage 3 evaluated the full company description, which correctly describes the global parent as a major energy corporation. Stage 1 filtered on local entity attributes while Stage 3 reasoned about the global parent. The system has no mechanism to detect this split.

**Money transfer bureaus — "Fast-growing fintech competing with traditional banks in Europe"**

Salauddin Global Trading, Mangal Money Transfer, FGC Money Transfer. These are technically in financial services and do compete with banks in the remittance space. The LLM correctly applied the `competitor` role but could not distinguish boutique currency exchange shops from VC-backed fintech companies. The word "fast-growing" cannot be operationalised from available fields — there is no revenue growth data, only a point-in-time snapshot. This query asks the system to do something structurally impossible with the available data.

### False Negatives (Companies Likely Missed)

The system's primary source of false negatives is Stage 2's top-N cutoff. For queries where Stage 1 passes many candidates (246 for the clean energy startups query), a genuine match ranked 51st by embedding similarity is silently dropped before Stage 3 can evaluate it. There is no feedback signal to know this happened. At 477 companies this is manageable; at larger scale it becomes significant.

### Root Cause Summary

| Failure Type | Example | Root Cause |
|---|---|---|
| Name-driven hallucination | Sola Markis as solar manufacturer | Company name dominates embedding; LLM fabricates justification |
| Category boundary confusion | Walmart as packaging supplier | "sells X" ≠ "is an X supplier"; LLM too literal |
| Subsidiary conflation | Siemens Energy passing startup filter | Stage 1 sees local entity; Stage 3 sees global description |
| Temporal claims on static data | Money transfer bureaus as "fast-growing" | Dataset has no growth trajectory data |
| LLM strained reasoning | SkyHarvest, Buzz HR in fintech | Model forces a connection rather than hard-rejecting |

---

## 3.4 Scaling

### At 100,000 Companies

**Stage 1** scales linearly and cheaply. Pure Python field comparisons on 100k records take under a second. With a database index on country, employee count, and revenue, this would be sub-millisecond.

**Stage 2** — the embedding matrix grows to 100,000 × 768 float32 ≈ 290MB. This fits comfortably in RAM on any modern machine. The cosine similarity computation remains a single matrix-vector multiply — with numpy this runs in under 100ms. No architectural change required.

**Stage 3** — no change at all. The top-N cutoff is the cost firewall. Stage 3 always evaluates 50 candidates regardless of dataset size. Cost and latency at 100k are identical to the 477-company case.

**Stage 0** — already O(1) with respect to company count.

**Pre-computation** — embedding 100k companies at ~2.4s/company with a CPU-based Ollama instance takes approximately 67 hours. This is the real bottleneck, and it's a one-time ingestion cost. Solutions: GPU-accelerated Ollama (~7 hours), cloud embedding API (~100 seconds for 100k at batch rates).

### At 500,000 Companies

**Stage 2 becomes the memory and compute concern.**

500k × 768 float32 ≈ 1.5GB. This still fits in RAM on a 32GB machine but becomes a concern at 10M+. The cosine similarity computation at query time takes approximately 300–500ms with numpy — fast enough for interactive use but measurable.

This is the inflection point for introducing FAISS:

```python
# Current: exact cosine similarity, numpy
similarities = company_embeddings @ query_vec  # ~400ms at 500k

# FAISS IndexFlatIP (exact, still accurate):
# ~10ms at 500k with GPU, ~50ms CPU

# FAISS IndexIVFFlat (approximate, ~95% recall):
# ~1ms at any scale, with a small accuracy tradeoff
```

**Stage 3 remains unchanged** — still 50 candidates, still ~6 batches of 8. This is the design's core strength: Stage 3 cost is fully decoupled from dataset size.

**Pre-computation at 500k** — approximately 333 hours with a local CPU model. Not viable for on-demand ingestion. At this scale, embeddings must be computed as a streaming batch job during company ingestion. Adding a new company = compute 1 embedding + insert into FAISS index (sub-second). The FAISS index persists to disk and loads once at startup.

**Infrastructure changes needed at 500k:**
- Replace numpy array with FAISS `IndexFlatIP` or `IndexIVFFlat`
- Add Redis cache for Stage 0 outputs, keyed by query hash (most users repeat common queries)
- Parallelise Stage 3 batches with async I/O — 6 batches of 8 can run concurrently, reducing Stage 3 wall time by ~6×
- Use a faster embedding model for pre-computation: `bge-small-en-v1.5` is 2× faster than `nomic-embed-text` with minor quality tradeoff
- At 10M+ companies: `IndexIVFFlat` approximate search becomes necessary; exact search is no longer tractable

**The honest answer about 500k:** The query-time pipeline handles 500k with only a FAISS swap in Stage 2. The real problem is ingestion-time: pre-computing embeddings for half a million companies requires either a GPU or a cloud embedding API. The design is correct at 500k; the infrastructure needs upgrading.

---

## 3.5 Failure Modes

### When the System Produces Confident but Incorrect Results

**Hallucinated product matching from company names.** When a company's name contains a word that belongs to a target industry (e.g., "Sola" → solar energy), the name dominates the embedding score even when the description contradicts it. Stage 3 then faces a high-ranking candidate and occasionally fabricates a justification rather than rejecting. Confidence score is high; reasoning sounds plausible. This is difficult to detect automatically.

**Subsidiary and regional office conflation.** A large multinational appears in the dataset as a regional office: the address and employee count belong to the local entity, but the description belongs to the global parent. Stage 1 filters on local attributes (small, recently founded); Stage 3 evaluates the global description (established corporation). Detection requires cross-referencing against a corporate structure database — unavailable in the current setup.

**Temporal claims on static data.** Queries using dynamic attributes ("fast-growing," "recently pivoted," "emerging") ask the system to assess something a point-in-time snapshot cannot answer. The system produces results plausibly in the right industry space, but confidence scores are high because the industry match is real even though the temporal component is entirely unverified.

**Role confusion at category boundaries.** A company that *sells* X is not the same as a company that *is* an X supplier. Large, diversified companies (Walmart, Amazon, Decathlon) are the most likely source of this failure — they touch enough industries that a role-unaware system will surface them for almost any supplier query.

**Batch boundary inconsistency.** Stage 3 scores are relative within each batch of 8. A company in Batch 3 faces weaker comparators than one in Batch 1, and may receive a higher score than it would against the full candidate set. The QUALIFIED threshold of 7 has different effective meaning across batches.

### What to Monitor in Production

**Score distribution per query type.** Structured queries should produce few BORDERLINE results. If a structured query (e.g., "public companies >1000 employees") returns more than 10% BORDERLINE, Stage 1 is likely failing silently on a filter.

**Stage 2 similarity score distribution.** If top-ranked candidates have similarity scores below 0.65, the target profile was embedded poorly or the query is genuinely outside the dataset's domain. Alert and flag results as low-confidence.

**Stage 3 JSON parse failure rate.** Track how often the LLM response requires fallback parsing strategies beyond Strategy 1 (direct parse). If Strategy 1 drops below 80% success, the model may have drifted or the prompt needs updating.

**False positive rate on known test cases.** Maintain a small set of labelled ground-truth queries (e.g., "Dior must not appear in food and beverage results," "petroleum companies must not appear in logistics results") and run them on a schedule. Alert on regressions.

**Query latency per stage separately.** Stage 0 latency rising → LLM struggling with query complexity. Stage 2 latency rising → embedding infrastructure problem. Stage 3 latency rising → batch size needs adjustment or LLM is generating longer outputs.

---

## Critical Reflection

### Where the System Works Well

The pipeline performs best on **industry + geography queries** with **clear role semantics**. "Pharmaceutical companies in Switzerland" (29 qualified, 1 borderline), "EV battery component manufacturers" (43 qualified, 3 borderline), and "B2B SaaS HR solutions in Europe" (33 qualified, 4 borderline) all demonstrate the system correctly separating highly relevant companies from superficially similar ones across a diverse company set.

The packaging cosmetics query is the strongest result. The obvious failure mode for any naive approach is retrieving cosmetics companies (high embedding similarity to "cosmetics") instead of packaging suppliers. The system correctly surfaces Minh Trang Packaging, Shanghai Bochen, Silver Spur — none of which have "cosmetics" in their name — while correctly rejecting L'Oréal and similar brands. This is a direct consequence of the role-aware prompting and target profile approach.

### Where It Fails

The system fails reliably on three classes of query:

1. **Queries with temporal or growth-based criteria** — "fast-growing," "recently founded," "emerging." The dataset is a static snapshot; these properties cannot be assessed.
2. **Queries about company character rather than industry** — startup vs. established, boutique vs. scaled, niche vs. diversified. The system can identify industry membership but not position within the industry.
3. **Companies that appear as subsidiaries of larger entities** — the record's structured fields describe the local office; the description describes the global parent. These records are internally inconsistent.

All three failures share the same root: the system can reason about what a company *does* with reasonable accuracy; it cannot reason about what a company *is becoming* or how it compares to others in its cohort by trajectory, scale of ambition, or corporate structure.

### Assumptions Made

- Company descriptions are honest and representative. A company with a misleading description will be systematically misclassified, and the system has no way to detect this.
- Embedding similarity in the profile space correlates with business relevance. This holds for most industry-level queries but breaks at category boundaries and on ambiguous company names.
- The top-50 by embedding similarity contains all genuine matches. This is almost certainly false for large datasets with narrow queries.
- `llama3.1:8b` produces calibrated confidence scores. It does not — scores are relative within a batch and inconsistent across batches.

### How Robust Is the System to Missing Data?

Stage 1's three-bucket design handles missing structured fields gracefully. Companies with missing employee count, revenue, or founding year are never dropped — they are held as uncertain and passed forward. This is the primary robustness mechanism and it works well: the system degrades gracefully rather than catastrophically on incomplete records.

Stage 2 is indifferent to missing structured fields — it operates only on the pre-computed text embedding of the description blob.

Stage 3 sees the structured record plus description. Missing structured fields reduce the LLM's ability to verify constraints but do not prevent industry-level reasoning.

The system handles missing data at roughly production-grade quality for a dataset where real-world completeness is typically 60–80%.

### What Signals Does the System Rely on Most Heavily?

The **company description** is the dominant signal. It drives Stage 2's embedding similarity and provides most of the context for Stage 3's reasoning. If the description is absent, low quality, or deceptive, both stages degrade significantly.

The **target profile** generated by Stage 0 is the single most impactful signal across the entire pipeline. A poorly constructed profile cascades through all downstream stages. Every Stage 2 retrieval result and every Stage 3 qualification score depends on Stage 0 working correctly. This is the system's highest-leverage point — and its highest-risk one.

### When Are Those Signals Misleading?

Description signals are misleading when: (1) the company name contains industry keywords that don't match the business (Sola Markis), (2) the description was written for marketing rather than categorisation, or (3) the company has recently pivoted and the description reflects the old business.

Target profile signals are misleading when Stage 0 hallucinates geographic constraints (the packaging query initially received `country=['ro']` before prompt engineering fixed it) or generates a profile too broad or too narrow. Given that all downstream quality depends on Stage 0, prompt quality and LLM reliability there are the system's biggest production risk.

### What Would Be Prioritised Next?

**First:** Replace `llama3.1:8b` with a frontier model API for Stage 3. This single change eliminates the five-strategy JSON parser, improves score calibration, reduces hallucination on hard cases (Sola Markis, Walmart), and cuts Stage 3 latency by ~10×. The cost per query is small relative to the accuracy gain.

**Second:** Add BM25 keyword scoring alongside cosine similarity in Stage 2 (hybrid retrieval). This would catch queries where a specific named entity must appear — "Shopify" in e-commerce queries — without relying on that term being prominent in the embedding.

**Third:** Add a global normalisation pass in Stage 3. Score all top-N companies against a fixed reference set of anchor examples per query type, rather than in isolated batches. This eliminates the batch boundary calibration inconsistency.

**Fourth:** Address subsidiary detection. Cross-referencing company names against a parent company registry, or simply flagging when a description's implied scale substantially exceeds the record's structured fields, would catch the Siemens Energy class of errors.

---

## Summary of Results

| Query | Qualified | Borderline | Notable |
|---|---|---|---|
| Logistic companies in Romania | 5 | 1 | Small dataset limits recall |
| Public software companies >1,000 employees | 14 | 2 | High precision on structured query |
| Food and beverage manufacturers in France | 21 | 0 | Dior false positive |
| Packaging suppliers for cosmetics | 21 | 4 | Key success: suppliers not brands |
| US construction >$50M revenue | 15 | 1 | Strong structured+semantic combination |
| Pharmaceutical companies in Switzerland | 29 | 1 | 29 high-quality pharma matches |
| B2B SaaS HR solutions in Europe | 33 | 4 | Coverage across 10+ countries |
| Clean energy startups after 2018 <200 employees | 36 | 2 | Siemens Energy false positive |
| Fintech competing with banks in Europe | 15 | 6 | Hardest query; temporal data absent |
| E-commerce on Shopify or similar | 18 | 2 | Good semantic coverage |
| Renewable energy manufacturers in Scandinavia | 41 | 6 | Sola Markis false positive via name |
| EV battery component manufacturers/suppliers | 43 | 3 | Strong supply chain role inference |

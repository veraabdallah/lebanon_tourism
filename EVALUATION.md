# EVALUATION.md
# Lebanon Tourism Planner: Evaluation Report

## Overview

This document presents the full evaluation of the Lebanon Tourism Planner multi-agent RAG system. The evaluation covers retrieval quality, generation quality, configuration comparisons, and documented failure cases.



## 1. Test Set

A test set of 20 questions was constructed to cover all four agent routes and all four Qdrant collections. Each question includes a ground truth answer and a source reference.

| ID  | Question | Collection | Agent Route |
|-----|----------|-----------|-------------|
| Q01 | What is Jeita Grotto and how much does it cost? | attractions | attraction_agent |
| Q02 | What are the Roman temples at Baalbek? | attractions | attraction_agent |
| Q03 | What ski resorts are available in Lebanon? | attractions | attraction_agent |
| Q04 | Where is Byblos Castle and what is the entry price? | attractions | attraction_agent |
| Q05 | What can I visit in the Qadisha Valley? | attractions | attraction_agent |
| Q06 | Tell me about the Bcharre Cedar Forest | attractions | attraction_agent |
| Q07 | What is the Khalil Gibran Museum? | attractions | attraction_agent |
| Q08 | What currency should I use in Lebanon? | guides | logistics_agent |
| Q09 | Which mobile carriers offer SIM cards in Lebanon? | guides | logistics_agent |
| Q10 | How do I get around Lebanon as a tourist? | guides | logistics_agent |
| Q11 | Is Lebanon safe for tourists? | guides | logistics_agent |
| Q12 | What is the best time of year to visit Lebanon? | guides | logistics_agent |
| Q13 | What hiking trails are available in Lebanon? | guides | logistics_agent |
| Q14 | What cultural customs should I respect in Lebanon? | guides | logistics_agent |
| Q15 | What vegetarian restaurants are available in Beirut? | restaurants | restaurant_agent |
| Q16 | Where can I eat traditional Lebanese mezze in Gemmayzeh? | restaurants | restaurant_agent |
| Q17 | What seafood restaurants are in Beirut? | restaurants | restaurant_agent |
| Q18 | Plan a 3 day trip in Beirut | templates | itinerary_agent |
| Q19 | Plan a wine tasting weekend in the Bekaa Valley | templates | itinerary_agent |
| Q20 | Plan an adventure hiking trip for 5 days | templates | itinerary_agent |

**Note:** Restaurant questions (Q15-Q17) are handled by Agent B (Google ADK + Gemini) over HTTP.



## 2. Retrieval Metrics

Retrieval metrics measure how well the system finds the right documents for each question. Computed over 17 questions (Q01-Q14, Q18-Q20) across the attractions, guides, and templates collections.

### Metric Definitions

**Precision@K** — Of the K documents retrieved, what fraction are relevant?
Formula: `|relevant ∩ retrieved@K| / K`

**Recall@K** — Of all relevant documents, what fraction appear in the top K?
Formula: `|relevant ∩ retrieved@K| / |relevant|`
For our single-document ground truth, this is 1.0 if the source appears in top-K, 0.0 otherwise.

**MRR (Mean Reciprocal Rank)**: Average of 1/rank of the first relevant document.
Formula: `(1/N) x Σ (1/rank_i)`
A score of 1.0 means the correct document was always retrieved first.

### Results at top_k=5 (Default Configuration)

| Metric | Score |
|--------|-------|
| Average Precision@5 | 0.20 |
| Average Recall@5 | **1.00** |
| Mean Reciprocal Rank (MRR) | **1.00** |

### Interpretation

The results reveal an important pattern that requires careful analysis.

**Recall@5 = 1.00 and MRR = 1.00 are excellent scores.** The correct source document was retrieved in the top 5 results for every single question, and it was always ranked first. The semantic search using `text-embedding-3-small` is highly effective, for every question about Jeita Grotto, Byblos Castle, currency, or hiking trails, the exact correct document came up as the number one result.

**Precision@5 = 0.20 requires explanation.** With top_k=5, the system retrieves 5 documents. My evaluation uses single-document ground truth, only one document per question is marked as relevant. With 5 results returned and only 1 being the target, the formula yields a maximum possible precision of 0.20 (1 divided by 5). This is a limitation of the evaluation methodology, not a system failure. In a real production evaluation, multiple documents would be marked relevant, yielding higher precision scores.

**The key takeaway:** The correct document is always retrieved and always ranked first. The system's semantic search is working perfectly.



## 3. Generation Metrics (LLM-as-Judge)

Generation metrics evaluate the quality of final answers produced by the system using GPT-4o-mini as an automated judge. Each dimension is scored from 0.0 to 1.0 across all 20 questions.

### Metric Definitions

**Faithfulness**: Is the answer grounded in the retrieved context? Does it avoid hallucination?

**Correctness**: How accurate is the answer compared to the ground truth?

**Relevance**: Does the answer address the specific question asked?

### Overall Results (20 Questions)

| Metric | Score |
|--------|-------|
| Average Faithfulness | **0.84** |
| Average Correctness | 0.83 |
| Average Relevance | **0.895** |

### Per-Agent Breakdown

| Agent | Questions | Faithfulness | Correctness | Relevance |
|-------|-----------|-------------|-------------|-----------|
| attraction_agent | Q01-Q07 | **1.00** | **1.00** | **1.00** |
| logistics_agent | Q08-Q14 | **1.00** | **1.00** | **1.00** |
| restaurant_agent | Q15-Q17 | 0.43 | 0.30 | 0.60 |
| itinerary_agent | Q18-Q20 | 0.50 | 0.57 | 0.70 |

### Interpretation

The attraction and logistics agents achieve perfect scores across all three dimensions for all 14 questions. This confirms the RAG pipeline works correctly, the retrieved data is accurate, the system prompt grounding is effective, and GPT synthesizes responses faithfully from the retrieved context without hallucinating.

The restaurant and itinerary agents show lower scores. These are explained in detail in the failure cases section. The lower scores in these two agents pull down the overall averages, but the core RAG pipeline for structured factual queries is performing at near-perfect levels.



## 4. Configuration Comparisons

Two configurations were compared to evaluate the impact of the top_k retrieval parameter.

### Configuration A (top_k=3) vs Configuration B (top_k=5)

| Configuration | top_k | Precision@K | Recall@K | MRR |
|--------------|-------|-------------|----------|-----|
| Config A | 3 | 0.333 | **1.00** | **1.00** |
| Config B | 5 | 0.200 | **1.00** | **1.00** |

### Analysis

Both configurations achieve perfect Recall@K (1.00) and perfect MRR (1.00). The correct document is always found and always ranked first regardless of how many results are returned. This demonstrates the embedding model quality is excellent.

Precision is mathematically higher at top_k=3 (0.333) than at top_k=5 (0.200). This is expected because with fewer results returned, the ratio of relevant to total results is higher when the relevant document is always in position 1. However this does not mean top_k=3 produces better answers.

**Why top_k=5 is used for the attraction agent:**

A user asking "what are things to do in Lebanon" benefits from 5 results rather than 3, giving more variety, richer context for GPT to synthesize. The precision difference is a mathematical artifact of the evaluation methodology, not a true quality difference. Both configurations retrieve the correct document every time.

**Why top_k=3 is used for the logistics agent:**

Guide sections are longer than attraction entries. Retrieving 3 guide sections provides sufficient context without overwhelming GPT. With only 8 guide sections total, retrieving 5 would include sections unrelated to the query and add noise to the context.

**Conclusion:** Both configurations are functionally equivalent in retrieval quality (identical Recall and MRR). The system uses top_k=5 for attractions and templates, top_k=3 for guides.



## 5. Documented Failure Cases

Three documented failure cases with root cause analysis, identified directly from the evaluation results.



### Failure Case 1: Seafood Restaurant Not Found (Q17)

**Category:** Agent B Retrieval: Search Query Missing Cuisine Type
**Severity:** System returned an honest answer but did not provide the needed answer (Faithfulness=0.0, Correctness=0.0, Relevance=0.0)

**Query:** "What seafood restaurants are in Beirut?"

**System Answer:**
> "I couldn't find any restaurants specifically categorized as seafood in Beirut."

**Correct Answer:**
Seafood Market in Mar Mikhael and Port of Call in Gemmayzeh both exist in the restaurants database with cuisine tagged as "seafood."

**Root Cause:**

The `search_restaurants` tool in Agent B constructs its search query as:
```python
query = f"restaurant in {location} {budget} budget"
```

The tool extracts location and budget from the user message but does not extract cuisine type. When Gemini calls `search_restaurants(location="Beirut", budget="mid-range")`, the word "seafood" is not present in the query vector. The semantic search returns restaurants based on location and general relevance, not cuisine type.

The `filter_by_cuisine` tool exists to narrow results but Gemini did not call it in this case, likely because the initial search results did not surface obvious seafood options, leading the model to conclude none existed rather than retrying with a different strategy.

**Impact:**
Users asking for specific cuisine types through Agent B may receive "not found" responses even when relevant restaurants exist in the database.

**What would fix it:**
Update the search query construction to include cuisine type when present in the user message:
```python
query = f"{cuisine} restaurant in {location} {budget} budget"
```
And update the Agent B system prompt to explicitly instruct Gemini to extract cuisine type and pass it to the search function.



### Failure Case 2: Itinerary Ignores Requested Trip Duration (Q20)

**Category:** LLM Instruction Following: Day Count Constraint Override
**Severity:** Medium: System generated a 3-day plan for a 5-day request (Correctness=0.30, Relevance=0.40)

**Query:** "Plan an adventure hiking trip in Lebanon for 5 days"

**System Answer:** A 3-day itinerary covering Chouf Mountains, Cedars of God, and Jeita Grotto.

**Correct Answer:** A 5-day itinerary covering Cedars of God, Qadisha Valley, skiing at Mzaar Kfardebian, Jeita Grotto, and coastal activities.

**Root Cause:**

The system prompt explicitly states "You MUST build exactly the number of days specified" and the user message contains the day count twice. Despite this, GPT-4o-mini generated a 3-day itinerary.

The context passed to GPT contains hotel booking information defaulting to a 3-night structure, and budget calculations formatted for 3 days. These structural patterns in the context dominated the model's output format. The LLM followed the implied structure of the context data over the explicit instruction in the system prompt, a known limitation where LLMs follow patterns in context rather than abstract instructions.

Additionally, the retrieved template most similar to "adventure hiking" is the 5-day Adventure Trip template, but GPT condensed it into 3 days when generating.

**Impact:**
Users requesting specific trip durations may receive incorrectly sized itineraries, particularly when the context data implies a different duration.

**What would fix it:**
Two changes: (1) pass the actual num_days to the hotel and budget functions so the context data matches the requested duration, and (2) add a post-generation validation step that counts the days in the output and retries if the count doesn't match num_days.



### Failure Case 3: Non-Vegetarian Recommendations for Vegetarian Query (Q15)

**Category:** Data Quality + Agent B Filtering Mismatch
**Severity:** Medium: Partially wrong answer with a non-vegetarian restaurant recommended (Faithfulness=0.5, Correctness=0.3)

**Query:** "What vegetarian restaurants are available in Beirut?"

**System Answer:** Included Beirut Terrace with "Grilled Salmon" as the must-try dish, not vegetarian.

**Correct Answer:** Genuinely vegetarian-friendly restaurants like Al Falamanki, Tawlet, and Laziz.

**Root Cause:**

Two issues combined to produce this failure.

First, the synthetic restaurant data has an inconsistency, Beirut Terrace is tagged with `dietary_options: ["vegetarian", "halal"]` because it offers some vegetarian options, but its `must_try` dish is Grilled Salmon, a non-vegetarian dish. This data inconsistency was introduced during AI-generated data creation.

Second, the `filter_by_cuisine` function filters restaurants that have "vegetarian" anywhere in their `dietary_options` array. Beirut Terrace passes this filter because the tag exists, even though the restaurant is not primarily vegetarian. The filter checks presence of the tag but does not verify consistency with the recommended dish.

**Impact:**
Users with vegetarian dietary restrictions receive recommendations that violate those restrictions, which in a real deployment could cause significant user dissatisfaction.

**What would fix it:**
Two changes needed: (1) review and correct synthetic restaurant data to ensure `must_try` dishes are consistent with `dietary_options` tags, and (2) add a secondary filter that excludes restaurants whose `must_try` dish contains non-vegetarian ingredients (meat, fish, chicken, seafood) when a vegetarian filter is applied.





## 7. Summary

### Overall Metrics

| Category | Metric | Score |
|----------|--------|-------|
| Retrieval | Precision@5 | 0.20 |
| Retrieval | Recall@5 | 1.00 |
| Retrieval | MRR | 1.00 |
| Generation | Faithfulness | 0.84 |
| Generation | Correctness | 0.83 |
| Generation | Relevance | 0.895 |

### Agent Performance

| Agent | Faithfulness | Correctness | Relevance | Assessment |
|-------|-------------|-------------|-----------|------------|
| attraction_agent | **1.00** | **1.00** | **1.00** | Excellent |
| logistics_agent | **1.00** | **1.00** | **1.00** | Excellent |
| restaurant_agent | 0.43 | 0.30 | 0.60 | Needs improvement |
| itinerary_agent | 0.50 | 0.57 | 0.70 | Acceptable |

### Configuration Comparison

| Configuration | top_k | Recall | MRR |
|--------------|-------|--------|-----|
| Config A | 3 | 1.00 | 1.00 |
| Config B | 5 | 1.00 | 1.00 |
| **System default** | **5 attractions / 3 guides** | **1.00** | **1.00** |

### Key Findings

The attraction and logistics agents, which form the core RAG pipeline for factual travel queries, perform at perfect levels across all metrics. The retrieval system consistently finds and ranks the correct document first for every question tested (MRR=1.00, Recall=1.00).

Performance drops in the restaurant and itinerary agents are attributable to specific, identifiable root causes: synthetic data inconsistencies, incomplete search query construction in Agent B, and LLM instruction-following limitations for numerical constraints. All three failure cases have clear documented fixes.

The system is highly effective for its primary use case of attraction discovery and travel logistics guidance. Restaurant recommendation and itinerary generation quality would benefit from the targeted improvements described in the failure case analyses.

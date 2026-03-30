# Lebanon Tourism Planner: Full RAG Evaluation Script
# Computes retrieval metrics (P@K, R@K, MRR) and generation metrics (RAGAS)
# Run after docker-compose up and embed_data.py

import os
import json
import time
import requests #try httpx
from openai import OpenAI
from qdrant_client import QdrantClient

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
qdrant_client = QdrantClient(
    host=os.environ.get("QDRANT_HOST", "localhost"),
    port=int(os.environ.get("QDRANT_PORT", 6333))
)

EMBEDDING_MODEL = "text-embedding-3-small"
AGENT_A_URL = "http://localhost:8000"

# TEST SET
# 20 questions with ground truth answers and source references
TEST_SET = [
    # ATTRACTION QUESTIONS (Q1-Q7)
    {
        "id": "Q01",
        "question": "What is Jeita Grotto and how much does it cost to visit?",
        "ground_truth": "Jeita Grotto is a network of limestone caves in Keserwan, Mount Lebanon. It costs $18 to visit.",
        "source_collection": "attractions",
        "source_id": "jeita-grotto",
        "agent_route": "attraction_agent",
        "keywords": ["jeita", "grotto", "cave", "18", "limestone"]
    },
    {
        "id": "Q02",
        "question": "What are the Roman temples at Baalbek and are they a UNESCO site?",
        "ground_truth": "The Baalbek Roman Temples are among the most important Roman ruins in the world and are a UNESCO World Heritage Site. Entry costs $12.",
        "source_collection": "attractions",
        "source_id": "baalbek-roman-temples",
        "agent_route": "attraction_agent",
        "keywords": ["baalbek", "roman", "temple", "unesco", "12"]
    },
    {
        "id": "Q03",
        "question": "What ski resorts are available in Lebanon?",
        "ground_truth": "Faraya Mzaar is the largest ski resort in Lebanon, located in Faraya, Mount Lebanon. A ski pass costs $50.",
        "source_collection": "attractions",
        "source_id": "faraya-ski-resort",
        "agent_route": "attraction_agent",
        "keywords": ["faraya", "mzaar", "ski", "resort", "50"]
    },
    {
        "id": "Q04",
        "question": "Where is Byblos Castle and what is the entry price?",
        "ground_truth": "Byblos Castle is a medieval Crusader fortress in Byblos, Mount Lebanon. It costs $5 to enter and provides views of the Mediterranean Sea.",
        "source_collection": "attractions",
        "source_id": "byblos-castle",
        "agent_route": "attraction_agent",
        "keywords": ["byblos", "castle", "crusader", "5", "mediterranean"]
    },
    {
        "id": "Q05",
        "question": "What can I visit in the Qadisha Valley?",
        "ground_truth": "Qadisha Valley is a UNESCO World Heritage Site in Bcharre, North Lebanon, known for stunning landscapes and historical monasteries. Entry is free.",
        "source_collection": "attractions",
        "source_id": "ehden-hiking",
        "agent_route": "attraction_agent",
        "keywords": ["qadisha", "valley", "unesco", "monastery", "free"]
    },
    {
        "id": "Q06",
        "question": "Tell me about the Bcharre Cedar Forest",
        "ground_truth": "The Bcharre Cedar Forest is a UNESCO World Heritage Site in Bcharre, North Lebanon, home to some of the oldest cedar trees in the world. Entry is free.",
        "source_collection": "attractions",
        "source_id": "bcharre-cedar-forest",
        "agent_route": "attraction_agent",
        "keywords": ["cedar", "bcharre", "unesco", "tree", "free"]
    },
    {
        "id": "Q07",
        "question": "What is the Khalil Gibran Museum?",
        "ground_truth": "The Khalil Gibran Museum in Bsharri, North Lebanon, is dedicated to the famous Lebanese-American poet and writer, showcasing his artworks and personal artifacts. Entry costs $5.",
        "source_collection": "attractions",
        "source_id": "khalil-gibran-museum",
        "agent_route": "attraction_agent",
        "keywords": ["gibran", "museum", "bsharri", "poet", "5"]
    },
    # LOGISTICS QUESTIONS (Q8-Q14)
    {
        "id": "Q08",
        "question": "What currency should I use in Lebanon?",
        "ground_truth": "The Lebanese pound (LBP) is the official currency, but the US dollar (USD) is widely accepted. Tipping is 10-15% in restaurants.",
        "source_collection": "guides",
        "source_id": "currency",
        "agent_route": "logistics_agent",
        "keywords": ["lebanese pound", "dollar", "usd", "currency", "tip"]
    },
    {
        "id": "Q09",
        "question": "Which mobile carriers offer SIM cards in Lebanon?",
        "ground_truth": "Lebanon has two mobile carriers: Touch and Alfa. SIM cards can be purchased at their stores with a passport. Data plans are affordable with good urban coverage.",
        "source_collection": "guides",
        "source_id": "sim_cards",
        "agent_route": "logistics_agent",
        "keywords": ["touch", "alfa", "sim", "carrier", "passport"]
    },
    {
        "id": "Q10",
        "question": "How do I get around Lebanon as a tourist?",
        "ground_truth": "You can get around via taxis, buses, rental cars, and ride apps like Bolt. Taxis require fare negotiation beforehand. Buses are economical but have irregular schedules.",
        "source_collection": "guides",
        "source_id": "transportation",
        "agent_route": "logistics_agent",
        "keywords": ["taxi", "bus", "bolt", "transport", "negotiate"]
    },
    {
        "id": "Q11",
        "question": "Is Lebanon safe for tourists?",
        "ground_truth": "Lebanon has generally safe areas for tourists but caution is advised near borders and during demonstrations. Keep belongings secure and follow travel advisories.",
        "source_collection": "guides",
        "source_id": "safety",
        "agent_route": "logistics_agent",
        "keywords": ["safe", "border", "demonstration", "caution", "advisory"]
    },
    {
        "id": "Q12",
        "question": "What is the best time of year to visit Lebanon?",
        "ground_truth": "Summer (June-August) is best for beaches. Spring (March-May) and autumn (September-November) are ideal for culture and festivals. Winter (December-March) is for skiing.",
        "source_collection": "guides",
        "source_id": "best_time_to_visit",
        "agent_route": "logistics_agent",
        "keywords": ["summer", "spring", "autumn", "winter", "skiing", "beach"]
    },
    {
        "id": "Q13",
        "question": "What hiking trails are available in Lebanon?",
        "ground_truth": "Lebanon has several hiking trails including Qadisha Valley (Moderate), Cedars of God (Easy), Mount Lebanon Trail (Difficult), Tannourine Cedar Forest (Moderate), and Ramlieh Trail (Easy).",
        "source_collection": "guides",
        "source_id": "hiking_trails",
        "agent_route": "logistics_agent",
        "keywords": ["hiking", "trail", "qadisha", "cedar", "mountain"]
    },
    {
        "id": "Q14",
        "question": "What cultural customs should I respect in Lebanon?",
        "ground_truth": "Dress modestly when visiting religious sites. Greet with a handshake. Arabic phrases are appreciated. Ask permission before photographing people, especially in rural areas.",
        "source_collection": "guides",
        "source_id": "cultural_etiquette",
        "agent_route": "logistics_agent",
        "keywords": ["modest", "religious", "handshake", "arabic", "photo"]
    },
    # RESTAURANT QUESTIONS (Q15-Q17)
    {
        "id": "Q15",
        "question": "What vegetarian restaurants are available in Beirut?",
        "ground_truth": "Several Beirut restaurants offer vegetarian options including Al Falamanki (Ashrafieh), Tawlet (Mar Mikhael), and Laziz (Achrafieh) which specialize in vegetarian and vegan Lebanese cuisine.",
        "source_collection": "restaurants",
        "source_id": "multiple",
        "agent_route": "restaurant_agent",
        "keywords": ["vegetarian", "beirut", "falamanki", "tawlet"]
    },
    {
        "id": "Q16",
        "question": "Where can I eat traditional Lebanese mezze in Gemmayzeh?",
        "ground_truth": "Gemmayzeh has several mezze restaurants. Al Falamanki is known for its authentic Lebanese mezze in a garden setting, open 24 hours. Sahtein offers a vibrant mezze atmosphere.",
        "source_collection": "restaurants",
        "source_id": "multiple",
        "agent_route": "restaurant_agent",
        "keywords": ["mezze", "gemmayzeh", "falamanki", "lebanese"]
    },
    {
        "id": "Q17",
        "question": "What seafood restaurants are in Beirut?",
        "ground_truth": "Seafood restaurants in Beirut include Seafood Market in Mar Mikhael and Port of Call in Gemmayzeh, both offering fresh catches in upscale settings.",
        "source_collection": "restaurants",
        "source_id": "multiple",
        "agent_route": "restaurant_agent",
        "keywords": ["seafood", "beirut", "fresh", "fish"]
    },
    # ITINERARY QUESTIONS (Q18-Q20)
    {
        "id": "Q18",
        "question": "Plan a 3 day trip in Beirut",
        "ground_truth": "A 3-day Beirut itinerary should cover the National Museum, Gemmayzeh district, Beirut Souks, Raouche Rocks, and include meals at traditional Lebanese restaurants.",
        "source_collection": "templates",
        "source_id": "3-days-in-beirut",
        "agent_route": "itinerary_agent",
        "keywords": ["day 1", "day 2", "day 3", "beirut", "museum", "gemmayzeh"]
    },
    {
        "id": "Q19",
        "question": "Plan a wine tasting weekend in the Bekaa Valley",
        "ground_truth": "A Bekaa Valley wine weekend should include visits to Chateau Ksara and Domaine Wardy for guided wine tours and tastings, staying in a vineyard hotel.",
        "source_collection": "templates",
        "source_id": "wine-country-weekend",
        "agent_route": "itinerary_agent",
        "keywords": ["bekaa", "wine", "chateau", "ksara", "tasting"]
    },
    {
        "id": "Q20",
        "question": "Plan an adventure hiking trip in Lebanon for 5 days",
        "ground_truth": "A 5-day Lebanon adventure trip should include hiking in Cedars of God, exploring Qadisha Valley, skiing at Mzaar Kfardebian, visiting Jeita Grotto, and coastal activities.",
        "source_collection": "templates",
        "source_id": "adventure-trip",
        "agent_route": "itinerary_agent",
        "keywords": ["cedar", "qadisha", "mzaar", "jeita", "hiking", "day"]
    }
]


# EMBEDDING & RETRIEVAL
def embed(text: str) -> list:
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def retrieve(question: str, collection: str, top_k: int = 5) -> list:
    """Retrieve top-k documents from Qdrant for a given question."""
    query_vector = embed(question)
    results = qdrant_client.query_points(
        collection_name=collection,
        query=query_vector,
        limit=top_k
    ).points
    return [r.payload for r in results]


# RETRIEVAL METRICS 
def precision_at_k(retrieved_ids: list, relevant_id: str, k: int) -> float:
    """Precision@K: fraction of top-K results that are relevant."""
    top_k = retrieved_ids[:k]
    relevant_count = sum(1 for r in top_k if relevant_id in str(r))
    return relevant_count / k


def recall_at_k(retrieved_ids: list, relevant_id: str, k: int) -> float:
    """Recall@K: fraction of relevant documents retrieved in top-K."""
    top_k = retrieved_ids[:k]
    found = any(relevant_id in str(r) for r in top_k)
    return 1.0 if found else 0.0


def reciprocal_rank(retrieved_ids: list, relevant_id: str) -> float:
    """MRR component: 1/rank of first relevant result (0 if not found)."""
    for i, r in enumerate(retrieved_ids):
        if relevant_id in str(r):
            return 1.0 / (i + 1)
    return 0.0


# GENERATION METRICS (LLM-as-judge) 
def evaluate_generation(question: str, context: str,
                         answer: str, ground_truth: str) -> dict:
    """
    LLM-as-judge evaluation for faithfulness, correctness, and relevance.
    Uses GPT-4o-mini to score each dimension from 0.0 to 1.0.
    """
    judge_prompt = f"""You are an expert evaluator for a Lebanon travel planning AI system.
Evaluate the following answer on three dimensions. Score each from 0.0 to 1.0.

Question: {question}
Ground Truth: {ground_truth}
Retrieved Context: {context[:800]}
System Answer: {answer[:600]}

Score these three dimensions:
1. FAITHFULNESS (0-1): Is the answer grounded in the retrieved context? Does it avoid hallucination?
2. CORRECTNESS (0-1): How accurate is the answer compared to the ground truth?
3. RELEVANCE (0-1): Does the answer address the question asked?

Reply ONLY with valid JSON in this exact format:
{{"faithfulness": 0.0, "correctness": 0.0, "relevance": 0.0, "reasoning": "brief explanation"}}"""

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.1
    )
    try:
        result = json.loads(response.choices[0].message.content)
        return result
    except json.JSONDecodeError:
        return {"faithfulness": 0.5, "correctness": 0.5,
                "relevance": 0.5, "reasoning": "parse error"}


# CALL AGENT
def call_agent(question: str, session_id: str) -> str:
    """Call Agent A and return the response text."""
    try:
        response = requests.post(
            f"{AGENT_A_URL}/chat",
            json={
                "session_id": session_id,
                "message": question,
                "num_days": 3,
                "num_people": 1,
                "hotel_budget": 100
            },
            timeout=60
        )
        return response.json().get("response", "")
    except Exception as e:
        return f"ERROR: {str(e)}"


# CONFIGURATION COMPARISON
def run_config(test_questions: list, config_name: str,
               top_k: int = 5) -> dict:
    """
    Run retrieval metrics for a specific configuration.
    Used for comparing top_k=3 vs top_k=5.
    """
    print("\n")
    print(f"Running config: {config_name} (top_k={top_k})")

    precision_scores = []
    recall_scores = []
    mrr_scores = []

    for q in test_questions:
        collection = q["source_collection"]
        # Skip restaurant questions for retrieval metrics
        # (Agent B handles them, not direct Qdrant)
        if collection == "restaurants":
            continue

        results = retrieve(q["question"], collection, top_k=top_k)
        result_ids = [str(r) for r in results]

        p_at_k = precision_at_k(result_ids, q["source_id"], k=top_k)
        r_at_k = recall_at_k(result_ids, q["source_id"], k=top_k)
        rr = reciprocal_rank(result_ids, q["source_id"])

        precision_scores.append(p_at_k)
        recall_scores.append(r_at_k)
        mrr_scores.append(rr)

        print(f"  {q['id']}: P@{top_k}={p_at_k:.2f} R@{top_k}={r_at_k:.2f} RR={rr:.2f}")
        time.sleep(0.1)

    return {
        "config": config_name,
        "top_k": top_k,
        "avg_precision_at_k": sum(precision_scores) / len(precision_scores) if precision_scores else 0,
        "avg_recall_at_k": sum(recall_scores) / len(recall_scores) if recall_scores else 0,
        "mrr": sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0,
        "num_questions": len(precision_scores)
    }


# MAIN EVALUATION
def main():
    print("\n")
    print("LEBANON TOURISM PLANNER: EVALUATION")

    results = []
    retrieval_results = {
        "precision": [],
        "recall": [],
        "mrr": []
    }
    generation_results = {
        "faithfulness": [],
        "correctness": [],
        "relevance": []
    }

    print(f"\nRunning {len(TEST_SET)} test questions")

    for i, q in enumerate(TEST_SET):
        print(f"\n[{q['id']}] {q['question'][:70]}...")

        # 1. Retrieve documents
        collection = q["source_collection"]
        retrieved = retrieve(q["question"], collection, top_k=5)
        result_ids = [str(r) for r in retrieved]

        # 2. Compute retrieval metrics (skip restaurants — Agent B handles those)
        if collection != "restaurants":
            p_at_5 = precision_at_k(result_ids, q["source_id"], k=5)
            r_at_5 = recall_at_k(result_ids, q["source_id"], k=5)
            rr = reciprocal_rank(result_ids, q["source_id"])
            retrieval_results["precision"].append(p_at_5)
            retrieval_results["recall"].append(r_at_5)
            retrieval_results["mrr"].append(rr)
            print(f"  Retrieval: P@5={p_at_5:.2f} R@5={r_at_5:.2f} MRR={rr:.2f}")
        else:
            p_at_5 = r_at_5 = rr = None
            print(f"  Retrieval: N/A (Agent B handles restaurants)")

        # 3. Call agent for answer
        session_id = f"eval-{q['id']}-{int(time.time())}"
        answer = call_agent(q["question"], session_id)
        print(f"  Answer preview: {answer[:100]}...")
        time.sleep(1)  # Rate limiting

        # 4. Generation evaluation (LLM-as-judge)
        context = "\n".join([
            f"{r.get('name', r.get('section', 'item'))}: "
            f"{r.get('description', r.get('content', ''))[:200]}"
            for r in retrieved[:3]
        ])
        gen_metrics = evaluate_generation(
            q["question"], context, answer, q["ground_truth"]
        )
        generation_results["faithfulness"].append(gen_metrics["faithfulness"])
        generation_results["correctness"].append(gen_metrics["correctness"])
        generation_results["relevance"].append(gen_metrics["relevance"])
        print(f"  Generation: F={gen_metrics['faithfulness']:.2f} "
              f"C={gen_metrics['correctness']:.2f} "
              f"R={gen_metrics['relevance']:.2f}")

        # Store full result
        results.append({
            "id": q["id"],
            "question": q["question"],
            "ground_truth": q["ground_truth"],
            "answer": answer,
            "agent_route": q["agent_route"],
            "source_collection": collection,
            "retrieval": {
                "precision_at_5": p_at_5,
                "recall_at_5": r_at_5,
                "reciprocal_rank": rr
            },
            "generation": gen_metrics
        })
        time.sleep(0.5)

    # CONFIG COMPARISON
    print("\n\nCONFIGURATION COMPARISONS")
    config_a = run_config(TEST_SET, "Config A: top_k=3", top_k=3)
    config_b = run_config(TEST_SET, "Config B: top_k=5", top_k=5)

    # AGGREGATE RESULTS
    n_retrieval = len(retrieval_results["precision"])
    n_generation = len(generation_results["faithfulness"])

    avg_precision = sum(retrieval_results["precision"]) / n_retrieval
    avg_recall = sum(retrieval_results["recall"]) / n_retrieval
    avg_mrr = sum(retrieval_results["mrr"]) / n_retrieval
    avg_faithfulness = sum(generation_results["faithfulness"]) / n_generation
    avg_correctness = sum(generation_results["correctness"]) / n_generation
    avg_relevance = sum(generation_results["relevance"]) / n_generation

    # SAVE RESULTS
    output = {
        "summary": {
            "total_questions": len(TEST_SET),
            "retrieval_questions": n_retrieval,
            "generation_questions": n_generation,
            "retrieval_metrics": {
                "avg_precision_at_5": round(avg_precision, 4),
                "avg_recall_at_5": round(avg_recall, 4),
                "avg_mrr": round(avg_mrr, 4)
            },
            "generation_metrics": {
                "avg_faithfulness": round(avg_faithfulness, 4),
                "avg_correctness": round(avg_correctness, 4),
                "avg_relevance": round(avg_relevance, 4)
            },
            "config_comparison": {
                "config_a_top_k_3": config_a,
                "config_b_top_k_5": config_b
            }
        },
        "detailed_results": results
    }

    os.makedirs("eval", exist_ok=True)
    with open("eval/results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\n\nFINAL RESULTS SUMMARY")
    print(f"\nRetrieval Metrics (over {n_retrieval} questions):")
    print(f"  Average Precision@5: {avg_precision:.4f}")
    print(f"  Average Recall@5:    {avg_recall:.4f}")
    print(f"  Mean Reciprocal Rank (MRR): {avg_mrr:.4f}")
    print(f"\nGeneration Metrics (over {n_generation} questions):")
    print(f"  Average Faithfulness: {avg_faithfulness:.4f}")
    print(f"  Average Correctness:  {avg_correctness:.4f}")
    print(f"  Average Relevance:    {avg_relevance:.4f}")
    print(f"\nConfig Comparison:")
    print(f"  top_k=3: P={config_a['avg_precision_at_k']:.4f} "
          f"R={config_a['avg_recall_at_k']:.4f} MRR={config_a['mrr']:.4f}")
    print(f"  top_k=5: P={config_b['avg_precision_at_k']:.4f} "
          f"R={config_b['avg_recall_at_k']:.4f} MRR={config_b['mrr']:.4f}")
    print(f"\nResults saved to eval/results.json")


if __name__ == "__main__":
    main()

import os
import httpx #python http client library, makes requests from python code to other services
from openai import OpenAI
from qdrant_client import QdrantClient

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
qdrant_client = QdrantClient(
    host=os.environ.get("QDRANT_HOST", "localhost"),
    port=int(os.environ.get("QDRANT_PORT", 6333))
)

EMBEDDING_MODEL = "text-embedding-3-small"
#put urls of the external services
AGENT_B_URL = os.environ.get("AGENT_B_URL", "http://localhost:8001")#agent b's container on the docker network
MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://localhost:8002")#mcp server's container

SYSTEM_PROMPT = """
You are a Lebanon trip itinerary builder.
Build detailed day-by-day travel plans using the retrieved attractions
and templates provided to you.
IMPORTANT: You MUST build exactly the number of days specified in the request.
Do not add or remove days. If the request says 3 days, build exactly 3 days.
Always include morning, afternoon, and evening activities for each day.
Include restaurant recommendations when provided.
Include transport and hotel information when provided.
Only use information from the retrieved context.
Format the itinerary clearly with Day 1, Day 2, etc.
"""
#nb of days was being ignored, i added the reinforcement for it to make sure that
#gpt does not give random number of days but actually abides by the user's request


def embed(text: str) -> list[float]:
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


#inter-service communication point where agent a calls agent b
def get_restaurants(query: str, session_id: str) -> str:
    """Call Agent B for restaurant recommendations via HTTP."""
    try:
        response = httpx.post(
            f"{AGENT_B_URL}/chat",#http://agent-b:8001/chat in docker
            json={"session_id": session_id, "message": query},#python dict to json
            timeout=30.0 #wait 30s for response so the function doesnt hang forever if agent b crashes or is slow
        )
        return response.json().get("response", "") #parses json response back to python dict
    except Exception as e:
        return f"Restaurant recommendations unavailable: {str(e)}" 
    #returns message instead of crashing so if something goes wrong, 
    #it doesnt crash the whole thing and agent a can continue with whatever info it got

#similar to get_restaurant but it calls mcp server instead because it has the needed tools for this
def get_hotel(location: str, check_in: str,
              check_out: str, budget: int = 100) -> dict:
    """Call MCP server for hotel options."""
    try:
        response = httpx.post(
            f"{MCP_SERVER_URL}/tools/find_hotel",
            json={
                "location": location,
                "check_in": check_in,
                "check_out": check_out,
                "budget_usd": budget
            },
            timeout=10.0 #it is shorter because mcp server returns stub data
        )
        return response.json()
        #returns full response as dictionary instead of getting a specific field
        #because hotel response has a structured format with options needed by the itinerary builder
    except Exception:
        return {"error": "Hotel booking unavailable"}

#same format, calls mcp server for taxi-related information
def get_taxi(origin: str, destination: str) -> dict:
    """Call MCP server for taxi estimate."""
    try:
        response = httpx.post(
            f"{MCP_SERVER_URL}/tools/estimate_taxi",
            json={"origin": origin, "destination": destination},
            timeout=10.0
        )
        return response.json()
    except Exception:
        return {"error": "Taxi estimate unavailable"}


#topk=2 because the templates are long and 2 are enough to give structure and guidance for the response
def search_templates(query: str, top_k: int = 2) -> list[dict]:
    """Search itinerary templates collection."""
    query_vector = embed(query)
    results = qdrant_client.query_points(
        collection_name="templates",
        query=query_vector,
        limit=top_k
    ).points
    return [r.payload for r in results]


#just calculations in python purely for this function
#it takes trip params and returns cost breakdown
def calculate_budget(num_days: int, hotel_budget_per_night: int = 100, num_people: int = 1, include_activities: bool = True) -> dict:
    """
    Calculates an estimated trip budget based on days, people, and preferences.
    Returns a breakdown by category.
    """

    accommodation_total = hotel_budget_per_night * num_days * num_people

    #the per day costs are estimated based on avg lebanon prices
    food_per_person_per_day = 40
    food_total = food_per_person_per_day * num_days * num_people

    transport_per_day = 20
    transport_total = transport_per_day * num_days

    activities_total = 0
    if include_activities:
        activities_per_person_per_day = 15
        activities_total = activities_per_person_per_day * num_days * num_people

    misc_total = 20 * num_days #random extras

    grand_total = accommodation_total + food_total + transport_total + activities_total + misc_total

    return {
        "num_days": num_days,
        "num_people": num_people,
        "breakdown": {
            "accommodation_usd": accommodation_total,
            "food_usd": food_total,
            "transport_usd": transport_total,
            "activities_usd": activities_total,
            "miscellaneous_usd": misc_total
        },
        "grand_total_usd": grand_total,
        "per_person_total_usd": round(grand_total / num_people, 2),#divides total over ppl and rounds to 2 decimal places
        "note": (
            "Estimates based on mid-range Lebanon travel costs. "
            "Accommodation cost varies significantly by hotel choice."
        )
    }


#main entry pt, takes user query+trip params passed from supervisor 
def run(query: str, session_id: str = "default",
        num_days: int = 3, num_people: int = 1,
        hotel_budget: int = 100) -> str:
    """Build an itinerary based on the user query."""

    # Strip any day/night count from the query text so old session history
    # like "plan me 3 days" cannot contradict the authoritative num_days
    # parameter when GPT reads the user message. Then prepend the correct
    # count so the Qdrant template search also biases toward the right length.
    import re as _re
    clean_query = _re.sub(
        r'\b\d+\s*(?:-\s*)?(?:day|days|night|nights)\b', '', query,
        flags=_re.IGNORECASE
    ).strip()
    clean_query = f"{num_days}-day trip | {clean_query}" if clean_query else f"{num_days}-day trip in Lebanon"

    #get relevant templates from qdrant
    #doesnt extract full day by day plan because it would consume too many tokens
    #this way gpt just uses the template title, duration, description as a refrence for structure
    templates = search_templates(clean_query)  #use clean_query so Qdrant finds templates matching the right duration
    templates_context = "\n\n".join([
        f"Template: {t['title']}\n"
        f"Duration: {t['duration_days']} days\n"
        f"Description: {t['description']}"
        for t in templates
    ])

    #get resto recommendation from agent b
    restaurant_query = f"Recommend restaurants for: {clean_query}"
    restaurants = get_restaurants(restaurant_query, session_id)#calls agent b)

    #get hotel options from mcp server
    #dates are hard-coded but in production they would come from the user's request
    hotels = get_hotel(
        location="Beirut",
        check_in="2026-06-01",
        check_out="2026-06-07",
        budget=hotel_budget
    )
    hotel_context = str(hotels) #converts dict to string so it gets embedded in context to send to gpt

    # Get taxi info from MCP server
    taxi = get_taxi("Beirut Airport", "Beirut City Center")
    taxi_context = str(taxi)

    # Calculate budget breakdown
    budget = calculate_budget(
        num_days=num_days,
        hotel_budget_per_night=hotel_budget,
        num_people=num_people
    )
    budget_context = (
        f"Estimated budget for {num_people} person(s) over {num_days} days:\n"
        f"  Accommodation: ${budget['breakdown']['accommodation_usd']}\n"
        f"  Food: ${budget['breakdown']['food_usd']}\n"
        f"  Transport: ${budget['breakdown']['transport_usd']}\n"
        f"  Activities: ${budget['breakdown']['activities_usd']}\n"
        f"  Miscellaneous: ${budget['breakdown']['miscellaneous_usd']}\n"
        f"  TOTAL: ${budget['grand_total_usd']} "
        f"(${budget['per_person_total_usd']} per person)"
    )

    #build full context for gpt
    #puts everything in one place
    context = f"""
Available Templates:
{templates_context}

Restaurant Recommendations:
{restaurants}

Hotel Options:
{hotel_context}

Transport Info:
{taxi_context}

Budget Estimate:
{budget_context}
"""

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nBuild EXACTLY a {num_days}-day itinerary (no more, no less) for {num_people} person(s) with a hotel budget of ${hotel_budget}/night for: {query}\n\nRemember: The itinerary MUST have exactly {num_days} days."
            }
        ],
        temperature=0.5#a bit more creative than other agents because creativity here is good for better planning
    )
    return response.choices[0].message.content
#specialist agent, it handles questions about tourist sights, beaches, historical places,
#museums, ski resorts, night life
import os
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
#filter: container that holds filtering conditions
#fieldcondition: condition on specific field

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
qdrant_client = QdrantClient(
    host=os.environ.get("QDRANT_HOST", "localhost"),
    port=int(os.environ.get("QDRANT_PORT", 6333))
)

#should be the same model used in embed_data
EMBEDDING_MODEL = "text-embedding-3-small"
SYSTEM_PROMPT = """
You are a Lebanon attractions expert.
Answer questions about tourist sites, historical places, nature spots,
beaches, ski resorts, nightlife, museums, and wineries in Lebanon.
Only answer based on the retrieved context provided to you.
If the information is not in the context, say you don't have that information.
Always include practical tips and opening hours when available.
"""

#same function in embed_data
def embed(text: str) -> list[float]:
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def search_attractions(
    query: str,
    category: str = None,
    season: str = None,
    top_k: int = 5
) -> list[dict]:
    """
    Search attractions with optional metadata filtering.
    category: filter by attraction type (historical, nature, beach, etc.)
    season: filter by best season (spring, summer, autumn, winter)
    """
    query_vector = embed(query) #converts user's question into vector to later compare it to embedding

    qdrant_filter = None#starts with no filter
    conditions = []

    #if ... only runs if provided/if true
    if category:
        #match creates a condition that says that the category field in payload=value is a must
        conditions.append(
            FieldCondition(
                key="category",
                match=MatchValue(value=category)
            )
        )
    if season:
        conditions.append(
            FieldCondition(
                key="best_seasons",
                match=MatchValue(value=season)
            )
        )
    if conditions:#only builds filter if we have at least one condition
        qdrant_filter = Filter(must=conditions)#must means all conditions should be satisfied

    #does the search and sends query vec to qdrant to find topk most similar attraction vecs
    results = qdrant_client.query_points(
        collection_name="attractions",
        query=query_vector,
        limit=top_k,
        query_filter=qdrant_filter
    ).points#gets list of results from response wrapper obj
    return [r.payload for r in results]


def run(query: str, category: str = None, season: str = None) -> str:
    """Run the attraction agent and return a response string."""
    results = search_attractions(query, category=category, season=season)

    if not results:
        return "I could not find any attractions matching your request."
        #returns a smooth message instead of crashing or not returning anything

    #builds context string from results to pass to gpt as the knowledge base for answering
    context = "\n\n".join([
        f"Name: {r['name']}\n"
        f"Category: {r['category']}\n"
        f"Location: {r['location']}\n"
        f"Description: {r['description']}\n"
        f"Opening hours: {r['opening_hours']}\n"
        f"Price: ${r['price_usd']}\n"
        f"Rating: {r['rating']}/5\n"
        f"Best seasons: {', '.join(r['best_seasons'])}\n"#.join to join seasons list
        f"Tips: {r['practical_tips']}"
        for r in results
    ])

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ],
        temperature=0.3 #if it is too high it will be unpredictable, for atractions it is better to keep it lower
    )
    return response.choices[0].message.content #extracts text response
import os
from openai import OpenAI
from qdrant_client import QdrantClient

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
qdrant_client = QdrantClient(
    host=os.environ.get("QDRANT_HOST", "localhost"),
    port=int(os.environ.get("QDRANT_PORT", 6333))
)

EMBEDDING_MODEL = "text-embedding-3-small"
SYSTEM_PROMPT = """
You are a Lebanon travel logistics expert.
Answer questions about transportation, safety, currency, SIM cards,
cultural etiquette, food, hiking, and the best time to visit Lebanon.
Use the retrieved context provided to you as your primary source.
If the exact information is not in the context but you have relevant
general information from the context, use it to give a helpful answer.
For example if asked about getting to a specific city, use the general
transport context to explain options like taxis, buses, and shared services.
Only say you don't have information if the topic is completely unrelated
to Lebanon travel logistics.
Be practical and specific in your answers.
"""


def embed(text: str) -> list[float]:
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding

#topk here is 3 unlike the attraction adj which was 5. this is because the guides has only 8 sections,
#each section being a complete topic and users usually wont ask about too many topics at once so retrieving 3 is enough
def search_guides(query: str, top_k: int = 3) -> list[dict]:
    """Search travel guides collection."""
    query_vector = embed(query)
    results = qdrant_client.query_points(
        collection_name="guides",
        query=query_vector,
        limit=top_k
    ).points
    return [r.payload for r in results]


def run(query: str) -> str:
    """Run the logistics agent and return a response string."""
    results = search_guides(query)

    if not results:
        return "I could not find logistics information for your question."

    #transformation to make context more readable for gpt, cleaner input->cleaner output
    context = "\n\n".join([
        f"Topic: {r['section'].replace('_', ' ').title()}\n{r['content']}"
        for r in results
    ])

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ],
        temperature=0.3
    )
    return response.choices[0].message.content
#note: no need for metadeta filtering like attractions because in attractions there was a category section that prompted such filtering
#here, semantic search is enough because the topics are completely different
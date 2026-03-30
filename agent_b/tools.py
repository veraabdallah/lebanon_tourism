import os
from qdrant_client import QdrantClient
from openai import OpenAI

#"" default so if variable doesnt exist, it doesnt crash at import time, just cause api calls to fail
openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
qdrant_client = QdrantClient(
    host=os.environ.get("QDRANT_HOST", "localhost"), #in docker qdrant_host=qdrant, lovalhost is for running locally
    port=int(os.environ.get("QDRANT_PORT", 6333))#qdrant client expects a nmb not str
)

#defines which openai model to use, should be the same one used to embed data
EMBEDDING_MODEL = "text-embedding-3-small"


def search_restaurants(location: str, budget: str = "mid-range") -> list:
    """
    Search the restaurant database by location and budget.
    Uses semantic vector search via Qdrant to find the most relevant restaurants.
    Called by the Google ADK agent when a user asks for restaurant recommendations.
    """
    try:
        # convert the search query into a vector
        #reason for building query string this way is because qdrant's vector search works on meaning
        query = f"restaurant in {location} {budget} budget"

        #calls open ai's embedding api to convert query into string
        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=query
        )
        query_vector = response.data[0].embedding #extracts vector

        #search qdrant for the most similar restaurants
        #send query vec and find 5 most similar entries
        results = qdrant_client.query_points(
            collection_name="restaurants",
            query=query_vector,
            limit=5
        ).points #to get the list of entries
        return [r.payload for r in results] #returns a list of resto dicts
    except Exception as e:
        # fallback if qdrant is unavailable to avoid crashing
        return [{"error": f"Search unavailable: {str(e)}"}]


def filter_by_cuisine(restaurants: list, cuisine: str = None,
                      dietary: str = None) -> list:
    """
    Filter a list of restaurants by cuisine type or dietary preference.
    Called by the agent after search_restaurants to narrow down results.
    cuisine: e.g. 'lebanese-traditional', 'seafood', 'fusion'
    dietary: e.g. 'vegetarian', 'vegan', 'halal'
    """
    results = restaurants#full list
    #if cuisine is none/ optional, filtering and dietary are skipped
    if cuisine:
        results = [
            r for r in results #new list contains only items where condition is true
            if cuisine.lower() in r.get("cuisine", "").lower()
        ]
    if dietary:
        results = [
            r for r in results
            if dietary.lower() in [
                d.lower() for d in r.get("dietary_options", [])#returns empty list of field does not exist
            ]
        ]
    return results if results else restaurants  # return all if filter is too strict
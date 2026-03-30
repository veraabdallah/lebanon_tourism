import json #to read json files
import os
import time #to add delays between calls
from pathlib import Path
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct
)

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
qdrant_client = QdrantClient(
    host=os.environ.get("QDRANT_HOST", "localhost"),#runs on machine not docker
    port=int(os.environ.get("QDRANT_PORT", 6333))
)

RAW = Path("data/raw")#folder containing json files
EMBEDDING_MODEL = "text-embedding-3-small"
VECTOR_SIZE = 1536#fixed by the model but need to pass it to qdrant so it allocates the right amnt of storage

#convert text string to vector
def embed(text: str) -> list[float]:
    """Convert text to embedding vector using OpenAI."""
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )#send to openai api and returns response obj
    return response.data[0].embedding#extracts vector, data is a list, just gets the first(0) since it is the only embedding


def create_collection(name: str):
    """Create Qdrant collection if it doesn't exist."""
    existing = [c.name for c in qdrant_client.get_collections().collections]#fetches existing collections
    if name in existing:
        print(f"  collection '{name}' already exists, recreating...")
        qdrant_client.delete_collection(name)#so i can run without duplicating data
    
    #new collection, give qdrant vector size and tells it to use cos similarity (for semantic searching)
    qdrant_client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )
    print(f"  collection '{name}' created")


print("\nEmbedding attractions...")
create_collection("attractions")

#builds path, reads text, and ignores any chars that cant be decoded as utf-8
attractions = json.loads(
    (RAW / "attractions.json").read_text(encoding="utf-8", errors="ignore")
)#json.loads parses json string into python list of dicts
points = []
for i, a in enumerate(attractions):#indx and attraction dict on each iter
    text = (
        f"{a['name']}. {a['category']} in {a['location']}. "
        f"{a['description']} "
        f"Best seasons: {', '.join(a['best_seasons'])}. "
        f"Price: ${a['price_usd']}. "
        f"Tips: {a['practical_tips']}"
    )#combined fields because the embedding model captures the meaning of the whole text
    vector = embed(text)
    points.append(PointStruct( #creates qdrant pt
        id=i,
        vector=vector,
        payload={
            "id": a["id"],
            "name": a["name"],
            "category": a["category"],
            "location": a["location"],
            "description": a["description"],
            "opening_hours": a["opening_hours"],
            "price_usd": a["price_usd"],
            "rating": a["rating"],
            "best_seasons": a["best_seasons"],
            "practical_tips": a["practical_tips"]
        }#og json fields stored
    ))
    if (i + 1) % 10 == 0:#for progress feedback
        print(f"  embedded {i + 1}/{len(attractions)}")
    time.sleep(0.1)#to stay within rate limits

#update or insert to store points into qdrant
qdrant_client.upsert(collection_name="attractions", points=points)
print(f"  done — {len(points)} attractions embedded")

#same logic as above with small changes in how the text is built
print("\nEmbedding restaurants...")
create_collection("restaurants")

restaurants = json.loads(
    (RAW / "restaurants.json").read_text(encoding="utf-8", errors="ignore")
)
points = []
for i, r in enumerate(restaurants):
    text = (
        f"{r['name']}. {r['cuisine']} restaurant in {r['location']}. "
        f"{r['description']} "
        f"Price range: {r['price_range']}. "
        f"Must try: {r['must_try']}. "
        f"Dietary options: {', '.join(r['dietary_options'])}."
    )
    vector = embed(text)
    points.append(PointStruct(
        id=i,
        vector=vector,
        payload={
            "id": r["id"],
            "name": r["name"],
            "location": r["location"],
            "cuisine": r["cuisine"],
            "price_range": r["price_range"],
            "rating": r["rating"],
            "dietary_options": r["dietary_options"],
            "description": r["description"],
            "must_try": r["must_try"],
            "group_size_max": r["group_size_max"],
            "reservation_required": r["reservation_required"]
        }
    ))
    if (i + 1) % 10 == 0:
        print(f"  embedded {i + 1}/{len(restaurants)}")
    time.sleep(0.1)

qdrant_client.upsert(collection_name="restaurants", points=points)
print(f"  done — {len(points)} restaurants embedded")


print("\nEmbedding travel guides...")
create_collection("guides")

guides = json.loads(
    (RAW / "guides.json").read_text(encoding="utf-8", errors="ignore")
)
points = []
for i, (section, content) in enumerate(guides.items()): #guides contains one big dict with 8 sections so to avoid messiness and noise, i embed each section individually
    text = f"{section.replace('_', ' ').title()}: {content}"
    vector = embed(text)
    points.append(PointStruct(
        id=i,
        vector=vector,
        payload={
            "section": section,
            "content": content
        }
    ))
    time.sleep(0.1)

qdrant_client.upsert(collection_name="guides", points=points)
print(f"  done — {len(points)} guide sections embedded")


print("\nEmbedding itinerary templates...")
create_collection("templates")

templates = json.loads(
    (RAW / "templates.json").read_text(encoding="utf-8", errors="ignore")
)
points = []
for i, t in enumerate(templates):
    days_text = " ".join([
        f"Day {d['day']} ({d['theme']}): "
        f"Morning: {d['morning']} "
        f"Afternoon: {d['afternoon']} "
        f"Evening: {d['evening']}"
        for d in t.get("days", [])
    ])
    text = (
        f"{t['title']}. {t['description']} "
        f"Duration: {t['duration_days']} days. "
        f"Type: {t['type']}. {days_text}"
    )
    vector = embed(text)
    points.append(PointStruct(
        id=i,
        vector=vector,
        payload={
            "id": t["id"],
            "title": t["title"],
            "duration_days": t["duration_days"],
            "type": t["type"],
            "description": t["description"],
            "days": t["days"]
        }
    ))
    time.sleep(0.1)

qdrant_client.upsert(collection_name="templates", points=points)
print(f"  done — {len(points)} templates embedded")


print("\nAll data embedded successfully into Qdrant")
print("\nCollections summary:")#prints nb of points in collections
for col in qdrant_client.get_collections().collections:
    info = qdrant_client.get_collection(col.name)
    print(f"  {col.name}: {info.points_count} points")
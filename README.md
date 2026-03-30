# Lebanon Tourism Planner
### Multi-Agent AI Travel Planning System

**inmind.academy Machine Learning Track, Spring 2026, Final Project**

A production-style multi-agent AI system that helps tourists plan trips to Lebanon. Users interact with a conversational interface to discover attractions, get logistics advice, and receive fully structured day-by-day itineraries. The system is built across four independent Docker microservices that communicate over HTTP, with a Retrieval-Augmented Generation (RAG) pipeline backed by Qdrant vector database.



## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Tech Stack](#3-tech-stack)
4. [Project Structure](#4-project-structure)
5. [Setup and Installation](#5-setup-and-installation)
6. [Running the System](#6-running-the-system)
7. [API Reference](#7-api-reference)
8. [RAG Pipeline](#8-rag-pipeline)
9. [Agent A: LangGraph Supervisor](#9-agent-system-a--langgraph-supervisor)
10. [Agent B: Google ADK Restaurant Recommender](#10-agent-system-b--google-adk-restaurant-recommender)
11. [MCP Server: Booking and Transport Tools](#11-mcp-server--booking-and-transport-tools)
12. [Guardrails](#12-guardrails)
13. [Data Generation and Embedding](#13-data-generation-and-embedding)
14. [Voice Interface (Bonus Feature)](#14-voice-interface-bonus-feature)
15. [Evaluation Results](#15-evaluation-results)
16. [Key Design Decisions and Reasoning](#16-key-design-decisions-and-reasoning)
17. [Changes and Bug Fixes Log](#17-changes-and-bug-fixes-log)
18. [Known Limitations](#18-known-limitations)



## 1. Project Overview

The Lebanon Tourism Planner answers a practical question: what would a production-quality AI travel assistant actually look like at the architecture level? Rather than a single monolithic chatbot, this system is built as a set of independent, cooperating services, each running in its own Docker container, each using a different AI framework where the requirements specify it.

A user can ask anything from "what historical sites are near Baalbek?" to "plan me a 5-day hiking and wine trip for two people on a $120/night budget," and the system routes the question to the right specialist agent, retrieves relevant knowledge from Qdrant, calls auxiliary services over HTTP, and returns a grounded, context-specific answer.

**What the system covers:**
- Tourist attractions across Lebanon with hours, prices, and practical tips
- Travel logistics: transportation, safety, currency, SIM cards, cultural customs, seasonal advice
- Restaurant recommendations by location, cuisine type, budget, and dietary preference
- Full day-by-day itinerary generation with hotel options, taxi estimates, and budget breakdowns



## 2. Architecture

### High-Level System Design

```
     User / Browser
          |
          | HTTP POST /chat
          v
+-------------------------------------------+
|  Container: agent-a  (Port 8000)          |
|  Framework: LangGraph + FastAPI + GPT     |
|                                           |
|   FastAPI entry point                     |
|       |                                   |
|   Input Guardrail (check_input)           |
|       |                                   |
|   LangGraph Supervisor (GPT-4o-mini)      |
|   decides which specialist handles it     |
|       |                                   |
|   +-------+--------+-----------+          |
|   |       |        |           |          |
|   v       v        v           v          |
| attract logist  itinerary  unclear        |
| _agent  _agent   _agent     _node         |
|   |       |        |                      |
|   |       |        +--HTTP--> agent-b     |
|   |       |        +--HTTP--> mcp-server  |
|   |       |                               |
|   v       v        v                      |
| Qdrant  Qdrant   Qdrant                   |
| (attract)(guides)(templates)              |
|                                           |
|   Output Guardrail (check_output)         |
+-------------------------------------------+
          |                    |
          |                    |
+---------+------+   +---------+---------+
| Container:     |   | Container:        |
| agent-b        |   | mcp-server        |
| Port 8001      |   | Port 8002         |
| Google ADK     |   | FastAPI           |
| Gemini 2.5     |   |                   |
| Flash          |   | find_hotel        |
|                |   | estimate_taxi     |
| search_rest.   |   | get_bus_schedule  |
| filter_cuisine |   |                   |
|       |        |   +-------------------+
|       v        |
|    Qdrant      |
|  (restaurants) |
+----------------+

+-----------------------------------------------+
|  Container: qdrant  (Port 6333)               |
|                                               |
|  Collections:                                 |
|   attractions  (42 entries, 1536-dim vectors) |
|   restaurants  (40 entries, 1536-dim vectors) |
|   guides       (8 sections, 1536-dim vectors) |
|   templates    (4 entries, 1536-dim vectors)  |
|                                               |
|  Persistent volume: qdrant_data               |
+-----------------------------------------------+
```

### Request Lifecycle

When a user sends "Plan me a 3-day trip in Beirut":

1. FastAPI receives the POST request at `/chat` on port 8000
2. `check_input()` in `guardrails.py` validates the message (length, blocked topics)
3. The LangGraph supervisor calls GPT-4o-mini with the routing prompt and decides this needs `itinerary_agent`
4. `itinerary_agent.py` embeds the query with `text-embedding-3-small`, searches Qdrant's `templates` collection
5. The itinerary agent calls Agent B at `http://agent-b:8001/chat` for restaurant recommendations
6. The itinerary agent calls the MCP server at `http://mcp-server:8002/tools/find_hotel` and `/estimate_taxi`
7. All context is assembled and passed to GPT-4o-mini with the itinerary system prompt
8. `check_output()` validates the response
9. The response and session ID are returned to the user

### Docker Compose Startup Order

```
qdrant (starts first, health check at /health)
    |
    +-- agent-b (waits for qdrant healthy)
    |
    +-- mcp-server (starts independently)
    |
    +-- agent-a (waits for qdrant, agent-b, and mcp-server all healthy)
    |
    +-- frontend (waits for agent-a)
```

This ordering is enforced by `depends_on` with `condition: service_healthy` in `docker-compose.yml`.



## 3. Tech Stack

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| Agent System A | LangGraph + LangChain | latest | Supervisor pattern, state graph routing |
| Agent System B | Google ADK | latest | Independent restaurant recommender (different framework) |
| LLM (Agent A) | OpenAI GPT-4o-mini | gpt-4o-mini | Routing, RAG generation, itinerary building |
| LLM (Agent B) | Google Gemini 2.5 Flash | gemini-2.5-flash | Restaurant recommendation generation |
| Embedding Model | OpenAI text-embedding-3-small | 1536 dimensions | Semantic vector search |
| Vector Database | Qdrant | latest Docker image | Stores and searches embedding vectors |
| API Framework | FastAPI + Uvicorn | latest | HTTP endpoints for all three services |
| Containerization | Docker + Docker Compose | v3.9 | Microservice isolation and orchestration |
| HTTP Client | httpx | latest | Inter-service HTTP calls |
| Data Validation | Pydantic v2 | latest | Request/response schema validation |
| Frontend | HTML + Vanilla JS | — | Chat interface served by nginx |
| Python Environment | Python 3.11 | 3.11-slim Docker image | All services |



## 4. Project Structure

```
lebanon-tourism/
├── docker-compose.yml          # Orchestrates all 4 containers
├── .env                        # API keys (never committed)
├── .env.example                # Template, commit this, not .env
│
├── agent_a/                    # Agent System A: LangGraph (Port 8000)
│   ├── main.py                 # FastAPI entry point, CORS, session management
│   ├── supervisor.py           # LangGraph StateGraph, routing logic
│   ├── attraction_agent.py     # Specialist: tourist sites, RAG over attractions
│   ├── logistics_agent.py      # Specialist: transport, safety, currency, guides RAG
│   ├── itinerary_agent.py      # Specialist: trip planning, calls Agent B + MCP
│   ├── guardrails.py           # Input/output safety checks
│   ├── requirements.txt
│   └── Dockerfile
│
├── agent_b/                    # Agent System B: Google ADK (Port 8001)
│   ├── main.py                 # FastAPI wrapper, async ADK runner
│   ├── restaurant_agent.py     # Google ADK agent definition (Gemini 2.5 Flash)
│   ├── tools.py                # search_restaurants, filter_by_cuisine (Qdrant RAG)
│   ├── requirements.txt
│   └── Dockerfile
│
├── mcp_server/                 # MCP Server: Booking Tools (Port 8002)
│   ├── main.py                 # FastAPI server exposing 3 tool endpoints
│   ├── tools.py                # find_hotel, estimate_taxi, get_bus_schedule
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/                   # Chat UI served by nginx (Port 3000)
│   ├── index.html              # Single-page chat interface
│   ├── nginx.conf
│   └── Dockerfile
│
├── data/
│   ├── raw/                    # Generated JSON knowledge bases
│   │   ├── attractions.json    # 42 Lebanese tourist attractions
│   │   ├── restaurants.json    # 40 Lebanese restaurants
│   │   ├── guides.json         # 8 travel guide sections
│   │   └── templates.json      # 4 itinerary templates
│   └── embedded/               # Placeholder for completeness(vectors in Qdrant volume)
│
├── scripts/                    # Local utility scripts (runs on host, not in Docker)
│   ├── generate_data.py        # Calls GPT to create all JSON files
│   ├── validate_data.py        # Validates JSON structure before embedding
│   └── embed_data.py           # Loads JSON into Qdrant as vector embeddings
│
└── eval/
    ├── evaluate.py             # Full evaluation script (20 questions, retrieval + generation)
    ├── results.json            # Evaluation results
    └── EVALUATION.md           # Full evaluation report with analysis
```



## 5. Setup and Installation

### Prerequisites

- Docker Desktop installed and running
- Python 3.11 with conda or venv
- An OpenAI API key (for GPT-4o-mini + text-embedding-3-small)
- A Google API key (for Gemini 2.5 Flash in Agent B, free at aistudio.google.com)

### Step 1: Clone and enter the project

```bash
git clone <repo-url>
cd lebanon-tourism
```

### Step 2: Create your environment file

```bash
cp .env.example .env
```

Open `.env` and fill in your real keys:

```bash
OPENAI_API_KEY=sk-proj-your-real-openai-key
GOOGLE_API_KEY=your-google-api-key
AGENT_B_URL=http://agent-b:8001
MCP_SERVER_URL=http://mcp-server:8002
QDRANT_HOST=qdrant
QDRANT_PORT=6333
```

**Important:** `.env` is in `.gitignore` and should never be committed. `.env.example` is committed with placeholder values so collaborators know what keys are needed.

### Step 3: Set up the local Python environment for scripts

The scripts run locally (on your machine), not inside Docker. Only install what the scripts need:

```bash
conda create -n lebanon-tourism python=3.11 -y
conda activate lebanon-tourism
pip install openai qdrant-client
```

### Step 4: Generate the knowledge base data

This step calls GPT to generate all four JSON knowledge bases. Run it once:

```bash
# Windows
set OPENAI_API_KEY=sk-proj-your-key
python scripts/generate_data.py

# Mac/Linux
export OPENAI_API_KEY=sk-proj-your-key
python scripts/generate_data.py
```

Expected output:
```
Generating attractions batch 1
  done: 30 attractions in batch 1
Generating attractions batch 2
  done: 30 attractions in batch 2
  total: 45 attractions saved
Generating restaurants batch 1
  done: 25 restaurants in batch 1
...
All data generated successfully in data/raw/
```

### Step 5: Validate the data

```bash
python scripts/validate_data.py
```

You should see:
```
ALL CHECKS PASSED data is ready to embed into Qdrant
```



## 6. Running the System

### Step 1: Start all Docker containers

```bash
docker-compose up --build
```

This builds and starts four containers in the correct dependency order. Wait until you see all health checks pass:
```
agent-a       | INFO:     Application startup complete.
agent-b       | INFO:     Application startup complete.
mcp-server    | INFO:     Application startup complete.
qdrant        | INFO     storage is loaded
```

### Step 2: Embed data into Qdrant

Open a second terminal. Qdrant must be running before this step:

```bash
conda activate lebanon-tourism
set OPENAI_API_KEY=sk-proj-your-key  # Windows
python scripts/embed_data.py
```

Expected output:
```
Embedding attractions
  collection 'attractions' created
  embedded 42/42 attractions
Embedding restaurants
  done: 40 restaurants embedded
Embedding travel guides
  done: 8 guide sections embedded
Embedding itinerary templates
  done: 4 templates embedded

All data embedded into Qdrant
  attractions: 42 points
  restaurants: 40 points
  guides: 8 points
  templates: 4 points
```

**Note:** Qdrant uses a named Docker volume (`qdrant_data`). Embeddings persist across `docker-compose down` and `up` restarts. You only need to re-run `embed_data.py` if you regenerate your JSON data or manually clear the volume.

### Step 3: Verify the system is running

```bash
# Check Agent A health
curl http://localhost:8000/health
# {"status":"ok"}

# Check Agent B health
curl http://localhost:8001/health
# {"status":"ok"}

# Check MCP server health
curl http://localhost:8002/health
# {"status":"ok"}

# Check Qdrant dashboard
# Open http://localhost:6333/dashboard in your browser
```

### Step 4: Open the chat interface

Navigate to `http://localhost:3000` in your browser. You will see the Lebanon Travel Planner chat UI.

Alternatively, test directly with curl:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What are the top historical sites in Lebanon?"}'
```

### Teardown

```bash
# Stop all containers but keep data volume
docker-compose down

# Stop containers and delete data (forces re-embedding next time)
docker-compose down -v

# If containers are in a bad state, full reset:
docker-compose down && docker container prune -f && docker network prune -f && docker-compose up --build
```



## 7. API Reference

### Agent A: Primary API (Port 8000)

**POST /chat**

Main endpoint. Accepts a user message and returns an agent response.

Request body:
```json
{
  "session_id": "optional-uuid-string",
  "message": "Plan me a 3-day trip in Beirut",
  "num_days": 3,
  "num_people": 1,
  "hotel_budget": 100
}
```

Response:
```json
{
  "response": "### 3-Day Beirut Itinerary\n\n**Day 1: History and Architecture**...",
  "session_id": "a1b2c3d4-..."
}
```

**POST /chat/stream**

Streaming version using Server-Sent Events. Sends the response word by word. The frontend uses this for a real-time typing effect.

**GET /health**

Returns `{"status": "ok"}`. Used by Docker Compose health checks to determine container readiness.

**GET /docs**

Auto-generated Swagger UI (FastAPI). Shows all endpoints with request/response schemas and a "Try it out" button.

### Agent B: Restaurant API (Port 8001)

**POST /chat**: Receives restaurant queries from Agent A. Same request/response shape as Agent A.

**GET /health**: Container health check.

### MCP Server: Tool API (Port 8002)

**POST /tools/find_hotel**
```json
{ "location": "Beirut", "check_in": "2026-06-01", "check_out": "2026-06-04", "budget_usd": 100 }
```

**POST /tools/estimate_taxi**
```json
{ "origin": "Beirut Airport", "destination": "Beirut City Center" }
```

**POST /tools/get_bus_schedule**
```json
{ "route": "Beirut-Byblos" }
```

**GET /health**: Container health check.



## 8. RAG Pipeline

### What RAG Is and Why It's Used

RAG (Retrieval-Augmented Generation) is the technique that makes this system accurate rather than hallucinatory. Instead of asking GPT to answer questions about Lebanon from its training data (which may be outdated, vague, or simply invented), RAG works in three steps:

1. **Store**: Convert domain knowledge into vector embeddings and store them in Qdrant
2. **Retrieve**: When a user asks a question, convert the question to a vector and find the most semantically similar documents
3. **Generate**: Give GPT the retrieved documents as context and instruct it to only answer from that context

This ensures the system answers "What does it cost to visit Jeita Grotto?" with the actual price from my database ($18) rather than hallucinating a number.

### Knowledge Base

The knowledge base consists of four structured JSON collections generated by GPT-4o-mini and embedded into Qdrant:

| Collection | Entries | Agent That Searches It | Content |
|-----------|---------|----------------------|---------|
| attractions | 42 | attraction_agent | Tourist sites across Lebanon: historical, nature, beach, ski, museum, religious, winery, nightlife  with hours, prices, ratings, seasonal advice |
| restaurants | 40 | restaurant_agent (Agent B) | Beirut and Lebanon restaurants with cuisine type, price range, dietary options, must-try dishes |
| guides | 8 | logistics_agent | Travel logistics: transportation, safety, currency, SIM cards, cultural etiquette, food guide, hiking trails, best time to visit |
| templates | 4 | itinerary_agent | Pre-built itinerary structures: 3 Days in Beirut, 1 Week All-Lebanon, Wine Country Weekend, Adventure Trip |

### Embedding Model Choice

**Model selected:** `text-embedding-3-small` (OpenAI)
**Dimensions:** 1536
**Similarity metric:** Cosine similarity

**Why this model:** `text-embedding-3-small` outperforms the older `text-embedding-ada-002` on standard retrieval benchmarks while costing less. The `text-embedding-3-large` model produces slightly better embeddings but at five times the cost which is not justified for this dataset size. The 1536-dimension space is rich enough to capture semantic distinctions between, for example, "historical ruins" and "ancient temple" while also recognizing they're related concepts.

**Why cosine similarity:** Cosine similarity measures the angle between two vectors in high-dimensional space, ignoring their magnitude. This is the standard metric for text embeddings because it captures semantic similarity regardless of document length.

### Chunking Strategy

**Strategy used:** Object-level chunking: each JSON entry is one chunk.

**Why this was chosen:** The data is structured as self-contained objects. A single attraction entry contains its name, category, description, hours, price, and seasonal advice all together. Splitting this mid-object (for example, with fixed-size 256-token chunks) would separate the attraction name from its opening hours, making the retrieved chunk less useful for answering questions. Object-level chunking keeps all semantically related fields together, which means a retrieved chunk is always a complete, useful unit of information.



### Text Construction for Embedding

Each JSON object is serialized into a rich text string before embedding to maximize the information captured in the vector:

```python
# Attractions
text = (
    f"{a['name']}. {a['category']} in {a['location']}. "
    f"{a['description']} "
    f"Best seasons: {', '.join(a['best_seasons'])}. "
    f"Price: ${a['price_usd']}. "
    f"Tips: {a['practical_tips']}"
)

# Restaurants
text = (
    f"{r['name']}. {r['cuisine']} restaurant in {r['location']}. "
    f"{r['description']} "
    f"Price range: {r['price_range']}. "
    f"Must try: {r['must_try']}. "
    f"Dietary options: {', '.join(r['dietary_options'])}."
)
```

This approach encodes the key searchable fields into the vector while keeping the full structured payload stored separately in Qdrant for retrieval.

### Metadata Filtering

Qdrant supports filtering search results by payload fields before or after vector similarity scoring. The attraction agent uses this for structured queries:

```python
# Example: find nature attractions best in spring
qdrant_filter = Filter(must=[
    FieldCondition(key="category", match=MatchValue(value="nature")),
    FieldCondition(key="best_seasons", match=MatchValue(value="spring"))
])
results = qdrant_client.query_points(
    collection_name="attractions",
    query=query_vector,
    limit=top_k,
    query_filter=qdrant_filter
)
```

This allows the system to answer questions like "What beaches are good in summer?" by filtering to `category=beach` and `best_seasons contains summer` before running semantic search, rather than hoping the embedding alone captures this constraint.

### top_k Selection

- **Attractions collection:** `top_k=5`: users asking about attractions benefit from variety; 5 results give GPT enough context to synthesize a rich answer
- **Guides collection:** `top_k=3`: guide sections are longer than attraction entries; 3 sections provide sufficient context without overwhelming the GPT context window
- **Templates collection:** `top_k=2`: templates are the longest entries; 2 are enough to establish the structure for itinerary generation
- **Restaurants collection:** `top_k=5`: same reasoning as attractions; variety improves recommendation quality



## 9. Agent System A: LangGraph Supervisor

### Framework Choice

Agent A is built with LangGraph, a framework from the LangChain ecosystem for building stateful agent workflows as graphs. The choice was driven by LangGraph's native support for the supervisor pattern and the need for a framework that can handle complex models.

### Supervisor Pattern

The supervisor pattern is a multi-agent architecture where one orchestrator agent reads the user request and routes it to the appropriate specialist. Each specialist is an expert in a narrow domain. This is preferable to a single do-everything agent because:

- Specialists can have tailored system prompts tuned to their domain
- Specialists search only the relevant Qdrant collection, not all collections
- Failure in one specialist doesn't affect others
- Individual specialists can be updated or replaced without touching the rest of the system

### LangGraph State Graph

The supervisor is implemented as a `StateGraph`, which is a directed graph where nodes are Python functions and edges are routing conditions. The shared state carries everything needed between nodes:

```python
class TripPlannerState(TypedDict):
    messages: Annotated[list, add_messages]   # full conversation history
    next_agent: str                            # routing decision
    session_id: str                            # conversation identifier
    final_response: str                        # assembled answer
    num_days: int                              # trip parameters (itinerary only)
    num_people: int
    hotel_budget: int
```

**Graph structure:**

```
supervisor_node
      |
      | conditional_edge (based on next_agent value)
      |
 +----+----+----------+
 |    |    |          |
 v    v    v          v
attr log  itin     unclear
_age _age _agent    _node
  |    |    |
  v    v    v
 END  END  END
```

**Routing logic:** The supervisor calls GPT-4o-mini with a system prompt listing the three specialists and their domains. GPT replies with exactly one word : `attraction_agent`, `logistics_agent`, or `itinerary_agent`. LangGraph's conditional edge reads this value and routes to the matching node.

**Iteration limit:** `config={"recursion_limit": 10}` prevents infinite loops, satisfying the guardrails requirement.

### Context Building for Follow-up Questions

`supervisor.py` passes the full session history (`sessions[session_id]`) to the LangGraph graph as the `messages` list. This means when a user asks a follow-up like "Can you change Day 2 to include the beach?", the supervisor and specialists have the previous conversation available to resolve the reference. The last 4 messages (alternating user and AI turns) are used to keep context concise.

### Streaming

The `/chat/stream` endpoint implements Server-Sent Events (SSE). After the supervisor runs synchronously, the response is split by words and yielded one token at a time:

```python
async def generate():
    response = supervisor.run(message=req.message, ...)
    for word in response.split():
        yield f"data: {json.dumps({'text': word + ' '})}\n\n"
    yield f"data: {json.dumps({'done': True, 'session_id': session_id})}\n\n"
```

This gives the frontend a real-time typing effect even though the underlying LLM call is synchronous.



## 10. Agent System B: Google ADK Restaurant Recommender

### Why a Separate Framework

Agent System B uses Google ADK for its code-first Python framework. This simulates real production architecture where different services are built and maintained by different teams using different technology choices.

Agent B uses Google ADK (Agent Development Kit) with Gemini 2.5 Flash as the underlying LLM. This creates a fundamentally different technology stack from Agent A (LangGraph + GPT-4o-mini).

### ADK Agent Architecture

Google ADK defines agents declaratively:

```python
agent = Agent(
    name="restaurant_recommender",
    model="gemini-2.5-flash",
    instruction="You are a Lebanese restaurant expert...",
    tools=[search_restaurants, filter_by_cuisine]
)
```

ADK handles the internal reasoning loop, Gemini decides when to call tools and when to return a final answer without explicit code.

### Critical Technical Fix: run_async() vs run()

**Problem encountered:** Agent B initially used `runner.run()` (synchronous). This caused `SessionNotFoundError` every time because FastAPI runs in an asyncio event loop, and `runner.run()` creates a new thread with its own event loop, and the `InMemorySessionService` sessions created in the main loop are not visible in the new thread.

**Solution:** Switched to `runner.run_async()` (awaitable coroutine that runs in FastAPI's existing event loop) and changed `session_service.create_session()` to `await session_service.create_session()` (ADK's async session API). Additionally, fresh ADK components (session service, agent, runner) are created per request to avoid cross-request session contamination.

**Why this matters architecturally:** This is a common pitfall when integrating async frameworks (like Google ADK) into async web servers (FastAPI). The event loop should be shared; you cannot spawn a new thread and expect in-memory state to be visible across thread boundaries.

### Gemini Model Update

The first code I wrote used`gemini-2.0-flash`. When I ran out of tokens I upgraded to the paid plan but Google deprecated this model for new users in March 2026. Updated to `gemini-2.5-flash`, which is the current production-stable Gemini model.

### Tools

Agent B exposes two tools that Gemini can call:

`search_restaurants(location, budget)`:  Embeds the query, searches Qdrant's restaurants collection using cosine similarity, returns the top 5 most relevant restaurants as a list of dictionaries.

`filter_by_cuisine(restaurants, cuisine, dietary)`: Post-retrieval filter applied by the agent to narrow results by cuisine type or dietary preference. This is a two-step pattern: broad semantic search first, then precise keyword filter.

### HTTP Communication from Agent A

The itinerary agent in Agent A calls Agent B using httpx:

```python
response = httpx.post(
    f"{AGENT_B_URL}/chat",
    json={"session_id": session_id, "message": query},
    timeout=30.0
)
```

`AGENT_B_URL` is set to `http://agent-b:8001` inside Docker Compose, where `agent-b` is the container name. Docker Compose puts all containers on the same internal bridge network, so container names resolve as hostnames.



## 11. MCP Server: Booking and Transport Tools

### What MCP Is

MCP (Model Context Protocol) is a standardized protocol for exposing tools to AI agents. Rather than hardcoding booking logic inside an agent, the MCP server exposes tools over a well-defined HTTP interface that any MCP-compatible agent can call. This follows the separation of concerns principle: the agent knows how to reason and retrieve; the MCP server knows how to book and estimate.

### Tools

The MCP server exposes three tools via FastAPI endpoints:

`find_hotel(location, check_in, check_out, budget_usd)`
Returns hotel options for the specified location and budget. Currently returns realistic stub data with real Lebanese hotel names (Hotel Cavalier Hamra, Le Commodore, Marble Tower). In a production system, this would call Booking.com or Expedia APIs.

`estimate_taxi(origin, destination)`
Returns estimated taxi price and duration between two points. Uses a route table covering common Lebanon city pairs (Beirut Airport to city center, Beirut to Byblos, etc.). Includes the note "Prices may vary. Negotiate before ride.". This is accurate for Lebanon where taxis do not use meters.

`get_bus_schedule(route)`
Returns departure times and ticket prices for intercity buses. Prices ($2 ticket) and departure times are calibrated to real Lebanese bus service patterns.

### Why Stub Data

The architecture is what satisfies the MCP requirement, demonstrating that an agent can call external tools over the network through a standardized protocol. Real booking API integrations (Booking.com, Google Maps) require paid contracts. The stub data follows the same structure and interface that a real implementation would use, so replacing it with live API calls is a matter of editing the function body, not changing the architecture.



## 12. Guardrails

### Input Guardrail 
`check_input(message)`

Runs before the LangGraph supervisor. Two checks:

1. **Length check:** Rejects messages longer than 500 characters. Prevents prompt injection attacks and runaway API costs.
2. **Topic check:** Rejects messages containing keywords from `BLOCKED_TOPICS = ["politics", "religion", "violence", "weapons", "drugs", "illegal", "sex", "hack"]`. The message is lowercased before checking to catch all capitalizations.

If either check fails, the guardrail returns the rejection reason directly without calling GPT. This saves API cost and keeps the system focused on Lebanon travel planning.

### Output Guardrail 
`check_output(response)`

Runs after the supervisor returns. Checks that the response is not empty or shorter than 5 characters (which would indicate a GPT failure). If the response is invalid, returns a user-friendly error message.

### Iteration Limit

LangGraph enforces `recursion_limit=10` on the state graph. This prevents any cycle from running indefinitely. Satisfies the rubric requirement for agent loop protection.

### Production Guardrail Improvements

The current guardrails use keyword matching, which has known limitations (false positives on words like "illegal" in "illegal parking" or "drugs" in "drug store"). A production system would layer in:
- A dedicated safety classifier (like Llama Guard for example)
- Semantic similarity checks: block queries that are semantically off-topic even without blocked keywords
- Output faithfulness scoring: verify the response is grounded in the retrieved context before returning



## 13. Data Generation and Embedding

### generate_data.py

Calls GPT-4o-mini to generate all four JSON knowledge bases. Uses batched API calls to avoid hitting response token limits:

- Attractions: Two batches of 30 (different geographic areas) combined into one 42-entry file
- Restaurants: Two batches of 25 (different Beirut neighborhoods and regions) combined into one 40-entry file
- Guides: One call generating a dict with 8 sections
- Templates: One call generating 4 template objects

The `ask()` helper function instructs GPT to return only valid JSON with no markdown or preamble. It retries once on `json.JSONDecodeError` before raising.

**Data counts (actual generated):**
- Attractions: 42 entries covering Beirut, Byblos, Baalbek, Sidon, Tyre, Jounieh, Bcharre, Chouf, Bekaa Valley
- Restaurants: 40 entries across Gemmayzeh, Mar Mikhael, Hamra, Achrafieh, Downtown Beirut, Jounieh, Byblos, Batroun
- Guides: 8 sections (transportation, safety, currency, sim_cards, cultural_etiquette, food_guide, hiking_trails, best_time_to_visit)
- Templates: 4 (3 Days in Beirut, 1 Week All-Lebanon, Wine Country Weekend, Adventure Trip)

Note on Careem for transportation: An earlier version of the guides mentioned Careem as a ride-sharing option in Lebanon. I fact-checked and corrected it to Bolt because Careem exited the Lebanese market in March 2022. The guides now accurately reflect Bolt as the available ride-hailing option.

### validate_data.py

Validates all four JSON files before embedding:
- File existence checks
- Schema checks (all required keys present per entry)
- Value range checks (ratings 0-5, valid enum values for category, season, price_range)
- Content length checks (guide sections not empty)

Handles the `year-round` season value that GPT sometimes generates for attractions that are genuinely open all year (like Byblos), I added this as a valid value after the first validation run.

Windows encoding note: Windows occasionally writes JSON with characters that UTF-8 strict mode cannot decode. The validate script uses `errors="ignore"` to handle this. The actual Docker containers run on Linux and read the files without issue.

### embed_data.py

Reads each JSON file, constructs rich text representations of each entry, calls the OpenAI embedding API, and upserts the results into Qdrant. Key implementation details:

- Creates (or recreates) each collection before upserting
- Vector size: 1536 (matches `text-embedding-3-small` output)
- Distance metric: `Distance.COSINE`
- Uses `qdrant_client.upsert()` which is safe to run many times
- Includes `time.sleep(0.1)` between embedding calls to avoid hitting OpenAI rate limits

## 14. Voice Interface (Bonus Feature)

The system includes an end-to-end voice interface built on top of the existing chat pipeline. Voice input and output are implemented as two new endpoints on Agent A, with corresponding UI controls in the frontend. 

### Speech-to-Text (STT)

The frontend uses a two-path strategy. In Chrome and Edge, the browser's built-in **Web Speech API** transcribes audio locally at zero cost with no round-trip delay. In Firefox and Safari, the browser records audio using the `MediaRecorder` API and sends the WebM file to the `POST /transcribe` endpoint, which forwards it to OpenAI Whisper (`whisper-1`) and returns the transcript as JSON. In both cases the transcript is dropped into the message input and sent as a normal `/chat/trace` request so the agent pipeline receives it as plain text and is unaware that it came from voice.

### Text-to-Speech (TTS)

After each agent response, the frontend calls `POST /speak` with the response text. The endpoint strips markdown syntax (bold markers, headers, bullet dashes, and horizontal rules) using regex before passing the clean text to OpenAI TTS (`tts-1` model, `alloy` voice). The server streams back MP3 audio which the browser plays via the HTML5 Audio API. A "Read aloud" button also appears with every assistant message so the user can replay any response manually.

### API Endpoints Added

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/transcribe` | POST | Receives WebM/WAV audio, returns `{"transcript": "..."}` via Whisper |
| `/speak` | POST | Receives text, returns MP3 audio stream via OpenAI TTS |

### Package Added

`python-multipart` required by FastAPI to handle audio file uploads (`UploadFile`). Added to `agent_a/requirements.txt`.



## 15. Evaluation Results

Full evaluation methodology, analysis, and failure cases are documented in `eval/EVALUATION.md`. Summary below.

### Test Set

20 questions with ground truth answers, covering all four agent routes and all four Qdrant collections. Restaurant questions (Q15-Q17) are handled by Agent B's own RAG pipeline and are not evaluated for retrieval metrics at the Qdrant level.

### Retrieval Metrics (17 questions, top_k=5)

| Metric | Score | Interpretation |
|--------|-------|----------------|
| Precision@5 | 0.20 | Artifact of single-ground-truth methodology |
| Recall@5 | 1.00 | Correct document retrieved every time |
| MRR | 1.00 | Correct document always ranked first |

**Note on Precision@5:** With top_k=5 and only one ground-truth document per question, the maximum achievable precision is 1/5 = 0.20. The critical metrics are Recall (1.00) and MRR (1.00), which confirm that the correct document was always retrieved and always ranked first. The embedding model is performing effectively.

### Generation Metrics (LLM-as-Judge, 20 questions)

| Metric | Score |
|--------|-------|
| Average Faithfulness | 0.84 |
| Average Correctness | 0.83 |
| Average Relevance | 0.895 |

### Per-Agent Breakdown

| Agent | Questions | Faithfulness | Correctness | Relevance |
|-------|-----------|-------------|-------------|-----------|
| attraction_agent | Q01-Q07 | 1.00 | 1.00 | 1.00 |
| logistics_agent | Q08-Q14 | 1.00 | 1.00 | 1.00 |
| restaurant_agent | Q15-Q17 | 0.43 | 0.30 | 0.60 |
| itinerary_agent | Q18-Q20 | 0.50 | 0.57 | 0.70 |

### Configuration Comparison (top_k=3 vs top_k=5)

| Config | top_k | Precision@K | Recall@K | MRR |
|--------|-------|-------------|----------|-----|
| Config A | 3 | 0.333 | 1.00 | 1.00 |
| Config B | 5 | 0.200 | 1.00 | 1.00 |

Both configurations retrieve the correct document every time (identical Recall and MRR). The precision difference is a mathematical artifact. top_k=5 is used as the default for attraction and itinerary queries for answer variety. top_k=3 is used for guides to avoid long context.



## 16. Key Design Decisions and Reasoning

This section explains the "why" behind the major technical choice.

### Decision 1: Two Independent Agent Systems on Different Frameworks

Agent A (LangGraph + GPT) and Agent B (Google ADK + Gemini) run in separate Docker containers and communicate only over HTTP.

**Why:** The project requirement explicitly forbids Agent B from being a Python import inside Agent A. This simulates real production microservice architecture. In practice, a large company's travel platform would have a core trip planning service (Agent A) that calls a restaurant recommendation service built by a different team (Agent B). The restaurant service might even be a third-party API. Making them communicate over HTTP ensures they are independent: different deployments, different scaling, different update cycles, different failure domains.

**Tradeoff:** HTTP adds latency (~5-30ms per call) and complexity (error handling, timeouts) compared to a direct function call. The architectural benefits outweigh this cost for a production system.

### Decision 2: LangGraph for Agent A's Supervisor Pattern

The supervisor uses LangGraph's StateGraph with nodes and conditional edges.

**Why:** LangGraph provides state management, routing, and iteration limits out of the box. Writing a supervisor loop manually would require implementing state passing, routing logic, error recovery, and loop protection from scratch. LangGraph's TypedDict-based state makes it easy to add fields (like `num_days`, `hotel_budget`) that flow through the entire graph without explicitly passing them as function arguments to every node.

**Tradeoff:** LangGraph adds a dependency and a learning curve. For a simpler system with only one or two paths, a plain if-statement would be cleaner. For a system designed to scale to more specialists, the graph model is the right abstraction.

### Decision 3: Google ADK with Gemini for Agent B

Agent B uses Google ADK (not LangChain/LangGraph) and Gemini 2.5 Flash (not GPT).

**Why:** Google ADK is a well-supported production framework from Google. Using Gemini also demonstrates multi-LLM architecture: the same system uses two different LLM providers (OpenAI and Google) for different agents. This is realistic for production systems where different tasks have different cost/capability tradeoffs.

**Tradeoff:** Managing two different LLM providers means two API keys and two billing accounts. The added complexity is justified by meeting the architectural requirement.

### Decision 4: Qdrant as the Vector Database

Qdrant runs in a Docker container with a named persistent volume.

**Why:** The project requirements explicitly specify Qdrant. Qdrant is open source, self-hosted, and runs locally in Docker with no usage fees. It supports cosine similarity, payload-based metadata filtering, and named collections, all features used in this project. The named volume (`qdrant_data`) ensures vectors persist across container restarts, so there is no need to re-embed every time I rebuild the application containers.


### Decision 5: OpenAI text-embedding-3-small

All embeddings use `text-embedding-3-small` from OpenAI at 1536 dimensions.

**Why:** This model offers the best cost-to-performance ratio in the OpenAI embedding lineup. It outperforms `text-embedding-ada-002` (the previous generation) while costing significantly less. `text-embedding-3-large` produces better embeddings but at 5x the cost which is not justified for a dataset of fewer than 200 documents where the performance difference would be negligible. Consistent use of one embedding model across all collections ensures the vector spaces are comparable.

**Important constraint:** The same embedding model must be used at both index time (when `embed_data.py` runs) and query time (when agents embed user queries). Changing the model would require re-embedding all collections.

### Decision 6: Object-Level Chunking

Each JSON entry (one attraction, one restaurant, one guide section, one template) is embedded as a single chunk.

**Why:** The data is structured in semantically complete objects. An attraction entry is a self-contained unit of information including: name, description, hours, price, and tips which all belong together. Splitting it at a token boundary would separate the attraction name from its practical tips, making retrieved chunks less useful for answering questions. Object-level chunking respects the natural semantic boundaries of the data.

**Tradeoff:** Some entries (especially templates with multiple days) are long, which may slightly reduce embedding precision since longer texts dilute the signal. This was an acceptable tradeoff given the retrieval results (MRR=1.00 on all tested questions).

### Decision 7: Separate Restaurant Agent Node in Supervisor

The LangGraph supervisor has a dedicated `restaurant_agent` node that calls Agent B via HTTP, rather than having the itinerary agent call Agent B directly for all restaurant queries.

**Why:** A user might ask "recommend restaurants in Gemmayzeh" without asking for a full itinerary. Routing this through `itinerary_agent` would generate a full trip plan when the user only wanted restaurant suggestions. Having a dedicated restaurant node in the supervisor ensures restaurant-only queries are handled cleanly, while the itinerary agent also calls Agent B when building full plans.

### Decision 8: Session Management with In-Memory Dict

Conversation history is stored in a Python dictionary `sessions: dict = {}` keyed by `session_id` (a UUID).

**Why:** For a demo and academic project, in-memory session storage is sufficient. It is simple to implement, requires no additional infrastructure, and handles the conversation history requirement.

**Tradeoff:** In-memory sessions are lost when the container restarts and cannot be shared across multiple instances of Agent A. A production system would use Redis (fast, persistent, shared across instances).


## 17. Changes and Bug Fixes Log

This section tracks all significant changes made during development, with technical explanations of what broke and why the fix worked.

### Fix 1: Qdrant query_points API (Breaking Change)

**Version:** qdrant-client v1.17.1+
**Symptom:** `AttributeError: 'QdrantClient' object has no attribute 'search'` when running agents inside Docker.
**Root cause:** The `qdrant_client.search()` method was deprecated and removed in qdrant-client v1.17.1. The new API uses `qdrant_client.query_points()`.
**Change made:** Updated all search calls in `attraction_agent.py`, `logistics_agent.py`, `itinerary_agent.py`, and `agent_b/tools.py`:

```python
# Before (broken):
results = qdrant_client.search(
    collection_name="attractions",
    query_vector=query_vector,
    limit=top_k
)
hits = results  # results was a list directly

# After (correct):
response = qdrant_client.query_points(
    collection_name="attractions",
    query=query_vector,
    limit=top_k
)
hits = response.points  # must access .points attribute
```

### Fix 2: Agent B SessionNotFoundError

**Symptom:** Every request to Agent B returned `SessionNotFoundError: Session 'abc123' not found`.
**Root cause:** FastAPI runs in an asyncio event loop. `runner.run()` (synchronous) spawns a new thread with its own event loop. `InMemorySessionService` stores sessions in memory but the session created in the main thread's loop is not visible in the new thread's loop.
**Change made:** Replaced `runner.run()` with `await runner.run_async()`. Changed `session_service.create_session()` to `await session_service.create_session()`. Moved all ADK component initialization inside the request handler to create fresh components per request.

```python
# Before (broken):
for event in runner.run(user_id="user", session_id=session_id, ...):
    ...

# After (correct):
async for event in runner.run_async(user_id="user", session_id=session_id, ...):
    ...
```

### Fix 3: Gemini Model Deprecation

**Symptom:** Agent B returned model-not-found errors.
**Root cause:** `gemini-2.0-flash` was deprecated for new Google API users in March 2026.
**Change made:** Updated `restaurant_agent.py` model string from `"gemini-2.0-flash"` to `"gemini-2.5-flash"`.

### Fix 4: ADK Event Structure

**Symptom:** Agent B returned empty responses even when the ADK runner appeared to complete successfully.
**Root cause:** Gemini ADK final response events may have their text in different locations depending on whether the agent used tools. Sometimes `event.content.parts` is populated, sometimes `event.response.parts`.
**Change made:** Added `hasattr` checks to handle both event structures:

```python
async for event in runner.run_async(...):
    if event.is_final_response():
        if hasattr(event, 'content') and event.content and event.content.parts:
            response_text = event.content.parts[0].text
        elif hasattr(event, 'response') and event.response and event.response.parts:
            response_text = event.response.parts[0].text
        break
```






### Fix 5: Windows UTF-8 Encoding Error in Validation Script

**Symptom:** `validate_data.py` crashed with `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe2` on Windows.
**Root cause:** Windows writes certain characters with a byte order mark or encoding variant that Python's strict UTF-8 mode rejects. The JSON files themselves are valid.
**Change made:** Added `errors="ignore"` to all `read_text()` calls in `validate_data.py`. This only affects the local validation script, the Docker containers run on Linux and read the files without issue.

### Fix 6: Windows UTF-8 Encoding Error in Validation Script

**Symptom:** `validate_data.py` crashed with `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe2` on Windows.
**Root cause:** Windows writes certain characters with a byte order mark or encoding variant that Python's strict UTF-8 mode rejects. The JSON files themselves are valid.
**Change made:** Added `errors="ignore"` to all `read_text()` calls in `validate_data.py`. This only affects the local validation script, the Docker containers run on Linux and read the files without issue.
## 18. Known Limitations

**Restaurant agent cuisine-type search:** The `search_restaurants` tool constructs its query as `"restaurant in {location} {budget} budget"`. The cuisine type from the user message is not included in the embedding query. This caused Q17 (seafood restaurants) to return no results. Fix: extract cuisine type and include it in the query string.

**Itinerary day-count reliability:** When the requested trip duration (e.g., 5 days) conflicts with structural patterns in the GPT context (e.g., hotel booking data formatted for 3 days), GPT tends to follow the context pattern rather than the explicit instruction. Fix: ensure all context data uses the actual `num_days` value, and add post-generation validation that counts days in the output. 

**Itinerary day-count source:** The number of days used to build the itinerary is taken from the Days field in the frontend options bar, not from any number the user types in the chat message. If a user sets the bar to 3 and types "plan me a 5 day trip", the system builds a 3-day itinerary. This is a deliberate architectural choice, the options bar is the authoritative input for trip parameters, but it is unintuitive and can confuse users who expect the typed number to take precedence. A future fix would parse the day count from the message text and use it to override the options bar value, or display a warning when the two values conflict.

Also, when session history contains a previous itinerary with a different day count, old numbers embedded in the conversation context can contradict the current `num_days` parameter. This was partially addressed by stripping day-count phrases from the query string before passing it to GPT, but the fundamental limitation of the frontend options bar as the sole authoritative source remains.

**Restaurant dietary filtering:** The `filter_by_cuisine` function matches the `vegetarian` tag in `dietary_options`. Some restaurants have this tag because they offer some vegetarian options, but their `must_try` dish is non-vegetarian (e.g., Grilled Salmon). Fix: add secondary filtering that excludes restaurants whose `must_try` dish contains non-vegetarian items when a vegetarian filter is applied.

**In-memory session storage:** Sessions are lost on container restart. Suitable for demos but not production. A Redis session store would be the production solution.

**MCP tools return stub data:** `find_hotel`, `estimate_taxi`, and `get_bus_schedule` return stub data rather than calling real booking APIs. The architecture is correct; only the tool implementations are stubs.



## Environment Variables Reference

| Variable | Required | Default (Docker) | Description |
|----------|----------|-----------------|-------------|
| `OPENAI_API_KEY` | Yes | — | OpenAI API key for GPT-4o-mini and embeddings |
| `GOOGLE_API_KEY` | Yes | — | Google API key for Gemini 2.5 Flash (Agent B) |
| `AGENT_B_URL` | Yes | `http://agent-b:8001` | URL Agent A uses to call Agent B |
| `MCP_SERVER_URL` | Yes | `http://mcp-server:8002` | URL Agent A uses to call MCP server |
| `QDRANT_HOST` | Yes | `qdrant` | Qdrant container hostname |
| `QDRANT_PORT` | Yes | `6333` | Qdrant REST API port |




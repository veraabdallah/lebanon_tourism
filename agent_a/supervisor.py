#langGraph supervisor that routes requests to the right specialist agent
#built as a StateGraph, nodes are the supervisor and specialists
#edges are the conditional routing decisions between them

import os
import time
import logging
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import attraction_agent
import logistics_agent
import itinerary_agent

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"]
)

# ── Pipeline trace logger ────────────────────────────────────────────────────
# Writes to stdout so docker-compose logs shows the full execution path.
# Format:  HH:MM:SS [TRACE] <step> | <detail>
# Lets you see: which node ran, routing decision, Qdrant/HTTP calls, timing.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [TRACE] %(message)s",
    datefmt="%H:%M:%S"
)
trace = logging.getLogger("pipeline")


#state is the shared object passed between all nodes in the graph
#shared obj that gets passed between every node in the graph
class TripPlannerState(TypedDict):
    messages: Annotated[list, add_messages] #conv history
    next_agent: str #which agent to call next
    session_id: str#passed to itinerart agent
    final_response: str #specialist writes answer here
    num_days: int
    num_people: int
    hotel_budget: int
    _trace_start: float  # wall-clock time stamp injected at graph entry for total latency reporting


SUPERVISOR_PROMPT = """
You are a supervisor for a Lebanon travel planning system.
Given a user message, decide which specialist should handle it.

Specialists:
- attraction_agent: handles questions about tourist sites, things to do,
  places to visit, historical sites, beaches, ski resorts, nightlife, museums
- logistics_agent: handles questions about transport, safety, currency,
  SIM cards, cultural tips, food guide, hiking, best time to visit,
  and how to get between cities or locations in Lebanon
- itinerary_agent: handles requests to build a trip plan, itinerary,
  day-by-day schedule, or multi-day travel plan
- restaurant_agent: handles ALL questions about restaurants, food
  recommendations, dining, where to eat, cuisine preferences,
  dietary restrictions, vegetarian or vegan options
- unclear: use this when the message is too vague, off-topic for Lebanon
  tourism, or cannot be clearly routed to any specialist

Reply with ONLY one of these exact words:
attraction_agent
logistics_agent
itinerary_agent
restaurant_agent
unclear
"""

#solves the problem of follow-up questions
def build_context(messages: list) -> str:
    """
    Builds context from recent conversation history including both
    user messages and AI responses. This allows the agent to reference
    what it previously said, resolving pronouns and follow-up questions
    across multiple turns.
    Takes last 2 full exchanges (user + AI) plus current message.
    """
    def get_content(msg) -> str:
        if isinstance(msg, dict): #takes msg or dict because it can be a lanchain message obj or a python dict depending on where its coming from
            return msg.get("content", "")
        return msg.content

    def is_human(msg) -> bool:
        if isinstance(msg, dict):
            return msg.get("role") == "user"
        return hasattr(msg, "type") and msg.type == "human"

    def is_ai(msg) -> bool:
        if isinstance(msg, dict):
            return msg.get("role") == "assistant"
        return hasattr(msg, "type") and msg.type == "ai"

    current = get_content(messages[-1])#current message

    if len(messages) <= 1:
        return current

    #build context from previous messages
    #take up to last 4 messages (2 exchanges) before the current one
    #user + ai pairs
    history = messages[:-1]
    recent = history[-4:] if len(history) >= 4 else history #takes the last 4 messages before current

    context_parts = []
    for msg in recent:
        if is_human(msg):
            context_parts.append(f"User: {get_content(msg)}")
        elif is_ai(msg):
            #include a short summary of AI response first 200 chars to avoid token explosion
            ai_content = get_content(msg)[:200]
            context_parts.append(f"Assistant mentioned: {ai_content}...")

    context_parts.append(f"User: {current}")
    return " | ".join(context_parts)



def supervisor_node(state: TripPlannerState) -> TripPlannerState:
    """Reads the latest user message and decides which specialist handles it."""
    t0 = time.time()

    #use build_context so supervisor has conversation context for routing
    #this prevents follow-up questions being routed to unclear
    context = build_context(state["messages"])

    # Trace: show what the supervisor is reading before it calls GPT
    user_preview = context[:120].replace("\n", " ")
    trace.info(f"SUPERVISOR  | routing on: \"{user_preview}{'...' if len(context) > 120 else ''}\"")

    #calls gpt with sys message to give instructions for routing and human message for the convo context
    response = llm.invoke([
        SystemMessage(content=SUPERVISOR_PROMPT),
        HumanMessage(content=context)
    ])

    next_agent = response.content.strip().lower() #normalizes the response

    valid_agents = ["attraction_agent", "logistics_agent",
                    "itinerary_agent", "restaurant_agent", "unclear"]
    if next_agent not in valid_agents:
        next_agent = "unclear"

    # Trace: routing decision + how long the GPT routing call took
    elapsed = round((time.time() - t0) * 1000)
    trace.info(f"SUPERVISOR  | decision → {next_agent.upper()} ({elapsed}ms)")

    return {**state, "next_agent": next_agent, "_trace_start": t0}#returns updated state and spreads existing fields but overwrites next agent to update the state


#for each specialist node what happens is:
#1. build context from convo history
#2. call specialist's run function with the context
#3. return state with the response in final response and append to messages
def attraction_node(state: TripPlannerState) -> TripPlannerState:
    """
    Handles attraction queries with conversation context.
    Combines previous message with current to resolve references.
    """
    t0 = time.time()
    trace.info("ATTRACTION  | started — embedding query → Qdrant attractions (top_k=5)")

    context = build_context(state["messages"])
    response = attraction_agent.run(context)

    # Trace: how long the specialist took + first 80 chars of its answer
    elapsed = round((time.time() - t0) * 1000)
    total   = round((time.time() - state.get("_trace_start", t0)) * 1000)
    trace.info(
        f"ATTRACTION  | done ({elapsed}ms) | total: {total}ms | "
        f"\"{response[:80].replace(chr(10), ' ')}...\""
    )

    return {
        **state,
        "final_response": response,
        "messages": state["messages"] + [AIMessage(content=response)] #adds ai's response to message history
    }


def logistics_node(state: TripPlannerState) -> TripPlannerState:
    """
    Handles logistics queries with conversation context.
    Combines previous message with current to resolve references.
    """
    t0 = time.time()
    trace.info("LOGISTICS   | started — embedding query → Qdrant guides (top_k=3)")

    context = build_context(state["messages"])
    response = logistics_agent.run(context)

    elapsed = round((time.time() - t0) * 1000)
    total   = round((time.time() - state.get("_trace_start", t0)) * 1000)
    trace.info(
        f"LOGISTICS   | done ({elapsed}ms) | total: {total}ms | "
        f"\"{response[:80].replace(chr(10), ' ')}...\""
    )

    return {
        **state,
        "final_response": response,
        "messages": state["messages"] + [AIMessage(content=response)]
    }


#same but uses the get function to get params and puts defaults
def itinerary_node(state: TripPlannerState) -> TripPlannerState:
    """
    Handles itinerary requests with conversation context and budget params.
    Combines previous message with current to resolve references.
    """
    t0         = time.time()
    num_days     = state.get("num_days", 3)
    num_people   = state.get("num_people", 1)
    hotel_budget = state.get("hotel_budget", 100)

    # Trace: show trip params so you can verify the frontend values arrived correctly
    trace.info(
        f"ITINERARY   | started — {num_days} days, {num_people} people, "
        f"${hotel_budget}/night | will call Agent B + MCP server"
    )

    context    = build_context(state["messages"])
    session_id = state.get("session_id", "default")
    response   = itinerary_agent.run(
        context,
        session_id=session_id,
        num_days=num_days,
        num_people=num_people,
        hotel_budget=hotel_budget
    )

    elapsed = round((time.time() - t0) * 1000)
    total   = round((time.time() - state.get("_trace_start", t0)) * 1000)
    trace.info(
        f"ITINERARY   | done ({elapsed}ms) | total: {total}ms | "
        f"\"{response[:80].replace(chr(10), ' ')}...\""
    )

    return {
        **state,
        "final_response": response,
        "messages": state["messages"] + [AIMessage(content=response)]
    }


#if the question is vague/ unrelated/ too long, the supervisor routes to the unclear node
#gives user clear guidance on what the system can do
def unclear_node(state: TripPlannerState) -> TripPlannerState:
    """
    Handles vague or off-topic messages by returning a helpful
    clarification menu instead of calling any RAG pipeline.
    This saves API calls and gives the user better guidance.
    """
    # Trace: explicitly show that no RAG pipeline or LLM specialist call happened
    total = round((time.time() - state.get("_trace_start", time.time())) * 1000)
    trace.info(f"UNCLEAR     | returned help menu — no Qdrant/LLM call | total: {total}ms")

    response = (
        "I am your Lebanon travel planning assistant. "
        "I can help you with:\n\n"
        "- **Attractions** — historical sites, beaches, ski resorts, "
        "nightlife, museums, wineries\n"
        "- **Logistics** — transport, safety, currency, SIM cards, "
        "cultural tips, best time to visit\n"
        "- **Itineraries** — day-by-day trip plans, multi-day schedules, "
        "budget estimates\n"
        "- **Restaurants** — dining recommendations by location, "
        "cuisine, and budget\n\n"
        "What would you like to know about Lebanon?"
    )
    return {
        **state,
        "final_response": response,
        "messages": state["messages"] + [AIMessage(content=response)]
    }


#calls agent b. note that itinerary_agent.get_restaurants() is reused here rather than writing it again
def restaurant_node(state: TripPlannerState) -> TripPlannerState:
    """
    Handles restaurant queries by calling Agent B directly via HTTP.
    Agent B is an independent service using Google ADK + Gemini.
    This is the inter-service communication point between Agent A and Agent B.
    """
    t0 = time.time()
    trace.info("RESTAURANT  | started — HTTP call → Agent B (Google ADK / Gemini 2.5 Flash)")

    context    = build_context(state["messages"])
    session_id = state.get("session_id", "default")

    #call agent b over http inter-service communication
    response = itinerary_agent.get_restaurants(context, session_id)

    if not response or "unavailable" in response.lower():
        # Trace: flag that Agent B did not respond so it's visible in logs
        trace.info("RESTAURANT  | Agent B unreachable — returning fallback message")
        response = (
            "I was unable to reach the restaurant recommendation service. "
            "Please try again in a moment."
        )

    elapsed = round((time.time() - t0) * 1000)
    total   = round((time.time() - state.get("_trace_start", t0)) * 1000)
    trace.info(
        f"RESTAURANT  | done ({elapsed}ms) | total: {total}ms | "
        f"\"{response[:80].replace(chr(10), ' ')}...\""
    )

    return {
        **state,
        "final_response": response,
        "messages": state["messages"] + [AIMessage(content=response)]
    }


#returns the next agent from the state
def route(state: TripPlannerState) -> str:
    """Tells LangGraph which node to go to next based on supervisor decision."""
    return state["next_agent"]


#assembles the whole graph with nodes and edges specifying the supervisor as the entry point
def build_graph():
    graph = StateGraph(TripPlannerState)
        #name used in edges, python function
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("attraction_agent", attraction_node)
    graph.add_node("logistics_agent", logistics_node)
    graph.add_node("itinerary_agent", itinerary_node)
    graph.add_node("restaurant_agent", restaurant_node)
    graph.add_node("unclear", unclear_node)

    #first node that always runs
    graph.set_entry_point("supervisor")

    #call route to decide where to go after supervisor
    graph.add_conditional_edges(
        "supervisor",
        route,
        {
            "attraction_agent": "attraction_agent",
            "logistics_agent": "logistics_agent",
            "itinerary_agent": "itinerary_agent",
            "restaurant_agent": "restaurant_agent",
            "unclear": "unclear"
        }
    )

    #after specialist, stop and return the state
    #supervisor->specialist->done
    graph.add_edge("attraction_agent", END)
    graph.add_edge("logistics_agent", END)
    graph.add_edge("itinerary_agent", END)
    graph.add_edge("restaurant_agent", END)
    graph.add_edge("unclear", END)

    #compile graph into executable obj, validate structure, check for disconnected nodes, preps for execution
    return graph.compile()


#build once at import time, reused for all requests
app_graph = build_graph()


#public entry pt called by main
def run(message: str, session_id: str = "default",
        history: list = None, num_days: int = 3,
        num_people: int = 1, hotel_budget: int = 100) -> str:
    """
    Main entry point called by main.py.
    Takes a user message and returns the agent response.
    history: previous messages in this session for context.
    """
    # Trace: log the incoming request at the very top before any processing
    trace.info(
        f"REQUEST     | session={session_id} | "
        f"{num_days} days / {num_people} people / ${num_days}/night | "
        f"\"{message[:100]}{'...' if len(message) > 100 else ''}\""
    )

    messages = history or [] #[] if history is None
    messages.append(HumanMessage(content=message)) #adds new message to history

    #runs graph with init state
    #executes supervisor->specialist->done then returns final state
    result = app_graph.invoke(
        {
            "messages": messages,
            "next_agent": "",
            "session_id": session_id,
            "final_response": "",
            "num_days": num_days,
            "num_people": num_people,
            "hotel_budget": hotel_budget,
            "_trace_start": time.time()  # captured here; supervisor_node overwrites with its own t0 after context is built
        },
        config={"recursion_limit": 10} #safety feature, if graph loops, it stops after 10 steps instead of getting stuck forevr
    )
    return result["final_response"] #extracts response text and returns it to main


def route_only(message: str, history: list = None) -> str:
    """
    Lightweight routing-only call used by main.py's /chat/trace endpoint.
    Runs the same supervisor LLM call as supervisor_node but returns just
    the agent name string — without invoking the full LangGraph graph or
    any specialist. This lets the trace endpoint show the routing decision
    as a live SSE step before the actual run() call fires.
    """
    #build context the same way supervisor_node does so routing is consistent
    messages = history or []
    messages.append(HumanMessage(content=message))
    context = build_context(messages)

    response = llm.invoke([
        SystemMessage(content=SUPERVISOR_PROMPT),
        HumanMessage(content=context)
    ])

    next_agent = response.content.strip().lower()

    #same validation list as supervisor_node
    valid_agents = ["attraction_agent", "logistics_agent",
                    "itinerary_agent", "restaurant_agent", "unclear"]
    if next_agent not in valid_agents:
        next_agent = "unclear"

    return next_agent
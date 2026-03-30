#fast wrapper for agent b, restaurant recommender
#uses google adk with gemini and is independent from agent a's langgraph stack
#uses run_async() instead of run() to avoid threading issues with fastapi

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel #used to define the structure of request body
from google.adk.agents import Agent #creates gemini powered agent with tools and instructions
from google.adk.runners import Runner #manages agent execution and convo loop (sending messages, receiving responses, calling tools when agent decides)
from google.adk.sessions import InMemorySessionService #manages convo sessions, stores the state of each convo in memory ram. it is cleared on restart
from google.genai import types #used for types.Content and types.Part (data structures for sending messages to the gemini model)
from tools import search_restaurants, filter_by_cuisine
import uuid #unique identifier, to create a new session id for each request
import os

#creates fastapi application
app = FastAPI()

os.environ.setdefault("GOOGLE_API_KEY", os.environ.get("GOOGLE_API_KEY", ""))

SYSTEM_PROMPT = """
You are a Lebanese restaurant expert.
When given a location, budget, cuisine preference, or dietary restriction,
you search the restaurant database and return the best matches.
Only recommend restaurants from the retrieved results.
If no results match, say so clearly.
Always mention the must-try dish for each recommendation.
Format your response clearly with restaurant name, cuisine, price range,
rating, and must-try dish for each recommendation.
"""


class ChatRequest(BaseModel):
    session_id: str = None
    message: str

#called by docker through the healthcheck
@app.get("/health")
def health():
    return {"status": "ok"}


#handles post requests to chat
@app.post("/chat")
#async function, used await inside
#pydantic validates automatically the request body as ChatRequest object
async def chat(req: ChatRequest):
    try:
        #create fresh adk components per request
        #inMemorySessionService creates new empty session store that only lives for this req
        session_service = InMemorySessionService()

        #create gemini agent
        agent = Agent(
            name="restaurant_recommender",
            model="gemini-2.5-flash",
            description="Recommends Lebanese restaurants based on user preferences.",
            instruction=SYSTEM_PROMPT,
            tools=[search_restaurants, filter_by_cuisine]
        )

        #connects agent to session service
        #manages convo loop, sends user messages to gemini, handles tool calls and final response
        runner = Runner(
            agent=agent,
            app_name="restaurant_recommender",
            session_service=session_service
        )

        #new session id, unique and random
        #agent b doesnt maintain convo history across calls from agent a
        session_id = str(uuid.uuid4())

        #create session before running
        #await tells python to actually run the method and wait for it to complete before moving to the next line
        #app name and user id required by adk session management system
        await session_service.create_session(
            app_name="restaurant_recommender",
            user_id="user",
            session_id=session_id
        )

        #Content obj, adk format for messages
        content = types.Content(
            role="user",
            #creates a text part and takes the str data from req.message and wraps it in a text part
            #tells model to read input as text
            parts=[types.Part(text=req.message)]
        )

        response_text = ""

        #run_async proper async generator, no thread spawning
        #this runs in fastapi existing event loop, no new thread created
        #run_async: first gemini calls search_restaurants, then tool call (qdrant results),
        #third gemini reads result and formulates response
        async for event in runner.run_async(
            user_id="user",
            session_id=session_id,
            new_message=content
        ):
            #only returns true for final text response event
            if event.is_final_response():
                #new adk structure: text is in event.content.parts
                if hasattr(event, "content") and event.content:#prevents attribute error if dif structure
                    for part in event.content.parts:
                        if hasattr(part, "text") and part.text:
                            response_text += part.text
                #fallback for older adk structure: event.response.parts
                elif hasattr(event, "response") and event.response:
                    if hasattr(event.response, "parts"):
                        for part in event.response.parts:
                            if hasattr(part, "text") and part.text:
                                response_text += part.text
                break

        return {
            "response": response_text,
            "session_id": req.session_id or session_id
        }

    except Exception as e:
        import traceback
        print(f"AGENT-B ERROR: {str(e)}", flush=True)
        print(traceback.format_exc(), flush=True)#prints error and stacks trace to docker logs, helps in debugging
        raise HTTPException(status_code=500, detail=str(e))
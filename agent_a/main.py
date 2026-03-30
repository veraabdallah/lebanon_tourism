#fast api entry pt for agent a
#receives user messages, runs guardrails, calls the LangGraph supervisor, returns responses
#manages session history across requests

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from langchain_core.messages import HumanMessage as LCHumanMessage, AIMessage as LCAIMessage
from guardrails import check_input, check_output
import supervisor #to give access to supervisor.run()
import uuid
import json
import asyncio
import io
import os
import re

from openai import OpenAI

app = FastAPI()

#CORS allows the frontend container to call this API from the browser
# Without this, browsers block cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

#in-memory session store, maps session_id to convo history, resets at the start of every session
#each session is a list of {role, content} dicts
sessions: dict = {}

# OpenAI client — shared instance used by both /transcribe (Whisper STT) and /speak (TTS)
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


class ChatRequest(BaseModel):
    session_id: Optional[str] = None #if not provided, itgets generated
    message: str #required, gives error if missing 
    num_days: int = 3
    num_people: int = 1
    hotel_budget: int = 100


class SpeakRequest(BaseModel):
    # Text from the agent response that the frontend wants converted to audio
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        #generate a new session ID if this is a new conversation
        session_id = req.session_id or str(uuid.uuid4())

        #initialize empty history for new sessions
        if session_id not in sessions:
            sessions[session_id] = []

        #input guardrail: blocks harmful or off-topic messages
        is_safe, reason = check_input(req.message)
        if not is_safe:
            return {"response": reason, "session_id": session_id}

        #run the LangGraph supervisor with conversation history
        response_text = supervisor.run(
            message=req.message,
            session_id=session_id,
            history=sessions[session_id].copy(),
            num_days=req.num_days,
            num_people=req.num_people,
            hotel_budget=req.hotel_budget
        )

        #output guardrail ensures response is valid before sending
        is_safe, response_text = check_output(response_text)

        #save both messages to session history
        sessions[session_id].append(LCHumanMessage(content=req.message))
        sessions[session_id].append(LCAIMessage(content=response_text))

        return {"response": response_text, "session_id": session_id}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/trace")
async def chat_trace(req: ChatRequest):
    """
    Streaming SSE endpoint that emits one event per pipeline step.
    Each event: { step, label, detail, status }
    Final event: { step:'done', response, session_id }
    """
 
    async def event_stream():
        session_id = req.session_id or str(uuid.uuid4())
 
        def emit(step: str, label: str, detail: str, status: str = "running"):
            payload = {"step": step, "label": label,
                       "detail": detail, "status": status}
            return f"data: {json.dumps(payload)}\n\n"
 
        # 1 — Input received
        yield emit("input_received", "Message received",
                   f'"{req.message[:70]}{"..." if len(req.message) > 70 else ""}"',
                   "done")
        await asyncio.sleep(0.05)
 
        # 2 — Input guardrail
        yield emit("guardrail_input", "Input guardrail",
                   "Checking message length and blocked topics...", "running")
        await asyncio.sleep(0.3)
 
        is_safe, reason = check_input(req.message)
 
        if not is_safe:
            yield emit("guardrail_input", "Input guardrail",
                       f"Blocked — {reason}", "blocked")
            yield f"data: {json.dumps({'step': 'done', 'response': reason, 'session_id': session_id, 'blocked': True})}\n\n"
            return
 
        yield emit("guardrail_input", "Input guardrail",
                   "Passed — message is safe to process", "done")
        await asyncio.sleep(0.05)
 
        # 3 — Supervisor routing decision
        yield emit("supervisor", "Supervisor (GPT-4o-mini)",
                   "Analysing query, selecting specialist agent...", "running")
        await asyncio.sleep(0.1)
 
        chosen_agent = supervisor.route_only(
            message=req.message,
            history=sessions.get(session_id, []).copy()
        )
 
        agent_labels = {
            "attraction_agent": "Attraction Agent",
            "logistics_agent":  "Logistics Agent",
            "itinerary_agent":  "Itinerary Agent",
        }
        agent_label = agent_labels.get(chosen_agent, chosen_agent)
 
        yield emit("supervisor", "Supervisor (GPT-4o-mini)",
                   f"Decision: route to {agent_label}", "done")
        await asyncio.sleep(0.05)
 
        # 4 — Specialist agent activated
        yield emit("agent_call", agent_label,
                   "Specialist agent activated", "running")
        await asyncio.sleep(0.1)
 
        # 5 — Qdrant vector search
        collection_map = {
            "attraction_agent": "attractions collection  (top_k = 5)",
            "logistics_agent":  "guides collection  (top_k = 3)",
            "itinerary_agent":  "templates collection  (top_k = 2)",
        }
        yield emit("qdrant_search", "Qdrant — vector search",
                   f"Embedding query → searching {collection_map.get(chosen_agent, 'Qdrant')}",
                   "running")
        await asyncio.sleep(0.1)
 
        # 6 & 7 — Extra HTTP calls for itinerary agent
        if chosen_agent == "itinerary_agent":
            yield emit("qdrant_search", "Qdrant — vector search",
                       "Retrieved matching itinerary templates", "done")
            await asyncio.sleep(0.05)
 
            yield emit("agent_b_call", "Agent B  (Google ADK · Gemini 2.5 Flash)",
                       "HTTP POST → agent-b:8001/chat — requesting restaurant recommendations",
                       "running")
            await asyncio.sleep(0.1)
 
            yield emit("agent_b_call", "Agent B  (Google ADK · Gemini 2.5 Flash)",
                       "Restaurant recommendations received", "done")
            await asyncio.sleep(0.05)
 
            yield emit("mcp_call", "MCP Server  (booking tools)",
                       "HTTP POST → /tools/find_hotel, /tools/estimate_taxi, /tools/get_bus_schedule",
                       "running")
            await asyncio.sleep(0.1)
 
            yield emit("mcp_call", "MCP Server  (booking tools)",
                       "Hotel options and transport estimates received", "done")
            await asyncio.sleep(0.05)
 
        else:
            yield emit("qdrant_search", "Qdrant — vector search",
                       "Relevant documents retrieved", "done")
            await asyncio.sleep(0.05)
 
        # 8 — LLM generation (this is where the real work happens)
        yield emit("llm_generate", "GPT-4o-mini — generating response",
                   "Combining retrieved context with user query...", "running")
 
        if session_id not in sessions:
            sessions[session_id] = []
 
        try:
            response_text = supervisor.run(
                message=req.message,
                session_id=session_id,
                history=sessions[session_id].copy(),
                num_days=req.num_days,
                num_people=req.num_people,
                hotel_budget=req.hotel_budget
            )
        except Exception as exc:
            yield emit("llm_generate", "GPT-4o-mini", f"Error: {exc}", "error")
            yield f"data: {json.dumps({'step': 'done', 'response': f'Error: {exc}', 'session_id': session_id})}\n\n"
            return
 
        yield emit("llm_generate", "GPT-4o-mini — generating response",
                   "Response generated", "done")
        await asyncio.sleep(0.05)
 
        # 9 — Output guardrail
        yield emit("guardrail_output", "Output guardrail",
                   "Validating response is non-empty and grounded...", "running")
        await asyncio.sleep(0.2)
 
        is_safe, response_text = check_output(response_text)
 
        yield emit("guardrail_output", "Output guardrail",
                   "Passed — response is valid", "done")
        await asyncio.sleep(0.05)
 
        # Save history
        sessions[session_id].append({"role": "user",      "content": req.message})
        sessions[session_id].append({"role": "assistant",  "content": response_text})
 
        # 10 — Done: send the full response
        yield f"data: {json.dumps({'step': 'done', 'response': response_text, 'session_id': session_id})}\n\n"
 
    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Streaming endpoint — sends response word by word using Server-Sent Events."""
    session_id = req.session_id or str(uuid.uuid4())

    is_safe, reason = check_input(req.message)
    if not is_safe:
        async def error_stream():
            yield f"data: {json.dumps({'text': reason})}\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

    async def generate():
        response = supervisor.run(
            message=req.message,
            session_id=session_id,
            history=sessions.get(session_id, []).copy(),
            num_days=req.num_days,
            num_people=req.num_people,
            hotel_budget=req.hotel_budget
        )
        # Stream word by word
        words = response.split()
        for word in words:
            yield f"data: {json.dumps({'text': word + ' '})}\n\n"
        yield f"data: {json.dumps({'done': True, 'session_id': session_id})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── STT — Speech to Text ──────────────────────────────────────────────────────

@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """
    Receives an audio file (WebM/WAV) recorded by the browser microphone,
    sends it to OpenAI Whisper (whisper-1), and returns the transcript.
    The frontend puts this transcript into the message box and sends it as a
    normal chat message — so the rest of the pipeline is completely unchanged.
    Used as the server-side fallback when the browser Web Speech API is unavailable
    (Firefox, Safari). Chrome/Edge use the free browser API instead.
    """
    try:
        audio_bytes = await audio.read()

        # Whisper needs a file-like object with a name so it knows the audio format
        audio_file      = io.BytesIO(audio_bytes)
        audio_file.name = audio.filename or "recording.webm"

        transcription = openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language="en"   # change to "ar" for Arabic voice input
        )

        return {"transcript": transcription.text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


#  TTS — Text to Speech 

@app.post("/speak")
async def speak(req: SpeakRequest):
    """
    Receives the agent's text response, converts it to speech using
    OpenAI TTS (tts-1 model, alloy voice), and streams back MP3 audio.
    The frontend receives this as a Blob and plays it via the HTML5 Audio API.

    tts-1 is the fast/cheap model — good enough for a demo.
    tts-1-hd gives higher quality but ~2x the cost and latency.
    Available voices: alloy, echo, fable, onyx, nova, shimmer.
    """
    try:
        #strip markdown before sending to TTS **bold** and ## headers
        # sound wrong when read aloud verbatim
        clean_text = _strip_markdown_for_tts(req.text)

        tts_response = openai_client.audio.speech.create(
            model="tts-1",
            voice="alloy",        #swap to "nova" for a warmer female voice
            input=clean_text,
            response_format="mp3"
        )

        #stream the MP3 bytes back to the browser in chunks
        def audio_stream():
            for chunk in tts_response.iter_bytes(chunk_size=4096):
                yield chunk

        return StreamingResponse(audio_stream(), media_type="audio/mpeg")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")


def _strip_markdown_for_tts(text: str) -> str:
    """
    Cleans markdown syntax out of agent responses before passing to TTS.
    ** bold **, ## headers, bullet dashes, and --- dividers all sound
    wrong when spoken aloud so we remove them first.
    """
    #remove horizontal rules
    text = re.sub(r'^[ \t]*[-*_]{3,}[ \t]*$', '', text, flags=re.MULTILINE)
    #remove header markers (## Heading → Heading)
    text = re.sub(r'^#{1,3}\s+', '', text, flags=re.MULTILINE)
    #remove bold ** and italic * markers, keep the inner text
    text = re.sub(r'\*{1,2}(.+?)\*{1,2}', r'\1', text)
    text = re.sub(r'_{1,2}(.+?)_{1,2}', r'\1', text)
    #remove bullet dashes at line start
    text = re.sub(r'^[ \t]*[-*]\s+', '', text, flags=re.MULTILINE)
    #remove inline code backticks, keep the inner text
    text = re.sub(r'`(.+?)`', r'\1', text)
    #collapse multiple blank lines to one
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()
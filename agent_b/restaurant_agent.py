#restaurant recommender agent configuration for google adk
#agent, runner, and session are created fresh per request in main.py to avoid ADK threading issues with InMemorySessionService

import os

# google adk reads GOOGLE_API_KEY from environment automatically
os.environ.setdefault("GOOGLE_API_KEY", os.environ.get("GOOGLE_API_KEY", ""))

#important note: the file originally contained the agentm runner, and InMemorySessionService
#i moved them to main to fix a threading bug:
#google adk's runner.run() i synchronous, it internally creates a thread to run the agent logic
#InMemorySessionService uses a non-thread-safe dict, stores sessions in dict, so when runner makes the thread, it cant see sessions created in main
#fix: used runner.run_async() that runs fastapi's existing event loop without making new threads
#to use run_async(), the runner, agent, and session service should be in the same asyn context
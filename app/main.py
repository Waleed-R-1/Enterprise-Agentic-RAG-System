from contextlib import asynccontextmanager
import logfire

import os
from dotenv import load_dotenv

load_dotenv()

logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from app.agents.graph import rag_agent
from app.diagnostics import log_backend_failure
from app.guardrails import guard, initialize_rails

from pydantic import BaseModel, Field, field_validator
from typing import Optional


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_rails()
    yield


app = FastAPI(title="Enterprose Agentic RAG API", lifespan=lifespan)


class QueryRequest(BaseModel):
    q: str = Field(min_length=1, max_length=10000)
    thread_id: Optional[str] = "default_user"

    @field_validator("q")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be blank")
        return value


@app.get("/")
def home():
    return {"message":"Enterprise LangGraph RAG API is live."}
@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid Image of the agent's workflow
    """
    try:
        png_bytes=rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes,media_type="image/png")
    except Exception as e:
        return {"error"f"Could not generate graph image {e}"} 



@app.post("/query")
def query(request:QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using POST request.
    """
    q=request.q    
    thread_id=request.thread_id

    try:
        blocked, guardrail_response = guard(q)
    except Exception as exc:
        upstream_status_code = log_backend_failure("input_guardrail", exc)
        status_code = 502 if upstream_status_code is not None else 500
        return JSONResponse(
            status_code=status_code,
            content={
                "question": q,
                "answer": "Input safety checks are temporarily unavailable. Please try again later.",
                "thought_process": [],
                "status": "error",
                "sources": [],
            },
        )

    if guardrail_response is not None:
        return JSONResponse(
            status_code=400 if blocked else 200,
            content={
                "question": q,
                "answer": guardrail_response,
                "thought_process": ["Input blocked by safety policy"] if blocked else [],
                "status": "blocked" if blocked else "handled",
                "sources": [],
            },
        )

    initial_state={
        "messages":[{"role":"user","content":q}],
        "current_query":q,
        "documents":[],
        "plan":["Start"],
        "status":"Initializing Graph ..."

    }  
    config={"configurable":{"thread_id":thread_id}} 
    try:
        final_output=rag_agent.invoke(initial_state,config=config)
        return{
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except Exception as exc:
        upstream_status_code = log_backend_failure("query", exc)
        status_code = 502 if upstream_status_code is not None else 500
        return JSONResponse(
            status_code=status_code,
            content={
                "question": q,
                "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
                "thought_process": ["Error encountered during execution."],
                "status": "error",
                "sources": []
            },
        )




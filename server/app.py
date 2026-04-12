"""
FastAPI server exposing the Email Triage OpenEnv environment via HTTP.

Endpoints:
  POST /reset          → start a new episode, return initial observation
  POST /step           → submit an action, return (observation, reward, done, info)
  GET  /state          → return current observation without stepping
  GET  /tasks          → list available tasks and their metadata
  GET  /health         → liveness probe
"""
from __future__ import annotations

import os
import sys

# Make sure project root is on the Python path when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from env.environment import EmailTriageEnv
from env.models import EmailTriageAction, EmailTriageObservation
from tasks.graders import TASK_REGISTRY, run_grader

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Email Triage — OpenEnv Environment",
    description=(
        "A real-world email triage environment for training and evaluating AI agents. "
        "Implements the OpenEnv spec: typed models, step/reset/state API."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global environment instance (one per server process; fine for single-agent evaluation)
_env: Optional[EmailTriageEnv] = None


# ---------------------------------------------------------------------------
# Request/response schemas
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_name: str = "classify_single"
    seed: int = 42


class StepRequest(BaseModel):
    action: EmailTriageAction


class StepResponse(BaseModel):
    observation: EmailTriageObservation
    reward: float
    done: bool
    info: Dict[str, Any]
    score: Optional[float] = None  # populated when done=True


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "name": "Email Triage OpenEnv",
        "version": "1.0.0",
        "description": "Real-world email triage environment for AI agents.",
        "endpoints": {
            "POST /reset": "Start a new episode",
            "POST /step": "Submit an action",
            "GET /state": "Get current observation",
            "GET /tasks": "List available tasks",
            "POST /grade": "Grade current episode",
            "GET /health": "Liveness probe",
        },
        "tasks": list(TASK_REGISTRY.keys()),
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "env": "email_triage_v1"}


@app.get("/tasks")
def list_tasks() -> Dict[str, Any]:
    """Return the task registry metadata."""
    return {
        name: {
            "description": v["description"],
            "difficulty": v["difficulty"],
            "max_steps": v["max_steps"],
        }
        for name, v in TASK_REGISTRY.items()
    }


@app.post("/reset")
def reset(request: ResetRequest = ResetRequest()) -> Dict[str, Any]:
    """
    Start a new episode.

    Returns the initial observation.
    """
    global _env
    task = request.task_name
    if task not in TASK_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown task '{task}'. Valid: {list(TASK_REGISTRY)}")
    _env = EmailTriageEnv(task_name=task, seed=request.seed)
    result = _env.reset()
    return {
        "observation": result.observation.model_dump(),
        "done": result.done,
    }


@app.post("/step")
def step(request: StepRequest) -> StepResponse:
    """
    Submit an action and advance the environment by one step.

    Returns the new observation, reward, done flag, and info dict.
    When done=True, also returns the final normalised score in [0, 1].
    """
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    try:
        result = _env.step(request.action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))

    score = None
    if result.done:
        score = run_grader(_env.task_name, _env)

    return StepResponse(
        observation=result.observation,
        reward=result.reward,
        done=result.done,
        info=result.info,
        score=score,
    )


@app.get("/state")
def state() -> Dict[str, Any]:
    """Return the current observation without advancing the episode."""
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    return {"observation": _env.state().model_dump()}


@app.post("/grade")
def grade() -> Dict[str, Any]:
    """
    Force-grade the current episode (useful for mid-episode evaluation).
    Returns the normalised score in [0, 1].
    """
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    score = run_grader(_env.task_name, _env)
    return {"score": score, "task_name": _env.task_name}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import uvicorn
    port = int(os.getenv("PORT", 7860))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port, reload=False)

if __name__ == "__main__":
    main()

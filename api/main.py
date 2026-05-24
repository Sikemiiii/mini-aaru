from __future__ import annotations
import os
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.schemas import SimulateReviewRequest, SimulateReviewResponse, RecommendRequest, RecommendResponse, UserPersona

simulator = None
recommender = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global simulator, recommender
    from src.agents.review_simulator import ReviewSimulatorAgent
    from src.agents.recommendation_agent import RecommendationAgent
    simulator = ReviewSimulatorAgent()
    recommender = RecommendationAgent()
    print("[BOOT] Both agents ready.")
    yield

app = FastAPI(title="Mini-Aaru: LLM User Modeling & Recommendation", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def root():
    return {"status": "ok", "task_a": "POST /simulate-review", "task_b": "POST /recommend"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/simulate-review", response_model=SimulateReviewResponse, tags=["Task A"])
def simulate_review(req: SimulateReviewRequest):
    if simulator is None:
        raise HTTPException(503, "Simulator not ready")
    try:
        return simulator.simulate(req)
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/recommend", response_model=RecommendResponse, tags=["Task B"])
def recommend(req: RecommendRequest):
    if recommender is None:
        raise HTTPException(503, "Recommender not ready")
    try:
        return recommender.recommend_from_request(req)
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/build-persona", response_model=UserPersona, tags=["Task A"])
def build_persona(body: dict):
    user_id = body.get("user_id")
    if not user_id:
        raise HTTPException(400, "user_id required")
    try:
        from src.persona.builder import PersonaBuilder
        builder = PersonaBuilder()
        return builder.build(user_id)
    except Exception as e:
        raise HTTPException(500, str(e))

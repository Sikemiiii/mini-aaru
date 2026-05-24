"""
review_simulator.py — Task A: Review Simulation Agent

Given a UserPersona + item details, calls Claude to simulate
the star rating and written review that this user would give.

This is mini-Aaru's core behavioural prediction engine.
"""
from __future__ import annotations

import os
import re

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from src.schemas import UserPersona, SimulateReviewRequest, SimulateReviewResponse
from src.persona.nigerian_context import build_full_context_block

# ─── AGENT ─────────────────────────────────────────────────────────────────

class ReviewSimulatorAgent:
    """
    Task A agent: persona + item → simulated rating + review text.

    Implements the Aaru approach:
      - The LLM *becomes* the user (not just describes them)
      - Nigerian context layer applied when persona.nigerian_context=True
      - Rating is extracted and validated as float
    """

    def __init__(self, model: str = "llama-3.3-70b-versatile", temperature: float = 0.7):
        self.llm = ChatGroq(
            model=model,
            temperature=temperature,
            max_tokens=1024,
            groq_api_key=os.environ["GROQ_API_KEY"],
        )

    def _build_system_prompt(self, persona: UserPersona) -> str:
        context_block = build_full_context_block(persona)

        return f"""You are simulating a real user's review. Your job is to BECOME this user — not describe them.

USER PROFILE:
{context_block}

OUTPUT FORMAT — respond with EXACTLY this structure, nothing else:
RATING: <number between 1.0 and 5.0, one decimal>
REVIEW: <the review text, written as this user would write it>
CONFIDENCE: <0.0 to 1.0 — how confident you are given available context>

Rules:
- Write the review in first person, as the user
- Match their vocab style exactly (formal / casual / pidgin-aware)
- The rating should reflect their rating style and the item quality relative to their taste
- Review length should match their typical review length
- Do NOT break character. Do NOT say "as an AI" or "simulating"
- If nigerian_context is true, make it sound authentically Nigerian"""

    def _build_user_prompt(self, req: SimulateReviewRequest) -> str:
        meta_text = ""
        if req.item_metadata:
            meta_items = [f"{k}: {v}" for k, v in req.item_metadata.items() if v]
            meta_text = "\nAdditional details: " + ", ".join(meta_items)

        return f"""Simulate this user's review for the following item:

ITEM NAME: {req.item_name}
CATEGORY: {req.item_category}
DESCRIPTION: {req.item_description}{meta_text}

Now write the rating and review as this user would."""

    def simulate(self, req: SimulateReviewRequest) -> SimulateReviewResponse:
        """Run the simulation and return a structured response."""
        system = self._build_system_prompt(req.persona)
        user = self._build_user_prompt(req)

        messages = [
            SystemMessage(content=system),
            HumanMessage(content=user),
        ]

        response = self.llm.invoke(messages)
        raw = response.content.strip()

        # Parse structured output
        rating, review_text, confidence, reasoning = self._parse_output(raw, req.persona)

        return SimulateReviewResponse(
            user_id=req.persona.user_id,
            item_id=req.item_id,
            predicted_rating=rating,
            review_text=review_text,
            confidence=confidence,
            reasoning=reasoning,
        )

    def _parse_output(
        self, raw: str, persona: UserPersona
    ) -> tuple[float, str, float, str]:
        """Extract rating, review text, and confidence from LLM output."""
        rating = persona.avg_rating   # fallback
        review_text = raw
        confidence = 0.5
        reasoning = None

        # RATING: line
        rating_match = re.search(r"RATING:\s*([\d.]+)", raw, re.IGNORECASE)
        if rating_match:
            try:
                rating = float(rating_match.group(1))
                rating = max(1.0, min(5.0, rating))
            except ValueError:
                pass

        # CONFIDENCE: line
        conf_match = re.search(r"CONFIDENCE:\s*([\d.]+)", raw, re.IGNORECASE)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                confidence = max(0.0, min(1.0, confidence))
            except ValueError:
                pass

        # REVIEW: section
        review_match = re.search(r"REVIEW:\s*(.*?)(?=CONFIDENCE:|$)", raw, re.IGNORECASE | re.DOTALL)
        if review_match:
            review_text = review_match.group(1).strip()

        return rating, review_text, confidence, reasoning

    def simulate_batch(
        self, requests: list[SimulateReviewRequest]
    ) -> list[SimulateReviewResponse]:
        """Simulate reviews for multiple request objects."""
        results = []
        for req in requests:
            try:
                results.append(self.simulate(req))
            except Exception as e:
                print(f"[SIMULATOR] Error for {req.user_id}/{req.item_id}: {e}")
        return results

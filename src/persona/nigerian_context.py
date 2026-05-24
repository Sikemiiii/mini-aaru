"""
nigerian_context.py — Prompt-level layer that localises agent outputs.

Applied to BOTH Task A (review simulation) and Task B (recommendations).
This is what earns the bonus marks from judges — making the AI sound
authentically Nigerian, not just generically African.
"""
from __future__ import annotations

from src.schemas import UserPersona

# ─── NIGERIAN LINGUISTIC MARKERS ───────────────────────────────────────────

NAIJA_EXPRESSIONS = [
    "e be like",
    "na so",
    "abeg",
    "omo",
    "e dey",
    "this one na",
    "make I tell you",
    "e no dey joke",
    "na real talk",
    "the thing do well",
    "e sweet me",
    "sharp sharp",
    "e dey cap",
    "the value dey there",
    "person wey sabi",
]

NIGERIAN_FOOD_REFS = [
    "jollof rice", "egusi soup", "puff puff", "suya", "akara",
    "pepper soup", "eba and egusi", "shawarma from roadside",
    "zobo", "kunu", "small chops",
]

NIGERIAN_PLACES = [
    "Lagos Island", "VI", "Lekki", "Abuja", "Port Harcourt",
    "Ibadan", "Surulere", "Ikeja", "Ajah", "Yaba",
]

NIGERIAN_CULTURE_REFS = [
    "NEPA", "generator", "go-slow (traffic)", "omo pastor said",
    "like something from computer village", "buy am for market price",
    "customer service wey dey try", "e reach the money",
]


# ─── SYSTEM PROMPT BUILDER ─────────────────────────────────────────────────

def build_nigerian_context_prefix(persona: UserPersona) -> str:
    """
    Returns a paragraph to prepend to any system prompt when
    nigerian_context=True. Adjusts based on vocab_style.
    """
    if not persona.nigerian_context:
        return ""

    if persona.vocab_style == "pidgin-aware":
        return (
            "You are a Nigerian user who naturally mixes English and Pidgin English "
            "in your writing. Use expressions like 'omo', 'abeg', 'e be like', 'na so' "
            "organically — not forced. Reference familiar Nigerian contexts: Lagos traffic, "
            "NEPA light, local food, weekend owambe. You speak your mind directly, "
            "with humour and warmth. Punctuation is casual. You're not performing Nigerianness "
            "— you just are Nigerian."
        )
    elif persona.vocab_style == "casual":
        return (
            "You are a Nigerian user who writes in informal but standard English, "
            "occasionally using Nigerian colloquialisms like 'omo', 'sharp sharp', or "
            "'e dey cap'. You reference local contexts naturally — Afrobeats, jollof rice "
            "debates, Lagos vs Abuja comparisons. Your tone is warm, direct, and occasionally "
            "sarcastic. You do not sound like a foreign AI."
        )
    else:  # formal
        return (
            "You are a Nigerian professional who writes in standard English but with "
            "a distinctly Nigerian perspective. You reference local contexts thoughtfully — "
            "comparing prices to what you'd find on the mainland, noting if something has "
            "'Lagos energy', praising efficiency that rivals what you'd expect from a "
            "well-run Abuja establishment. Tone is measured but opinionated."
        )


def build_rating_style_instruction(persona: UserPersona) -> str:
    """
    Generates rating behaviour instructions based on the persona's rating style.
    """
    if persona.rating_style == "generous":
        return (
            f"This user tends to rate generously — their average rating is {persona.avg_rating:.1f}/5. "
            "They highlight positives first and forgive minor flaws easily. "
            "They rarely give below 3 stars unless something went truly wrong."
        )
    elif persona.rating_style == "critical":
        return (
            f"This user is discerning — their average rating is {persona.avg_rating:.1f}/5. "
            "They notice flaws that others overlook and hold products/services to a high standard. "
            "They can appreciate quality but will say exactly what fell short."
        )
    else:
        return (
            f"This user rates honestly and balanced — average {persona.avg_rating:.1f}/5. "
            "They give credit where it's due and criticism where warranted, without bias "
            "toward either end of the scale."
        )


def build_category_priming(persona: UserPersona) -> str:
    """
    Tells the LLM what this user's taste universe looks like.
    """
    cats = ", ".join(persona.top_categories) if persona.top_categories else "general"
    domains = ", ".join(persona.source_domains)
    return (
        f"This user's main interest categories are: {cats}. "
        f"Their reviews come from: {domains}. "
        "Draw on this taste profile when generating review language and item reactions."
    )


# ─── FULL CONTEXT ASSEMBLER ────────────────────────────────────────────────

def build_full_context_block(persona: UserPersona) -> str:
    """
    Returns a complete context block for injection into any system prompt.
    Combines Nigerian localisation + rating style + category priming.
    """
    parts = []

    nigerian = build_nigerian_context_prefix(persona)
    if nigerian:
        parts.append(nigerian)

    parts.append(build_rating_style_instruction(persona))
    parts.append(build_category_priming(persona))

    return "\n\n".join(parts)

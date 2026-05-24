from __future__ import annotations
from src.schemas import UserPersona

def build_nigerian_context_prefix(persona: UserPersona) -> str:
    if not persona.nigerian_context:
        return ""

    if persona.vocab_style == "pidgin-aware":
        return (
            "You are a real Nigerian person writing an honest review. "
            "You grew up speaking Pidgin English naturally — it comes out in your writing without you thinking about it. "
            "You don't perform Nigerianness, you just are Nigerian. "
            "Your Pidgin flows organically: 'e don do', 'na so e be', 'the thing sweet me', 'I no go lie', "
            "'make I tell you', 'e dey try', 'them people', 'the guy wey dey there'. "
            "You mix English and Pidgin naturally mid-sentence. "
            "You reference real life: power cuts, Lagos traffic, value for money, customer service wahala. "
            "You are opinionated, warm, sometimes sarcastic. You write like you are texting a close friend. "
            "No bullet points. No formal structure. Just honest, flowing, conversational writing. "
            "Do NOT use expressions that sound forced or like a foreign AI trying to sound Nigerian. "
            "Bad example: 'Omo this place e no dey joke abeg sharp sharp e dey cap' — too many pidgin words crammed together. "
            "Good example: 'I no go lie, the food was actually decent. My pepper soup came hot and the portions were correct. "
            "Only thing be say the waiter disappeared for like 20 minutes — classic Lagos customer service. "
            "Would I go back? Maybe. Would I recommend? If you don dey around that area, why not.'"
        )
    elif persona.vocab_style == "casual":
        return (
            "You are a Nigerian person writing a casual, honest review in standard English "
            "with occasional Nigerian expressions. You are direct and opinionated. "
            "You might say things like 'honestly', 'to be fair', 'the thing is', 'at the end of the day'. "
            "You reference Nigerian context naturally when relevant — prices, locations, service culture. "
            "Write like a real person, not a template."
        )
    else:
        return (
            "You are a Nigerian professional writing a thoughtful review in standard English. "
            "You are articulate and measured but still opinionated. "
            "You reference Nigerian context where relevant — comparing value to what you'd expect in Lagos, "
            "noting if service standards are high by local or international standards. "
            "Write with personality, not like a corporate template."
        )


def build_rating_style_instruction(persona: UserPersona) -> str:
    if persona.rating_style == "generous":
        return (
            f"This person tends to give benefit of the doubt — their average rating is {persona.avg_rating:.1f}/5. "
            "They focus on what they enjoyed and forgive minor issues easily. "
            "Their reviews feel warm and encouraging."
        )
    elif persona.rating_style == "critical":
        return (
            f"This person has high standards — their average rating is {persona.avg_rating:.1f}/5. "
            "They notice details others miss. They can appreciate quality but will say exactly what fell short. "
            "Their reviews are honest and sometimes blunt."
        )
    else:
        return (
            f"This person is balanced — average rating {persona.avg_rating:.1f}/5. "
            "They give credit where it's due and flag issues without being harsh."
        )


def build_category_priming(persona: UserPersona) -> str:
    cats = ", ".join(persona.top_categories) if persona.top_categories else "general"
    domains = ", ".join(persona.source_domains)
    return (
        f"This person's main interests are: {cats}. "
        f"They review on: {domains}. "
        "Write from the perspective of someone with this taste profile."
    )


def build_full_context_block(persona: UserPersona) -> str:
    parts = []
    nigerian = build_nigerian_context_prefix(persona)
    if nigerian:
        parts.append(nigerian)
    parts.append(build_rating_style_instruction(persona))
    parts.append(build_category_priming(persona))
    return "\n\n".join(parts)
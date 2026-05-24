from __future__ import annotations
import json, os, re
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from src.schemas import RecommendRequest, RecommendResponse, RecommendationItem
from src.persona.nigerian_context import build_full_context_block

ITEMS = [
    {"item_id":"yelp_001","name":"Nkoyo Restaurant","description":"Upscale Nigerian cuisine, jollof rice.","category":"food","domain":"yelp"},
    {"item_id":"yelp_002","name":"Yellow Chilli","description":"Nigerian restaurant, suya, pepper soup.","category":"food","domain":"yelp"},
    {"item_id":"yelp_003","name":"Mama Cass","description":"Lagos canteen, eba, egusi, affordable.","category":"food","domain":"yelp"},
    {"item_id":"yelp_004","name":"Cafe Neo","description":"Lagos coffee chain, wifi.","category":"cafe","domain":"yelp"},
    {"item_id":"gr_001","name":"Half of a Yellow Sun","description":"Chimamanda Adichie novel.","category":"fiction","domain":"goodreads"},
    {"item_id":"gr_002","name":"Things Fall Apart","description":"Chinua Achebe classic.","category":"fiction","domain":"goodreads"},
    {"item_id":"gr_003","name":"Atomic Habits","description":"James Clear, productivity.","category":"self-help","domain":"goodreads"},
    {"item_id":"amz_001","name":"Anker Power Bank","description":"Portable charger, Lagos power outages.","category":"electronics","domain":"amazon"},
    {"item_id":"amz_002","name":"Tecno SPARK 20","description":"Popular Android phone Nigeria.","category":"phones","domain":"amazon"},
]

class RecommendationAgent:
    def __init__(self, model="llama-3.3-70b-versatile", temperature=0.4):
        self.llm = ChatGroq(model=model, temperature=temperature, max_tokens=1024, groq_api_key=os.environ["GROQ_API_KEY"])

    def recommend(self, persona, context=None, num_recommendations=10):
        context_block = build_full_context_block(persona)
        lines = []
        for i, c in enumerate(ITEMS):
            lines.append(str(i+1) + ". [" + c["domain"] + "] " + c["name"] + " (ID:" + c["item_id"] + ") - " + c["description"])
        candidates = "\n".join(lines)
        system = "You are a recommendation engine for a Nigerian user. Rank items. Output ONLY a JSON array: [{\"item_id\":\"id\",\"score\":0.9,\"reason\":\"why\"}]"
        user_msg = "Rank for " + persona.user_id + ":\n" + candidates + "\nReturn top " + str(num_recommendations) + " as JSON array."
        messages = [SystemMessage(content=system), HumanMessage(content=user_msg)]
        response = self.llm.invoke(messages)
        raw = response.content.strip()
        raw = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
        try:
            ranked = json.loads(raw)
        except:
            ranked = [{"item_id":i["item_id"],"score":0.5,"reason":"Recommended"} for i in ITEMS]
        name_map = {i["item_id"]:i["name"] for i in ITEMS}
        recs = [RecommendationItem(item_id=r["item_id"],item_name=name_map.get(r["item_id"],r["item_id"]),score=float(r.get("score",0.5)),reason=r.get("reason","")) for r in ranked[:num_recommendations]]
        return RecommendResponse(user_id=persona.user_id, recommendations=recs, reasoning_trace="Done")

    def recommend_from_request(self, req):
        return self.recommend(persona=req.persona, context=req.context, num_recommendations=req.num_recommendations)
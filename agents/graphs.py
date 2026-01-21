from __future__ import annotations
import os, json, math
from typing import Dict, Any, List, TypedDict, Optional, Tuple
from langgraph.graph import StateGraph, END

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from common.config import MUNICIPIOS
from tools.weather import owm_forecast, summarize_0_24

# ---------- Utilidades comunes ----------
def compute_risk(rain_mm: float, max3h_mm: float, w_acc: float, w_max3h: float, threshold: float) -> Tuple[float, float, str]:
    risk_score = w_acc * rain_mm + w_max3h * max3h_mm
    prob = min(1.0, risk_score / threshold) if threshold > 0 else 0.0
    if prob >= 0.7:
        level = "Alta"
    elif prob >= 0.4:
        level = "Media"
    else:
        level = "Baja"
    return risk_score, prob, level

def extract_json(text: str) -> Optional[dict]:
    # Intenta parsear el primer bloque JSON
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end+1])
    except Exception:
        pass
    return None

# ---------- Rank Graph ----------
class RankState(TypedDict):
    places: List[str]
    coords: Dict[str, tuple]
    metrics: Dict[str, Dict[str, float]]
    w_acc: float
    w_max3h: float
    threshold: float
    ranking: List[Dict[str, Any]]
    explanation: str

def initial_rank_state(places: List[str] | None, w_acc: float, w_max3h: float, threshold: float) -> RankState:
    if not places:
        places = list(MUNICIPIOS.keys())
    return {
        "places": places,
        "coords": {},
        "metrics": {},
        "w_acc": w_acc,
        "w_max3h": w_max3h,
        "threshold": threshold,
        "ranking": [],
        "explanation": ""
    }

def rank_resolve(state: RankState) -> RankState:
    coords = {}
    for p in state["places"]:
        if p not in MUNICIPIOS:
            raise ValueError(f"{p} no está en MUNICIPIOS")
        coords[p] = MUNICIPIOS[p]
    state["coords"] = coords
    return state

def rank_fetch_summarize(state: RankState) -> RankState:
    metrics = {}
    for p, (lat, lon) in state["coords"].items():
        fc = owm_forecast(lat, lon)
        m = summarize_0_24(fc)
        metrics[p] = {"rain_0_24_mm": m["rain_0_24_mm"], "max_3h_mm": m["max_3h_mm"]}
    state["metrics"] = metrics
    return state

def rank_llm(state: RankState) -> RankState:

    model = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    temperature=0.2,
    transport="rest",                    # evita usar gRPC y quita warnings
    convert_system_message_to_human=True # Gemini no usa 'system' nativo
)
    sys = SystemMessage(content=(
        "Eres un analista de riesgos hidrometeorológicos. "
        "Sigue EXACTAMENTE la fórmula y produce JSON válido."
    ))
    user_payload = {
        "weights": {"w_acc": state["w_acc"], "w_max3h": state["w_max3h"], "threshold": state["threshold"]},
        "metrics": state["metrics"],
        "instructions": {
            "formula": "risk_score = w_acc * rain_0_24_mm + w_max3h * max_3h_mm; prob_rain = min(1.0, risk_score / threshold)",
            "levels": {"Alta": "prob_rain >= 0.7", "Media": "0.4 <= prob_rain < 0.7", "Baja": "prob_rain < 0.4"},
            "output": {
                "ranking": [{"place": "str", "rain_0_24_mm": "float", "max_3h_mm": "float", "risk_score": "float", "prob_rain": "float", "nivel": "Alta|Media|Baja"}],
                "explanation": "str breve en español"
            },
            "constraints": [
                "NO inventes métricas. Usa exactamente las provistas.",
                "Ordena ranking por prob_rain descendente.",
                "Devuelve SOLO un objeto JSON con campos 'ranking' y 'explanation', sin texto adicional."
            ]
        }
    }
    user = HumanMessage(content=json.dumps(user_payload, ensure_ascii=False))
    resp = model.invoke([sys, user])
    data = extract_json(resp.content or "")
    ranking: List[Dict[str, Any]] = []
    explanation = ""
    if data and "ranking" in data:
        ranking = data["ranking"]
        explanation = data.get("explanation", "")
    else:
        # Fallback determinístico si el LLM no siguió instrucciones
        for p, m in state["metrics"].items():
            rs, pr, lvl = compute_risk(m["rain_0_24_mm"], m["max_3h_mm"], state["w_acc"], state["w_max3h"], state["threshold"])
            ranking.append({"place": p, **m, "risk_score": round(rs,2), "prob_rain": round(pr,3), "nivel": lvl})
        ranking.sort(key=lambda x: x["prob_rain"], reverse=True)
        explanation = "Ranking calculado localmente por fallback (LLM no devolvió JSON válido)."

    # Validación numérica: si difiere >5%, recalculamos
    validated = []
    for item in ranking:
        p = item["place"]
        m = state["metrics"][p]
        rs, pr, lvl = compute_risk(m["rain_0_24_mm"], m["max_3h_mm"], state["w_acc"], state["w_max3h"], state["threshold"])
        if abs(item.get("prob_rain", pr) - pr) > 0.05:
            item["risk_score"] = round(rs, 2)
            item["prob_rain"] = round(pr, 3)
            item["nivel"] = lvl
        validated.append(item)
    validated.sort(key=lambda x: x["prob_rain"], reverse=True)
    state["ranking"] = validated
    state["explanation"] = explanation
    return state

def build_rank_graph():
    g = StateGraph(RankState)
    g.add_node("Resolve", rank_resolve)
    g.add_node("Fetch", rank_fetch_summarize)
    g.add_node("LLM", rank_llm)
    g.set_entry_point("Resolve")
    g.add_edge("Resolve", "Fetch")
    g.add_edge("Fetch", "LLM")
    g.add_edge("LLM", END)
    return g.compile()

def run_rank(places: List[str] | None, w_acc: float, w_max3h: float, threshold: float) -> RankState:
    graph = build_rank_graph()
    return graph.invoke(initial_rank_state(places, w_acc, w_max3h, threshold))

# ---------- Weather Graph ----------
class WeatherState(TypedDict):
    place: str
    lat: float
    lon: float
    metrics: Dict[str, float]
    summary: str

def initial_weather_state(place: str) -> WeatherState:
    if place not in MUNICIPIOS:
        raise ValueError(f"{place} no está en MUNICIPIOS")
    lat, lon = MUNICIPIOS[place]
    return {"place": place, "lat": lat, "lon": lon, "metrics": {}, "summary": ""}

def weather_fetch(state: WeatherState) -> WeatherState:
    fc = owm_forecast(state["lat"], state["lon"])
    m = summarize_0_24(fc)
    state["metrics"] = m
    return state

def weather_llm(state: WeatherState) -> WeatherState:
    model = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    temperature=0.2,
    transport="rest",                    # evita usar gRPC y quita warnings
    convert_system_message_to_human=True # Gemini no usa 'system' nativo
)
    sys = SystemMessage(content="Eres un meteorólogo que explica el clima de forma breve y clara (español).")
    payload = {
        "place": state["place"],
        "metrics_0_24": state["metrics"],
        "ask": "Resume en 4-6 líneas el clima esperado en las próximas 24h para la alcaldía."
    }
    user = HumanMessage(content=json.dumps(payload, ensure_ascii=False))
    resp = model.invoke([sys, user])
    state["summary"] = resp.content or ""
    return state

def build_weather_graph():
    g = StateGraph(WeatherState)
    g.add_node("Fetch", weather_fetch)
    g.add_node("LLM", weather_llm)
    g.set_entry_point("Fetch")
    g.add_edge("Fetch", "LLM")
    g.add_edge("LLM", END)
    return g.compile()

def run_weather(place: str) -> WeatherState:
    graph = build_weather_graph()
    return graph.invoke(initial_weather_state(place))

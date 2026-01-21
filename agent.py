# agent.py
from __future__ import annotations
import os, re, sys
from typing import List, Optional
from dotenv import load_dotenv

# Grafo (usa Gemini + OWM por debajo)
from agents.graphs import run_rank, run_weather
from common.config import MUNICIPIOS

load_dotenv()

def _need_keys():
    miss = []
    if not os.getenv("OPENWEATHER_API_KEY"):
        miss.append("OPENWEATHER_API_KEY")
    if not os.getenv("GOOGLE_API_KEY"):
        miss.append("GOOGLE_API_KEY (Gemini)")
    return miss

# -------------------- Router ligero por texto --------------------
PLACES_LOWER = {p.lower(): p for p in MUNICIPIOS.keys()}

def _extract_places(text: str) -> List[str]:
    """Encuentra nombres de alcaldías por coincidencia flexible."""
    t = text.lower()
    found = []
    for k, orig in PLACES_LOWER.items():
        if k in t:
            found.append(orig)
    return list(dict.fromkeys(found))  # sin duplicados, preserva orden

def _extract_number(text: str, pattern: str, default: Optional[float]=None):
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return default
    try:
        return float(m.group(1).replace(",", "."))
    except Exception:
        return default

def route(text: str):
    """
    Devuelve un intent y parámetros:
    - weather: {place}
    - rank: {places?, top?, w_acc?, w_max3h?, threshold?}
    """
    t = text.strip()
    low = t.lower()

    # Comandos directos
    if low in ("salir", "exit", "quit"):
        return {"intent": "exit"}
    if low in ("ayuda", "help", "?"):
        return {"intent": "help"}

    # Si parece consulta de clima en X
    if any(w in low for w in ["clima", "tiempo", "pronóstico", "pronostico", "va a llover", "lloverá", "llovera"]):
        places = _extract_places(low)
        if places:
            return {"intent": "weather", "place": places[0]}

    # Si menciona ranking / probabilidad de lluvia entre alcaldías
    if any(w in low for w in ["ranking", "probabilidad", "alcaldías", "alcaldias", "comparar", "riesgo"]):
        places = _extract_places(low) or None
        top = _extract_number(low, r"top\s*(\d+)", None)
        w_acc = _extract_number(low, r"w[_\s]*acc\s*=?\s*([0-9]+(?:[.,][0-9]+)?)", None)
        w_max3h = _extract_number(low, r"w[_\s]*max3h\s*=?\s*([0-9]+(?:[.,][0-9]+)?)", None)
        threshold = _extract_number(low, r"(?:umbral|threshold)\s*=?\s*([0-9]+(?:[.,][0-9]+)?)", None)
        return {"intent": "rank", "places": places, "top": int(top) if top is not None else None,
                "w_acc": w_acc, "w_max3h": w_max3h, "threshold": threshold}

    # Si solo pregunta por una alcaldía detectada → clima
    places = _extract_places(low)
    if len(places) == 1:
        return {"intent": "weather", "place": places[0]}

    # Por defecto, da ranking top 5
    return {"intent": "rank", "places": places or None, "top": 5}

# -------------------- I/O helpers --------------------
def print_help():
    print("""
Comandos de ejemplo (escribe en lenguaje natural):

  • "ranking"                    → ranking de probabilidad de lluvia (top 5)
  • "ranking top 10"             → top-N
  • "ranking Coyoacán e Iztapalapa"
  • "ranking con w_acc=0.6 w_max3h=0.4 umbral=50"
  • "clima en Iztapalapa"
  • "¿va a llover en Benito Juárez?"
  • "salir"                      → termina

Notas:
- La IA (Gemini) genera los resúmenes/explicaciones.
- Los datos vienen de OpenWeather (0–24 h).
    """.strip())

def fmt_pct(x: float) -> str:
    try:
        return f"{int(round(x*100, 0))}%"
    except Exception:
        return "-"

def main():
    miss = _need_keys()
    if miss:
        print("❌ Faltan variables en .env:", ", ".join(miss))
        print("   Ejemplo:\n   OPENWEATHER_API_KEY=...\n   GOOGLE_API_KEY=...\n")
        sys.exit(1)

    print("🤖 Agente de consola (Gemini + LangGraph). Escribe 'ayuda' o 'salir'.\n")

    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego 👋")
            break
        if not q:
            continue

        intent_data = route(q)
        intent = intent_data.get("intent")

        if intent == "exit":
            print("Hasta luego 👋")
            break
        if intent == "help":
            print_help()
            continue

        try:
            if intent == "weather":
                place = intent_data.get("place")
                if not place:
                    print("⚠️ Especifica una alcaldía (p. ej. 'clima en Iztapalapa').")
                    continue
                state = run_weather(place)
                m = state["metrics"]
                print(f"\n📍 {state['place']}")
                print(state["summary"] or "(sin resumen de IA)")
                print(f"• Lluvia 0–24: {m.get('rain_0_24_mm','-')} mm | Máx 3h: {m.get('max_3h_mm','-')} mm | "
                      f"Temp: {m.get('temp_c','-')} °C | Desc: {m.get('desc','-')} | POP: {m.get('pop','-')}\n")

            elif intent == "rank":
                places = intent_data.get("places")
                top = intent_data.get("top")
                w_acc = intent_data.get("w_acc") if intent_data.get("w_acc") is not None else 0.6
                w_max3h = intent_data.get("w_max3h") if intent_data.get("w_max3h") is not None else 0.4
                threshold = intent_data.get("threshold") if intent_data.get("threshold") is not None else 50.0

                state = run_rank(places, float(w_acc), float(w_max3h), float(threshold))
                print("\n" + (state["explanation"] or "(sin explicación de IA)"))
                ranking = state["ranking"]
                if top and top > 0:
                    ranking = ranking[:int(top)]
                for i, r in enumerate(ranking, 1):
                    print(f"{i:>2}. {r['place']:22s} — Prob: {fmt_pct(r['prob_rain'])} ({r['nivel']}) | "
                          f"Lluvia 0–24: {r['rain_0_24_mm']:>5} mm | Máx 3h: {r['max_3h_mm']:>5} mm")
                print()
            else:
                print("🤷 No entendí tu intención. Escribe 'ayuda' para ver ejemplos.")

        except ValueError as e:
            print(f"⚠️ {e}\n")
        except Exception as e:
            print(f"💥 Error inesperado: {e}\n")

if __name__ == "__main__":
    main()

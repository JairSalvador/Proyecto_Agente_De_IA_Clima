from __future__ import annotations
import os, json
from typing import List
from dotenv import load_dotenv
from flask import Flask, request, jsonify

load_dotenv()
assert os.getenv("OPENWEATHER_API_KEY"), "Falta OPENWEATHER_API_KEY"
assert os.getenv("GOOGLE_API_KEY"), "Falta GOOGLE_API_KEY (Gemini)"

from agents.graphs import run_rank, run_weather

app = Flask(__name__)

@app.get("/rank")
def rank():
    places_csv = request.args.get("places")
    places: List[str] | None = [p.strip() for p in places_csv.split(",")] if places_csv else None
    w_acc = float(request.args.get("w_acc", 0.6))
    w_max3h = float(request.args.get("w_max3h", 0.4))
    threshold = float(request.args.get("threshold", 50.0))
    top = int(request.args.get("top", 0))  # 0 = todos

    try:
        state = run_rank(places, w_acc, w_max3h, threshold)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    ranking = state["ranking"]
    if top and top > 0:
        ranking = ranking[:top]
    return jsonify({
        "weights": {"w_acc": w_acc, "w_max3h": w_max3h, "threshold": threshold},
        "ranking": ranking,
        "explanation": state["explanation"]
    })

@app.get("/weather")
def weather():
    place = request.args.get("place")
    if not place:
        return jsonify({"error": "Parámetro requerido: place"}), 400
    try:
        state = run_weather(place)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    return jsonify({
        "place": state["place"],
        "metrics_0_24": state["metrics"],
        "summary": state["summary"]
    })

@app.get("/")
def home():
    return jsonify(ok=True, endpoints=[
        "/rank?places=...&top=5&w_acc=0.6&w_max3h=0.4&threshold=50",
        "/weather?place=Iztapalapa"
    ])

if __name__ == "__main__":
    app.run(debug=True, port=5000)

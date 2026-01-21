import os, requests
from typing import Dict, Any
from dotenv import load_dotenv

load_dotenv()
OWM_KEY = os.getenv("OPENWEATHER_API_KEY")

def owm_forecast(lat: float, lon: float) -> Dict[str, Any]:
    assert OWM_KEY, "Falta OPENWEATHER_API_KEY"
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {"lat": lat, "lon": lon, "appid": OWM_KEY, "units": "metric"}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()

def summarize_0_24(forecast: Dict[str, Any]) -> Dict[str, float]:
    items = forecast.get("list", [])[:8]
    rains = [ (e.get("rain", {}) or {}).get("3h", 0.0) or 0.0 for e in items ]
    rain_0_24 = float(round(sum(rains), 2))
    max3h = float(round(max(rains) if rains else 0.0, 2))
    t0 = items[0] if items else {}
    main = t0.get("main", {}) if t0 else {}
    weather = (t0.get("weather") or [{}])[0] if t0 else {}
    temp_c = main.get("temp")
    desc = weather.get("description", "")
    pop = t0.get("pop", None)
    return {"rain_0_24_mm": rain_0_24, "max_3h_mm": max3h, "temp_c": temp_c, "desc": desc, "pop": pop}

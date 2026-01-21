# Gemini + LangGraph + OpenWeather (CDMX)

Proyecto de ejemplo que **usa LangGraph/LangChain** y **Gemini (free tier)** para:
- Consultar OpenWeatherMap (forecast 5 días / 3 h)
- Resumir métricas y pedirle a la IA un **ranking de alcaldías** por probabilidad de lluvia
- Pedir el **clima** 0–24h para una alcaldía específica

## Requisitos

```bash
pip install -r requirements.txt
```

Variables de entorno (`.env`):
```
OPENWEATHER_API_KEY=tu_key_de_owm
GOOGLE_API_KEY=tu_key_de_gemini   # https://aistudio.google.com/app/apikey
```

## Correr

```bash
python app.py
# Ranking (todas las alcaldías)
http://127.0.0.1:5000/rank

# Ranking (top 5) con pesos/umbral custom
http://127.0.0.1:5000/rank?top=5&w_acc=0.6&w_max3h=0.4&threshold=50

# Subconjunto de alcaldías (csv)
http://127.0.0.1:5000/rank?places=Coyoacán,Iztapalapa,Benito%20Juárez

# Clima de una alcaldía
http://127.0.0.1:5000/weather?place=Iztapalapa
```

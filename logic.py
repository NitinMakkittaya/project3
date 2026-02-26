import requests
import folium
import pandas as pd
import joblib
import time
from functools import lru_cache
from datetime import datetime, timedelta

try:
    pipeline = joblib.load('model_pipeline.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
except:
    pipeline = None
    label_encoder = None

@lru_cache(maxsize=32)
def _fetch_weather_cached(lat, lon, cache_buster):
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {"latitude": lat, "longitude": lon, "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m", "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum", "timezone": "auto"}
        res = requests.get(url, params=params, timeout=5).json()
        curr, daily = res.get('current', {}), res.get('daily', {})
        return {
            "temperature": curr.get("temperature_2m", 0), "humidity": curr.get("relative_humidity_2m", 0),
            "precipitation": curr.get("precipitation", 0), "wind_speed": curr.get("wind_speed_10m", 0),
            "daily_max": daily.get("temperature_2m_max", [0])[0] if daily else 0,
            "daily_min": daily.get("temperature_2m_min", [0])[0] if daily else 0,
            "daily_rain": daily.get("precipitation_sum", [0])[0] if daily else 0
        }
    except: return None

def fetch_weather(lat, lon):
    return _fetch_weather_cached(lat, lon, int(time.time() / 900))

def predict_risk_ml(weather, site_info):
    if pipeline is None or weather is None: return "Unknown", "#95a5a6"
    input_data = pd.DataFrame([{'temperature': weather['temperature'], 'humidity': weather['humidity'], 'rainfall': weather['precipitation'], 'soil_type': site_info['soil_type'], 'elevation': site_info['elevation']}])
    try:
        prediction_idx = pipeline.predict(input_data)[0]
        risk_label = label_encoder.inverse_transform([prediction_idx])[0]
        colors_map = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60"}
        return risk_label, colors_map.get(risk_label, "#95a5a6")
    except: return "Error", "#95a5a6"

def create_map(site_data_list):
    m = folium.Map(location=[20.5937, 78.9629], zoom_start=5, tiles="cartodb positron")
    for site in site_data_list:
        html = f"<div style='font-family: Arial; min-width: 150px;'><b>{site['name']}</b><hr style='margin:5px 0;'/>Risk Level: <b style='color:{site['color']}'>{site['risk']}</b><br>Temp: {site['weather']['temperature']}°C</div>"
        folium.CircleMarker(location=[site['lat'], site['lon']], radius=9, color=site['color'], fill=True, fill_color=site['color'], popup=html).add_to(m)
    return m._repr_html_()

def get_historical_baseline(lat, lon):
    date_last_year = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={date_last_year}&end_date={date_last_year}&daily=temperature_2m_max"
    try: return requests.get(url).json()['daily']['temperature_2m_max'][0]
    except: return None

# =====================================================================
# NEW: MATHEMATICAL PHYSICS ENGINE (Added below your existing code)
# =====================================================================

# --- PHYSICAL PROPERTIES DICTIONARY ---
# E: Young's Modulus (MPa), alpha: Thermal Expansion Coeff (1/°C), 
# strength: Compressive Strength (MPa), porosity: Void ratio, erosion_k: Material loss factor
MATERIAL_PHYSICS = {
    'stone_soft': {'alpha': 10e-6, 'E': 15000, 'strength': 30,  'porosity': 0.15, 'erosion_k': 0.05},  # Sandstone / Limestone
    'stone_hard': {'alpha': 8e-6,  'E': 50000, 'strength': 150, 'porosity': 0.01, 'erosion_k': 0.005}, # Granite / Basalt
    'adobe':      {'alpha': 15e-6, 'E': 300,   'strength': 2,   'porosity': 0.30, 'erosion_k': 0.5},   # Mudbrick
    'wood':       {'alpha': 30e-6, 'E': 10000, 'strength': 40,  'porosity': 0.40, 'erosion_k': 0.1}    # Timber
}

def calculate_heritage_risk(weather, material_type):
    """Mathematical Physics Engine for Material Degradation"""
    props = MATERIAL_PHYSICS.get(material_type, MATERIAL_PHYSICS['stone_soft'])
    
    t_max, t_min, rain_sum = weather['daily_max'], weather['daily_min'], weather['daily_rain']
    delta_t = t_max - t_min

    # 1. Thermal Stress Modeling (Hooke's Law for Thermal Expansion)
    # Formula: Stress (MPa) = Young's Modulus * Thermal Expansion Coefficient * Delta_T
    thermal_stress_mpa = props['E'] * props['alpha'] * delta_t
    
    # Material generally fractures when tensile stress exceeds ~10% of compressive strength
    tensile_limit = props['strength'] * 0.1 
    thermal_status = "CRITICAL (Fracture Risk)" if thermal_stress_mpa > tensile_limit else "NOMINAL"

    # 2. Freeze-Thaw Volumetric Expansion (Ice Wedging)
    # Water expands 9% upon freezing. It only causes damage if moisture is present (rain > 1mm).
    if t_min < 0 and t_max > 0:
        if rain_sum > 1.0:
            freeze_thaw = "SEVERE ICE-WEDGING"
        else:
            freeze_thaw = "DRY CYCLE (Low Risk)"
    else:
        freeze_thaw = "NONE"

    # 3. Kinematic Erosion Index
    # Formula: Erosion Risk = Material Coefficient * Rainfall * Porosity
    erosion_index = props['erosion_k'] * rain_sum * props['porosity']
    
    if erosion_index > 0.8: 
        erosion_status = "SEVERE DEGRADATION"
    elif erosion_index > 0.2: 
        erosion_status = "ELEVATED"
    else: 
        erosion_status = "NOMINAL"

    return {
        "thermal_val": round(delta_t, 1),
        "thermal_stress": round(thermal_stress_mpa, 3), # New metric for UI
        "thermal_status": thermal_status,
        "freeze_thaw": freeze_thaw,
        "erosion_index": round(erosion_index, 4),       # New metric for UI
        "erosion_status": erosion_status,
        "rain_val": rain_sum,
        "t_max": t_max
    }
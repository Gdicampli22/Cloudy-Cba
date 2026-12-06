from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from base_datos import (
    buscar_localidades_bd,
    guardar_localidad_argentina,
    obtener_muestras_clima_verificadas,
    registrar_entrenamiento_clima,
)

RUTA_MODELO_CLIMA = Path(__file__).resolve().parent / "modelo_clima_argentina.joblib"

FEATURES_CLIMA = [
    "temp_max",
    "temp_min",
    "precipitacion_mm",
    "prob_lluvia_pct",
    "viento_max_kmh",
    "humedad_rel_media",
    "presion_hpa_media",
]

WMO_DESCRIPCIONES: Dict[int, str] = {
    0: "Despejado",
    1: "Mayormente despejado",
    2: "Parcialmente nublado",
    3: "Cubierto / Nublado",
    45: "Niebla",
    48: "Niebla escarchada",
    51: "Llovizna débil",
    53: "Llovizna moderada",
    55: "Llovizna densa",
    61: "Lluvia débil",
    63: "Lluvia moderada",
    65: "Lluvia fuerte",
    71: "Nevada débil",
    73: "Nevada moderada",
    75: "Nevada fuerte",
    80: "Chaparrones débiles",
    81: "Chaparrones moderados",
    82: "Chaparrones intensos",
    95: "Tormenta eléctrica",
    96: "Tormenta con granizo débil",
    99: "Tormenta con granizo fuerte",
}


def _crear_contexto_ssl_seguro() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _get_json(url: str, timeout: int = 15) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "CloudyCba-SkyLens/1.0"})
    ctx = _crear_contexto_ssl_seguro()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        msg = str(exc)
        if "CERTIFICATE_VERIFY_FAILED" in msg or "certificate has expired" in msg.lower():
            ctx_no_verify = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=timeout, context=ctx_no_verify) as resp:
                return json.loads(resp.read().decode("utf-8"))
        raise


def buscar_localidades_argentina(
    consulta: str = "",
    provincia: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Busca en SQLite primero y suma resultados de Open-Meteo Geocoding si hay texto."""
    locales_bd = buscar_localidades_bd(filtro_texto=consulta, provincia=provincia)
    texto = (consulta or "").strip()
    if not texto:
        return locales_bd

    combinadas: List[Dict[str, Any]] = list(locales_bd)
    claves_vistas = {
        (item["localidad"].lower(), item["provincia"].lower()) for item in combinadas
    }

    try:
        params = urllib.parse.urlencode(
            {
                "name": texto,
                "count": 8,
                "language": "es",
                "format": "json",
                "countryCode": "AR",
            }
        )
        url = f"https://geocoding-api.open-meteo.com/v1/search?{params}"
        data = _get_json(url)
        for r in data.get("results") or []:
            nombre = str(r.get("name") or "").strip()
            prov = str(r.get("admin1") or "Argentina").strip()
            if not nombre:
                continue
            if provincia and provincia != "Todas" and prov.lower() != provincia.lower():
                continue
            clave = (nombre.lower(), prov.lower())
            if clave in claves_vistas:
                continue
            claves_vistas.add(clave)
            lat = float(r.get("latitude", 0.0))
            lon = float(r.get("longitude", 0.0))
            guardar_localidad_argentina(prov, nombre, lat, lon)
            combinadas.append(
                {
                    "etiqueta": f"{nombre}, {prov} (Open-Meteo)",
                    "localidad": nombre,
                    "provincia": prov,
                    "latitud": lat,
                    "longitud": lon,
                }
            )
    except Exception:
        pass

    return combinadas


def obtener_datos_clima_open_meteo(
    latitud: float,
    longitud: float,
    ventana_patron: str = "semana",
) -> Dict[str, Any]:
    ventana = (ventana_patron or "semana").lower().strip()
    dias_atras = {"semana": 7, "mes": 30, "año": 365, "ano": 365}.get(ventana, 7)

    hoy = date.today()
    fecha_inicio = hoy - timedelta(days=dias_atras)
    fecha_fin = hoy - timedelta(days=1)

    forecast_params = urllib.parse.urlencode(
        {
            "latitude": latitud,
            "longitude": longitud,
            "timezone": "America/Argentina/Cordoba",
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,surface_pressure,wind_speed_10m",
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,precipitation_probability,surface_pressure,wind_speed_10m,weather_code",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
            "forecast_days": 7,
        }
    )
    forecast_url = f"https://api.open-meteo.com/v1/forecast?{forecast_params}"
    forecast_data = _get_json(forecast_url)

    archive_params = urllib.parse.urlencode(
        {
            "latitude": latitud,
            "longitude": longitud,
            "timezone": "America/Argentina/Cordoba",
            "start_date": fecha_inicio.isoformat(),
            "end_date": fecha_fin.isoformat(),
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,wind_speed_10m_max",
        }
    )
    archive_url = f"https://archive-api.open-meteo.com/v1/archive?{archive_params}"
    archive_data = _get_json(archive_url)

    return {
        "forecast": forecast_data,
        "archive": archive_data,
        "dias_atras": dias_atras,
        "ventana": ventana,
    }


def construir_df_historico(archive_data: Dict[str, Any]) -> pd.DataFrame:
    daily = archive_data.get("daily") or {}
    fechas = daily.get("time") or []
    if not fechas:
        return pd.DataFrame()

    df = pd.DataFrame(
        {
            "fecha": pd.to_datetime(fechas),
            "temp_max": daily.get("temperature_2m_max", [np.nan] * len(fechas)),
            "temp_min": daily.get("temperature_2m_min", [np.nan] * len(fechas)),
            "temp_media": daily.get("temperature_2m_mean", [np.nan] * len(fechas)),
            "precipitacion_mm": daily.get("precipitation_sum", [0.0] * len(fechas)),
            "viento_max_kmh": daily.get("wind_speed_10m_max", [0.0] * len(fechas)),
            "weather_code": daily.get("weather_code", [0] * len(fechas)),
        }
    )
    df["amplitud_termica"] = df["temp_max"] - df["temp_min"]
    df["dia_semana"] = df["fecha"].dt.day_name()
    df["mes"] = df["fecha"].dt.month
    df["es_lluvia"] = (df["precipitacion_mm"].fillna(0.0) >= 1.0).astype(int)
    df["condicion"] = df["weather_code"].fillna(0).astype(int).map(
        lambda c: WMO_DESCRIPCIONES.get(c, f"Código WMO {c}")
    )
    return df


def construir_df_pronostico_diario(forecast_data: Dict[str, Any]) -> pd.DataFrame:
    daily = forecast_data.get("daily") or {}
    hourly = forecast_data.get("hourly") or {}
    fechas = daily.get("time") or []
    if not fechas:
        return pd.DataFrame()

    hum_por_dia: Dict[str, float] = {}
    pres_por_dia: Dict[str, float] = {}
    h_times = hourly.get("time") or []
    if h_times:
        df_h = pd.DataFrame(
            {
                "dia": pd.to_datetime(h_times).strftime("%Y-%m-%d"),
                "hum": hourly.get("relative_humidity_2m", [np.nan] * len(h_times)),
                "pres": hourly.get("surface_pressure", [np.nan] * len(h_times)),
            }
        )
        hum_por_dia = df_h.groupby("dia")["hum"].mean().to_dict()
        pres_por_dia = df_h.groupby("dia")["pres"].mean().to_dict()

    df = pd.DataFrame(
        {
            "fecha_str": fechas,
            "fecha": pd.to_datetime(fechas),
            "temp_max": daily.get("temperature_2m_max", [np.nan] * len(fechas)),
            "temp_min": daily.get("temperature_2m_min", [np.nan] * len(fechas)),
            "precipitacion_mm": daily.get("precipitation_sum", [0.0] * len(fechas)),
            "prob_lluvia_pct": daily.get("precipitation_probability_max", [0.0] * len(fechas)),
            "viento_max_kmh": daily.get("wind_speed_10m_max", [0.0] * len(fechas)),
            "weather_code": daily.get("weather_code", [0] * len(fechas)),
        }
    )
    df["humedad_rel_media"] = df["fecha_str"].map(lambda d: float(hum_por_dia.get(d, 60.0)))
    df["presion_hpa_media"] = df["fecha_str"].map(lambda d: float(pres_por_dia.get(d, 1013.0)))
    df["condicion_api"] = df["weather_code"].fillna(0).astype(int).map(
        lambda c: WMO_DESCRIPCIONES.get(c, f"Código WMO {c}")
    )
    return df


def _clasificar_estado_regla(
    prob_lluvia: float, precip_mm: float, viento_kmh: float, temp_max: float
) -> str:
    if prob_lluvia >= 65 or precip_mm >= 5.0:
        return "Lluvia / Tormenta probable"
    if prob_lluvia >= 35 or precip_mm >= 0.8:
        return "Inestable / Chaparrones aislados"
    if viento_kmh >= 35:
        return "Ventoso / Rotación de masa de aire"
    if temp_max >= 32:
        return "Cálido / Alta radiación diurna"
    return "Estable / Cielo variable"


def entrenar_modelo_clima(localidad: str = "Argentina") -> Dict[str, Any]:
    muestras = obtener_muestras_clima_verificadas()
    if len(muestras) < 4:
        return {
            "ok": False,
            "mensaje": f"Se necesitan al menos 4 pronósticos verificados en SQLite (actuales: {len(muestras)}).",
        }

    X = np.array(
        [[float(m["features"].get(k, 0.0)) for k in FEATURES_CLIMA] for m in muestras],
        dtype=np.float64,
    )
    y = np.array([str(m["etiqueta"]) for m in muestras])
    clases = sorted(list(set(y.tolist())))
    if len(clases) < 2:
        return {
            "ok": False,
            "mensaje": "Se necesitan al menos 2 estados climáticos distintos verificados para entrenar.",
        }

    modelo = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=120,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        ),
    )

    acc_val: Optional[float] = None
    if len(muestras) >= 10:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        modelo.fit(X_tr, y_tr)
        acc_val = round(float(accuracy_score(y_te, modelo.predict(X_te))) * 100.0, 1)
        modelo.fit(X, y)
    else:
        modelo.fit(X, y)

    joblib.dump(modelo, RUTA_MODELO_CLIMA)
    detalle = (
        f"Modelo climático entrenado con {len(muestras)} verificaciones"
        + (f" · Validación: {acc_val}%" if acc_val is not None else "")
    )
    registrar_entrenamiento_clima(
        localidad=localidad,
        cantidad_muestras=len(muestras),
        accuracy_score_val=acc_val,
        detalle=detalle,
    )
    return {"ok": True, "mensaje": detalle, "accuracy": acc_val}


def predecir_dia_con_modelo(fila_dia: Dict[str, float]) -> Tuple[str, float, str]:
    estado_base = _clasificar_estado_regla(
        prob_lluvia=float(fila_dia.get("prob_lluvia_pct", 0.0)),
        precip_mm=float(fila_dia.get("precipitacion_mm", 0.0)),
        viento_kmh=float(fila_dia.get("viento_max_kmh", 0.0)),
        temp_max=float(fila_dia.get("temp_max", 20.0)),
    )

    if RUTA_MODELO_CLIMA.exists():
        try:
            modelo = joblib.load(RUTA_MODELO_CLIMA)
            x = np.array(
                [[float(fila_dia.get(k, 0.0)) for k in FEATURES_CLIMA]], dtype=np.float64
            )
            pred = str(modelo.predict(x)[0])
            conf = 75.0
            if hasattr(modelo, "predict_proba"):
                probs = modelo.predict_proba(x)[0]
                conf = round(float(np.max(probs)) * 100.0, 1)
            return pred, conf, "Modelo Climático Entrenado (SQLite)"
        except Exception:
            pass

    conf_heur = 78.0 if float(fila_dia.get("prob_lluvia_pct", 0.0)) >= 60 else 68.0
    return estado_base, conf_heur, "Heurística Física Base"


def detectar_estadisticas_y_patrones(df_hist: pd.DataFrame, ventana: str) -> Dict[str, Any]:
    if df_hist.empty:
        return {"resumen": {}, "patrones": [], "agrupacion": pd.DataFrame()}

    temp_max_prom = round(float(df_hist["temp_max"].mean()), 1)
    temp_min_prom = round(float(df_hist["temp_min"].mean()), 1)
    lluvia_total = round(float(df_hist["precipitacion_mm"].fillna(0.0).sum()), 1)
    dias_lluvia = int((df_hist["precipitacion_mm"].fillna(0.0) >= 1.0).sum())
    viento_max_pico = round(float(df_hist["viento_max_kmh"].fillna(0.0).max()), 1)
    amplitud_prom = round(float(df_hist["amplitud_termica"].fillna(0.0).mean()), 1)

    racha_seca_max = 0
    racha_seca_act = 0
    racha_humeda_max = 0
    racha_humeda_act = 0
    for mm in df_hist["precipitacion_mm"].fillna(0.0):
        if mm < 1.0:
            racha_seca_act += 1
            racha_seca_max = max(racha_seca_max, racha_seca_act)
            racha_humeda_act = 0
        else:
            racha_humeda_act += 1
            racha_humeda_max = max(racha_humeda_max, racha_humeda_act)
            racha_seca_act = 0

    patrones: List[str] = []
    if racha_seca_max >= 5:
        patrones.append(
            f"Persistencia seca: racha máxima de {racha_seca_max} días consecutivos con < 1 mm de lluvia."
        )
    if racha_humeda_max >= 3:
        patrones.append(
            f"Secuencia húmeda: racha de {racha_humeda_max} días seguidos con precipitación."
        )
    if amplitud_prom >= 14.0:
        patrones.append(
            f"Alta amplitud térmica diaria ({amplitud_prom} °C promedio): fuerte enfriamiento nocturno y calentamiento diurno."
        )
    if viento_max_pico >= 40.0:
        patrones.append(
            f"Eventos de viento destacado: ráfagas/máximas de hasta {viento_max_pico} km/h en el período."
        )

    ventana_limpia = (ventana or "semana").lower().strip()
    if ventana_limpia == "semana":
        agrup = (
            df_hist.groupby("dia_semana", as_index=False)
            .agg(
                dias=("fecha", "count"),
                temp_max_prom=("temp_max", "mean"),
                lluvia_total_mm=("precipitacion_mm", "sum"),
                viento_max_kmh=("viento_max_kmh", "max"),
            )
            .round(1)
        )
        if not agrup.empty:
            peor_lluvia = agrup.sort_values("lluvia_total_mm", ascending=False).iloc[0]
            if float(peor_lluvia["lluvia_total_mm"]) > 0:
                patrones.append(
                    f"Patrón semanal: {peor_lluvia['dia_semana']} acumula mayor lluvia ({peor_lluvia['lluvia_total_mm']} mm)."
                )
    elif ventana_limpia == "mes":
        df_tmp = df_hist.copy()
        df_tmp["semana_del_periodo"] = ((df_tmp["fecha"] - df_tmp["fecha"].min()).dt.days // 7) + 1
        agrup = (
            df_tmp.groupby("semana_del_periodo", as_index=False)
            .agg(
                dias=("fecha", "count"),
                temp_max_prom=("temp_max", "mean"),
                lluvia_total_mm=("precipitacion_mm", "sum"),
                viento_max_kmh=("viento_max_kmh", "max"),
            )
            .round(1)
        )
        if len(agrup) >= 2:
            delta_t = round(float(agrup["temp_max_prom"].iloc[-1] - agrup["temp_max_prom"].iloc[0]), 1)
            patrones.append(
                f"Patrón mensual: variación de {delta_t:+.1f} °C en la temperatura máxima entre la primera y última semana."
            )
    else:
        agrup = (
            df_hist.groupby("mes", as_index=False)
            .agg(
                dias=("fecha", "count"),
                temp_max_prom=("temp_max", "mean"),
                temp_min_prom=("temp_min", "mean"),
                lluvia_total_mm=("precipitacion_mm", "sum"),
                viento_max_kmh=("viento_max_kmh", "max"),
            )
            .round(1)
        )
        if not agrup.empty:
            mes_mas_lluvioso = agrup.sort_values("lluvia_total_mm", ascending=False).iloc[0]
            mes_mas_calido = agrup.sort_values("temp_max_prom", ascending=False).iloc[0]
            patrones.append(
                f"Patrón anual: mes de mayor precipitación registrada es el mes {int(mes_mas_lluvioso['mes'])} ({mes_mas_lluvioso['lluvia_total_mm']} mm)."
            )
            patrones.append(
                f"Patrón anual: mayor temperatura máxima media en el mes {int(mes_mas_calido['mes'])} ({mes_mas_calido['temp_max_prom']} °C)."
            )

    if not patrones:
        patrones.append("Régimen regular sin anomalías extremas destacadas en el período consultado.")

    return {
        "resumen": {
            "temp_max_prom": temp_max_prom,
            "temp_min_prom": temp_min_prom,
            "lluvia_total": lluvia_total,
            "dias_lluvia": dias_lluvia,
            "viento_max_pico": viento_max_pico,
            "amplitud_prom": amplitud_prom,
            "racha_seca_max": racha_seca_max,
        },
        "patrones": patrones,
        "agrupacion": agrup,
    }
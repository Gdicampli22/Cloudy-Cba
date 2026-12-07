from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request
from typing import Any, Dict, Tuple

import folium


def _crear_contexto_ssl() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _get_json(url: str, timeout: int = 12) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "CloudyCba-SkyLens/1.0"})
    ctx = _crear_contexto_ssl()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        msg = str(exc)
        if "CERTIFICATE_VERIFY_FAILED" in msg or "certificate has expired" in msg.lower():
            with urllib.request.urlopen(
                req, timeout=timeout, context=ssl._create_unverified_context()
            ) as resp:
                return json.loads(resp.read().decode("utf-8"))
        raise


def obtener_url_radar_rainviewer() -> Tuple[str, str]:
    """Obtiene la última capa de radar de lluvia disponible en RainViewer."""
    data = _get_json("https://api.rainviewer.com/public/weather-maps.json")
    radar = (data or {}).get("radar") or {}
    host = str((data or {}).get("host") or "https://tilecache.rainviewer.com").rstrip("/")
    pasados = radar.get("past") or []
    ahora = radar.get("nowcast") or []
    frames = pasados + ahora
    if not frames:
        raise RuntimeError("RainViewer no devolvió cuadros de radar activos.")
    ultimo = frames[-1]
    path = str(ultimo.get("path") or "").lstrip("/")
    # Esquema de color 2 (universal/clásico: verde -> amarillo -> rojo -> violeta)
    tile_url = f"{host}/{path}/256/{{z}}/{{x}}/{{y}}/2/1_1.png"
    return tile_url, str(ultimo.get("time") or "")


def calcular_alerta_local(
    precip_mm: float,
    prob_lluvia_pct: float,
    viento_kmh: float,
    temp_max_c: float,
) -> Dict[str, str]:
    """Calcula nivel de alerta por color y motivo según umbrales meteorológicos."""
    if precip_mm >= 25.0 or viento_kmh >= 65.0 or temp_max_c >= 40.0:
        return {
            "nivel": "ROJO",
            "color_hex": "#c0392b",
            "fill_hex": "#e74c3c",
            "motivo": (
                f"Evento severo potencial (lluvia {precip_mm:.1f} mm, "
                f"viento {viento_kmh:.0f} km/h, máx {temp_max_c:.1f} °C)."
            ),
        }
    if precip_mm >= 10.0 or (prob_lluvia_pct >= 75.0 and precip_mm >= 3.0) or viento_kmh >= 50.0 or temp_max_c >= 36.0:
        return {
            "nivel": "NARANJA",
            "color_hex": "#d35400",
            "fill_hex": "#e67e22",
            "motivo": (
                f"Aviso naranja por actividad relevante (prob. lluvia {prob_lluvia_pct:.0f}%, "
                f"lluvia {precip_mm:.1f} mm, viento {viento_kmh:.0f} km/h, máx {temp_max_c:.1f} °C)."
            ),
        }
    if prob_lluvia_pct >= 45.0 or precip_mm >= 1.0 or viento_kmh >= 35.0 or temp_max_c >= 32.0:
        return {
            "nivel": "AMARILLO",
            "color_hex": "#b7950b",
            "fill_hex": "#f1c40f",
            "motivo": (
                f"Alerta amarilla preventiva (prob. lluvia {prob_lluvia_pct:.0f}%, "
                f"lluvia {precip_mm:.1f} mm, viento {viento_kmh:.0f} km/h, máx {temp_max_c:.1f} °C)."
            ),
        }
    return {
        "nivel": "VERDE",
        "color_hex": "#1e8449",
        "fill_hex": "#2ecc71",
        "motivo": (
            f"Sin alerta adversa (prob. lluvia {prob_lluvia_pct:.0f}%, "
            f"viento {viento_kmh:.0f} km/h, máx {temp_max_c:.1f} °C)."
        ),
    }


def construir_mapa_clima_html(
    latitud: float,
    longitud: float,
    etiqueta_lugar: str,
    tipo_mapa: str,
    precip_mm: float,
    prob_lluvia_pct: float,
    viento_kmh: float,
    temp_actual_c: float,
    temp_max_c: float,
    humedad_pct: float,
) -> Tuple[str, str]:
    """Genera el HTML interactivo de Folium y un mensaje de estado."""
    alerta = calcular_alerta_local(precip_mm, prob_lluvia_pct, viento_kmh, temp_max_c)

    tiles_base = "OpenStreetMap"
    if tipo_mapa == "temperatura":
        tiles_base = "CartoDB positron"
    elif tipo_mapa == "relieve_viento":
        tiles_base = "CartoDB dark_matter"

    mapa = folium.Map(
        location=[float(latitud), float(longitud)],
        zoom_start=9,
        tiles=tiles_base,
        control_scale=True,
    )

    estado_msg = f"Alerta {alerta['nivel']} · {alerta['motivo']}"

    if tipo_mapa == "radar":
        try:
            tile_url, _ = obtener_url_radar_rainviewer()
            folium.TileLayer(
                tiles=tile_url,
                attr="RainViewer",
                name="Radar de lluvia",
                overlay=True,
                opacity=0.72,
            ).add_to(mapa)
            estado_msg = f"Radar RainViewer activo · {estado_msg}"
        except Exception as exc:
            estado_msg = f"Radar no disponible ({exc}) · Mostrando capa de alerta: {estado_msg}"

    # Zona de alerta coloreada alrededor de la localidad elegida
    folium.Circle(
        location=[float(latitud), float(longitud)],
        radius=18000,
        color=alerta["color_hex"],
        weight=2.5,
        fill=True,
        fill_color=alerta["fill_hex"],
        fill_opacity=0.28,
        popup=folium.Popup(
            f"<b>{etiqueta_lugar}</b><br>"
            f"Nivel: <b>{alerta['nivel']}</b><br>"
            f"{alerta['motivo']}<br>"
            f"Temp actual: {temp_actual_c} °C · Humedad: {humedad_pct}%",
            max_width=320,
        ),
    ).add_to(mapa)

    folium.Marker(
        location=[float(latitud), float(longitud)],
        tooltip=f"{etiqueta_lugar} · Alerta {alerta['nivel']}",
        popup=(
            f"<b>{etiqueta_lugar}</b><br>"
            f"Temp actual: {temp_actual_c} °C (Máx: {temp_max_c} °C)<br>"
            f"Viento: {viento_kmh} km/h · Prob. lluvia: {prob_lluvia_pct}%<br>"
            f"Alerta: <b>{alerta['nivel']}</b>"
        ),
        icon=folium.Icon(color="blue" if alerta["nivel"] == "VERDE" else "orange", icon="cloud"),
    ).add_to(mapa)

    return mapa.get_root().render(), estado_msg
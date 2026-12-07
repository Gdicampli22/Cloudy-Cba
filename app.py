from __future__ import annotations

import importlib
import io
import os

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

import base_datos
import catalogo_nubes
import clasificador_nubes
import mapas_clima
import pronostico_argentina
import ui_skylens as ui

st.set_page_config(
    page_title="SkyLens · Observatorio de Nubes y Clima",
    page_icon="⛅",
    layout="wide",
    initial_sidebar_state="auto",
)

base_datos.inicializar_bd()
ui.inyectar_estilos()
ui.mostrar_aviso_pendiente()
ui.hero()

if "resultados_sesion" not in st.session_state:
    st.session_state.resultados_sesion = []
if "clima_consulta" not in st.session_state:
    st.session_state.clima_consulta = None

api_guardada = base_datos.obtener_config("gemini_api_key", os.environ.get("GEMINI_API_KEY", ""))
modelo_gemini_guardado = base_datos.obtener_config(
    "gemini_model", clasificador_nubes.MODELOS_GEMINI_DISPONIBLES[0]
)
modo_guardado = base_datos.obtener_config("modo_motor", "auto")

MODOS_OPCIONES = ["auto", "gemini", "entrenado", "rapido", "hf"]
NOMBRES_MOTOR = {
    "auto": "Automático (Gemini / Modelo entrenado / Físico)",
    "gemini": "IA Externa · Google Gemini API",
    "entrenado": "Modelo Local Entrenado con tu Feedback",
    "rapido": "Rápido Físico-Visual (Local sin red)",
    "hf": "Hugging Face Vision (Local/Caché)",
}
DESCRIPCION_MOTOR = {
    "auto": "Usa Gemini si hay una API key válida; si no, combina tu modelo entrenado con reglas físicas.",
    "gemini": "Consulta la API de Google Gemini. Sin API key válida, recurre al modelo entrenado o al análisis físico.",
    "entrenado": "Usa únicamente el modelo local entrenado con las correcciones que hiciste.",
    "rapido": "Análisis físico-visual local: no necesita red ni API key.",
    "hf": "Red neuronal de Hugging Face. La primera vez descarga el modelo; después queda en caché.",
}


def _guardar_motor_elegido() -> None:
    base_datos.guardar_config("modo_motor", st.session_state["motor_sel"])


# ---------------------------------------------------------------------------
# Barra lateral: ajustes de IA y entrenamiento
# ---------------------------------------------------------------------------
with st.sidebar:
    ui.marca_sidebar()

    st.markdown("#### 🔑 API de Google Gemini (IA)")
    api_input = st.text_input(
        "Gemini API Key",
        value=api_guardada,
        type="password",
        help="Se guarda en SQLite (skylens.db) para usar cuando elijas Gemini.",
    )
    modelos_gem = clasificador_nubes.MODELOS_GEMINI_DISPONIBLES
    idx_gem = modelos_gem.index(modelo_gemini_guardado) if modelo_gemini_guardado in modelos_gem else 0
    modelo_gem_sel = st.selectbox("Modelo Gemini", options=modelos_gem, index=idx_gem)
    if st.button("💾 Guardar configuración IA", width="stretch"):
        base_datos.guardar_config("gemini_api_key", api_input.strip())
        base_datos.guardar_config("gemini_model", modelo_gem_sel)
        base_datos.guardar_config("modo_motor", st.session_state.get("motor_sel", modo_guardado))
        st.success("Configuración guardada en SQLite.")

    st.divider()
    st.markdown("#### 🧠 Entrenamiento por feedback")
    muestras_actuales = base_datos.obtener_muestras_entrenamiento()
    st.caption(f"Muestras etiquetadas en SQLite: **{len(muestras_actuales)}**")
    if st.button("🚀 Entrenar modelo ahora", width="stretch"):
        res_train = clasificador_nubes.entrenar_modelo_con_feedback()
        if res_train["ok"]:
            st.success(res_train["mensaje"])
        else:
            st.warning(res_train["mensaje"])

catalogo_activo = catalogo_nubes.CATALOGO_NUBES
claves_nube = list(catalogo_activo.keys())

tab_diag, tab_clima, tab_hist, tab_train, tab_guia = st.tabs(
    [
        ":material/partly_cloudy_day: Diagnóstico",
        ":material/thermostat: Clima",
        ":material/history: Historial",
        ":material/psychology: Modelo",
        ":material/menu_book: Guía",
    ]
)


def _miniaturas(archivos, maximo: int = 12):
    miniaturas = []
    for a in archivos[:maximo]:
        try:
            a.seek(0)
            im = Image.open(a)
            im.draft("RGB", (400, 400))
            im = im.convert("RGB")
            im.thumbnail((220, 220))
            miniaturas.append(im)
        except Exception:
            continue
        finally:
            a.seek(0)
    return miniaturas


# ===========================================================================
# 1) DIAGNÓSTICO Y FEEDBACK
# ===========================================================================
with tab_diag:
    with st.container(key="card_nuevo"):
        ui.titulo_seccion(
            "Nuevo análisis",
            "Subí una o varias fotos del cielo. Cada resultado se guarda para que lo valides y el modelo aprenda.",
            "📷",
        )
        subidos = st.file_uploader(
            "1. Seleccioná una o varias fotos",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            help="Podés analizar una o varias imágenes y luego corregir las que fallen.",
        )
        usar_camara = st.toggle("Tomar una foto con la cámara del dispositivo", key="usar_camara")
        foto_cam = None
        if usar_camara:
            foto_cam = st.camera_input("Cámara", label_visibility="collapsed")
        archivos = list(subidos or []) + ([foto_cam] if foto_cam else [])

        if archivos:
            miniaturas = _miniaturas(archivos)
            if miniaturas:
                st.image(miniaturas, width=88)
            peso_total = sum(a.size for a in archivos) / 1024
            st.caption(f"**{len(archivos)}** foto(s) lista(s) · {peso_total:,.0f} KB en total")

        idx_modo = MODOS_OPCIONES.index(modo_guardado) if modo_guardado in MODOS_OPCIONES else 0
        modo_motor = st.selectbox(
            "2. Motor de clasificación",
            options=MODOS_OPCIONES,
            index=idx_modo,
            format_func=lambda x: NOMBRES_MOTOR[x],
            key="motor_sel",
            on_change=_guardar_motor_elegido,
        )
        st.caption(DESCRIPCION_MOTOR[modo_motor])

        analizar_btn = st.button(
            "🔍 Analizar y guardar en SQLite",
            type="primary",
            width="stretch",
            disabled=not archivos,
        )

    if analizar_btn and archivos:
        importlib.reload(catalogo_nubes)
        importlib.reload(clasificador_nubes)

        base_datos.guardar_config("gemini_api_key", api_input.strip())
        base_datos.guardar_config("gemini_model", modelo_gem_sel)
        base_datos.guardar_config("modo_motor", modo_motor)

        catalogo = catalogo_nubes.CATALOGO_NUBES
        total_fotos = len(archivos)
        barra = st.progress(0, text="Preparando análisis...")
        estado_txt = st.empty()
        nuevos_resultados = []

        for i, archivo in enumerate(archivos):
            archivo.seek(0)
            nombre_foto = getattr(archivo, "name", None) or f"captura_camara_{i + 1}.jpg"
            peso_kb = round(archivo.size / 1024, 1)
            base_pct = int((i / total_fotos) * 100)
            span_pct = max(1, int(100 / total_fotos))

            def _cb(
                paso_interno: int,
                msg: str,
                _b=base_pct,
                _s=span_pct,
                _idx=i,
                _tot=total_fotos,
                _kb=peso_kb,
            ):
                pct_global = min(100, _b + int((paso_interno / 100) * _s))
                texto = f"Foto {_idx + 1}/{_tot} ({_kb} KB) · {msg} ({pct_global}%)"
                barra.progress(pct_global, text=texto)
                estado_txt.caption(texto)

            _cb(0, f"Cargando {nombre_foto}...")
            img = Image.open(archivo)
            res = clasificador_nubes.clasificar_imagen_nube(
                img,
                modo=modo_motor,
                gemini_api_key=api_input.strip(),
                gemini_model=modelo_gem_sel,
                on_progress=_cb,
            )
            ficha = catalogo[res.clave_nube]
            analisis_id = base_datos.guardar_analisis(
                nombre_archivo=nombre_foto,
                peso_kb=peso_kb,
                modo_solicitado=modo_motor,
                metodo_usado=res.metodo,
                clave_nube=res.clave_nube,
                nombre_nube_es=ficha["nombre_es"],
                etiqueta_modelo=res.etiqueta_modelo,
                confianza_pct=res.confianza,
                alternativas=res.alternativas,
                metricas=res.metricas_visuales,
                imagen=img,
                diagnostico_extra=res.diagnostico_extra,
            )
            nuevos_resultados.append(
                {
                    "analisis_id": analisis_id,
                    "nombre": nombre_foto,
                    "peso_kb": peso_kb,
                    "imagen": img,
                    "res": res,
                    "ficha": ficha,
                }
            )

        barra.progress(100, text="Análisis y guardado en SQLite completados (100%)")
        estado_txt.success(f"Se procesaron y guardaron {total_fotos} foto(s) en skylens.db.")
        st.session_state.resultados_sesion = nuevos_resultados
        catalogo_activo = catalogo_nubes.CATALOGO_NUBES
        claves_nube = list(catalogo_activo.keys())

    if st.session_state.resultados_sesion:
        resultados = st.session_state.resultados_sesion
        ids_sesion = {r["analisis_id"] for r in resultados}
        feedback_por_id = {
            reg["id"]: reg
            for reg in base_datos.listar_analisis_con_feedback(limite=max(200, len(ids_sesion) + 20))
            if reg["id"] in ids_sesion
        }

        def _etiqueta_selector(idx: int) -> str:
            r = resultados[idx]
            fb = feedback_por_id.get(r["analisis_id"])
            marca = " · [Revisada]" if (fb and fb.get("es_correcta") is not None) else ""
            return f"#{r['analisis_id']} · {r['nombre']} → {r['ficha']['nombre_es']} ({r['res'].confianza}%){marca}"

        revisadas = sum(
            1
            for r in resultados
            if (feedback_por_id.get(r["analisis_id"]) or {}).get("es_correcta") is not None
        )
        with st.container(key="card_lote_resumen"):
            st.markdown(f"##### Resultados del lote · {revisadas} de {len(resultados)} revisadas")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": r["analisis_id"],
                            "Archivo": r["nombre"],
                            "Peso (KB)": r["peso_kb"],
                            "Tipo de nube": r["ficha"]["nombre_es"],
                            "Confianza (%)": r["res"].confianza,
                            "Piso": r["ficha"]["piso"],
                            "Motor": r["res"].metodo,
                            "Estado": (
                                "Revisada"
                                if (
                                    feedback_por_id.get(r["analisis_id"])
                                    and feedback_por_id[r["analisis_id"]].get("es_correcta") is not None
                                )
                                else "Pendiente"
                            ),
                        }
                        for r in resultados
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

            vista_modo = st.radio(
                "Modo de visualización en detalle:",
                options=["todas", "una"],
                format_func=lambda m: (
                    "Mostrar todas las fotos del lote a la vez"
                    if m == "todas"
                    else "Mostrar solo una foto elegida"
                ),
                horizontal=True,
            )

            if vista_modo == "una":
                idx_sel = st.selectbox(
                    "Seleccioná una foto del lote actual:",
                    options=range(len(resultados)),
                    format_func=_etiqueta_selector,
                )
                items_a_mostrar = [resultados[idx_sel]]
            else:
                items_a_mostrar = resultados

        for pos, item in enumerate(items_a_mostrar, start=1):
            res = item["res"]
            ficha = item["ficha"]
            fb_actual = feedback_por_id.get(item["analisis_id"])

            st.markdown(
                f"#### Foto {pos} de {len(items_a_mostrar)} · `{item['nombre']}` (#{item['analisis_id']})"
            )
            col_izq, col_der = st.columns([1, 1.85], gap="large")

            with col_izq:
                with st.container(key=f"card_foto_{item['analisis_id']}"):
                    st.image(
                        item["imagen"],
                        caption=f"{item['nombre']} ({item['peso_kb']} KB) · ID #{item['analisis_id']}",
                        width="stretch",
                    )
                    with st.expander("Métricas visuales"):
                        st.json(res.metricas_visuales)

            with col_der:
                estado_fb = None
                if fb_actual and fb_actual.get("es_correcta") is not None:
                    real = fb_actual["etiqueta_real"]
                    nombre_real = catalogo_activo.get(real, {}).get("nombre_es", real)
                    if int(fb_actual["es_correcta"]) == 1:
                        estado_fb = ("ok", f"✓ Marcada correcta · {nombre_real}")
                    else:
                        estado_fb = ("fix", f"✎ Corregida a {nombre_real}")

                alternativas = [
                    (catalogo_activo[k]["nombre_es"], p)
                    for k, p in (res.alternativas or [])
                    if k in catalogo_activo
                ]

                with st.container(key=f"card_resultado_{item['analisis_id']}"):
                    ui.render_resultado(
                        ficha=ficha,
                        confianza=res.confianza,
                        metodo=res.metodo,
                        etiqueta_modelo=res.etiqueta_modelo,
                        alternativas=alternativas,
                        diagnostico_extra=res.diagnostico_extra or "",
                        estado_feedback=estado_fb,
                    )

                with st.container(key=f"card_feedback_{item['analisis_id']}"):
                    ui.titulo_seccion(
                        "Validar o corregir clasificación",
                        "Tu respuesta alimenta el entrenamiento del modelo.",
                        "✍️",
                    )
                    idx_ver = 0
                    if fb_actual and fb_actual.get("es_correcta") is not None and int(fb_actual["es_correcta"]) == 0:
                        idx_ver = 1

                    veredicto = st.radio(
                        "¿La clasificación fue correcta?",
                        options=["correcta", "incorrecta"],
                        index=idx_ver,
                        format_func=lambda v: "✅ Sí, es correcta" if v == "correcta" else "❌ No, es otro tipo de nube",
                        horizontal=True,
                        key=f"veredicto_{item['analisis_id']}",
                    )
                    base_real = (
                        fb_actual["etiqueta_real"]
                        if (fb_actual and fb_actual.get("etiqueta_real") in claves_nube)
                        else res.clave_nube
                    )
                    idx_pred = claves_nube.index(base_real) if base_real in claves_nube else 0
                    etiqueta_real_sel = st.selectbox(
                        "Tipo de nube real (si fue incorrecta, elegí el correcto):",
                        options=claves_nube,
                        index=idx_pred,
                        format_func=lambda c: catalogo_activo[c]["nombre_es"],
                        disabled=(veredicto == "correcta"),
                        key=f"real_{item['analisis_id']}",
                    )
                    nota_fb = st.text_input(
                        "Nota opcional (ej. 'nube lenticular sobre sierra', 'base oscura con yunque'):",
                        value=(fb_actual.get("feedback_nota") or "") if fb_actual else "",
                        key=f"nota_{item['analisis_id']}",
                    )
                    c_fb1, c_fb2 = st.columns(2)
                    with c_fb1:
                        if st.button(
                            "💾 Guardar feedback en SQLite",
                            key=f"btn_fb_{item['analisis_id']}",
                            width="stretch",
                        ):
                            es_ok = veredicto == "correcta"
                            real_final = res.clave_nube if es_ok else etiqueta_real_sel
                            base_datos.guardar_feedback(
                                analisis_id=item["analisis_id"],
                                es_correcta=es_ok,
                                etiqueta_real=real_final,
                                nota=nota_fb,
                            )
                            ui.avisar("success", f"Feedback guardado para #{item['analisis_id']}.")
                            st.rerun()
                    with c_fb2:
                        if st.button(
                            "💾 Guardar y reentrenar modelo",
                            key=f"btn_fb_train_{item['analisis_id']}",
                            width="stretch",
                        ):
                            es_ok = veredicto == "correcta"
                            real_final = res.clave_nube if es_ok else etiqueta_real_sel
                            base_datos.guardar_feedback(
                                analisis_id=item["analisis_id"],
                                es_correcta=es_ok,
                                etiqueta_real=real_final,
                                nota=nota_fb,
                            )
                            r_tr = clasificador_nubes.entrenar_modelo_con_feedback()
                            if r_tr["ok"]:
                                ui.avisar("success", f"Feedback guardado y {r_tr['mensaje']}")
                            else:
                                ui.avisar("warning", str(r_tr["mensaje"]))
                            st.rerun()
    else:
        st.info(
            "Subí una o varias fotos arriba y pulsá **🔍 Analizar y guardar en SQLite** para ver el "
            "diagnóstico y marcar si la clasificación fue correcta."
        )

# ===========================================================================
# 2) CLIMA ARGENTINA Y PATRONES + MAPAS DE ALERTAS
# ===========================================================================
with tab_clima:
    with st.container(key="card_clima_busqueda"):
        ui.titulo_seccion(
            "Clima en Argentina · Predicción entrenable y patrones",
            "Catálogo en SQLite (localidades_argentina) + Open-Meteo (pronóstico y archivo histórico).",
            "📍",
        )

        provincias_disp = ["Todas"] + base_datos.listar_provincias_argentina()
        idx_prov_cba = provincias_disp.index("Córdoba") if "Córdoba" in provincias_disp else 0

        f_col1, f_col2, f_col3 = st.columns([1.2, 1.8, 1])
        with f_col1:
            prov_sel = st.selectbox("Provincia", options=provincias_disp, index=idx_prov_cba)
        with f_col2:
            texto_busq = st.text_input(
                "Buscar localidad o ciudad (SQLite + Open-Meteo)",
                value="",
                placeholder="Ej: Bialet Massé, Síquiman, Cosquín, Bariloche...",
            )
        with f_col3:
            ventana_sel = st.selectbox(
                "Ventana de patrones",
                options=["semana", "mes", "año"],
                format_func=lambda v: {"semana": "Semana (7 días)", "mes": "Mes (30 días)", "año": "Año (365 días)"}[v],
            )

        candidatas_loc = pronostico_argentina.buscar_localidades_argentina(
            consulta=texto_busq,
            provincia=prov_sel,
        )
        if not candidatas_loc:
            candidatas_loc = pronostico_argentina.buscar_localidades_argentina(consulta="", provincia="Todas")

        idx_loc_def = 0
        for idx_c, c_item in enumerate(candidatas_loc):
            if "bialet" in c_item["localidad"].lower():
                idx_loc_def = idx_c
                break
        loc_sel = st.selectbox(
            "Seleccioná la localidad",
            options=candidatas_loc,
            index=idx_loc_def,
            format_func=lambda item: f"{item['etiqueta']} ({item['latitud']:.4f}, {item['longitud']:.4f})",
        )
        consultar_clima_btn = st.button(
            "🌐 Consultar clima y patrones", type="primary", width="stretch"
        )

        with st.expander("➕ Agregar o actualizar localidad en SQLite"):
            a_col1, a_col2 = st.columns(2)
            with a_col1:
                n_prov = st.text_input("Nueva/existente Provincia", value="Córdoba")
            with a_col2:
                n_loc = st.text_input("Nombre de Localidad", value="")
            a_col3, a_col4 = st.columns(2)
            with a_col3:
                n_lat = st.number_input("Latitud", value=-31.3167, format="%.4f")
            with a_col4:
                n_lon = st.number_input("Longitud", value=-64.4667, format="%.4f")
            if st.button("💾 Guardar localidad en SQLite"):
                if n_prov.strip() and n_loc.strip():
                    base_datos.guardar_localidad_argentina(n_prov, n_loc, n_lat, n_lon)
                    ui.avisar("success", f"Guardada {n_loc.strip()}, {n_prov.strip()} en SQLite.")
                    st.rerun()
                else:
                    st.warning("Completá provincia y localidad.")

    if consultar_clima_btn and loc_sel:
        try:
            with st.spinner("Consultando Open-Meteo..."):
                pack = pronostico_argentina.obtener_datos_clima_open_meteo(
                    latitud=loc_sel["latitud"],
                    longitud=loc_sel["longitud"],
                    ventana_patron=ventana_sel,
                )
                df_hist_clima = pronostico_argentina.construir_df_historico(pack["archive"])
                df_pron = pronostico_argentina.construir_df_pronostico_diario(pack["forecast"])
                stats = pronostico_argentina.detectar_estadisticas_y_patrones(df_hist_clima, ventana_sel)
            st.session_state.clima_consulta = {
                "loc": loc_sel,
                "forecast": pack["forecast"],
                "df_hist": df_hist_clima,
                "df_pron": df_pron,
                "stats": stats,
                "ventana": ventana_sel,
            }
        except Exception as exc:
            st.error(f"Error consultando Open-Meteo: {exc}")

    pack_clima = st.session_state.clima_consulta
    if pack_clima:
        loc_info = pack_clima["loc"]
        curr = (pack_clima["forecast"] or {}).get("current") or {}
        df_hist_clima = pack_clima["df_hist"]
        df_pron = pack_clima["df_pron"]
        stats = pack_clima["stats"]

        try:
            codigo_actual = int(curr.get("weather_code"))
        except (TypeError, ValueError):
            codigo_actual = None
        desc_actual = pronostico_argentina.WMO_DESCRIPCIONES.get(codigo_actual, "Condición actual")

        ui.render_clima_actual(loc_info, curr, desc_actual)
        ui.render_stats(
            [
                ("Humedad relativa", curr.get("relative_humidity_2m", "—"), "%"),
                ("Viento actual", curr.get("wind_speed_10m", "—"), "km/h"),
                ("Presión superficie", curr.get("surface_pressure", "—"), "hPa"),
                ("Precipitación ahora", curr.get("precipitation", "—"), "mm"),
            ]
        )

        with st.container(key="card_mapa_alertas"):
            ui.titulo_seccion(
                "Mapa interactivo de alertas y capas climáticas",
                "Visualizá alertas por color (verde/amarillo/naranja/rojo), radar de lluvia o capas de mapa.",
                "🗺️",
            )
            tipo_mapa_sel = st.selectbox(
                "Tipo de mapa",
                options=["alertas", "radar", "temperatura", "relieve_viento"],
                format_func=lambda m: {
                    "alertas": "Alertas por color (umbrales de lluvia, viento y calor)",
                    "radar": "Radar de lluvia en vivo (RainViewer + alerta)",
                    "temperatura": "Mapa térmico claro (CartoDB Positron + alerta)",
                    "relieve_viento": "Mapa oscuro de contraste / viento (CartoDB Dark)",
                }[m],
            )
            primera_fila = df_pron.iloc[0] if not df_pron.empty else None
            p_mm_map = float(primera_fila["precipitacion_mm"]) if primera_fila is not None else float(curr.get("precipitation") or 0.0)
            prob_map = float(primera_fila["prob_lluvia_pct"]) if primera_fila is not None else 0.0
            viento_map = float(primera_fila["viento_max_kmh"]) if primera_fila is not None else float(curr.get("wind_speed_10m") or 0.0)
            tmax_map = float(primera_fila["temp_max"]) if primera_fila is not None else float(curr.get("temperature_2m") or 20.0)
            tact_map = float(curr.get("temperature_2m") or tmax_map)
            hum_map = float(curr.get("relative_humidity_2m") or 0.0)

            try:
                html_mapa, msg_mapa = mapas_clima.construir_mapa_clima_html(
                    latitud=float(loc_info["latitud"]),
                    longitud=float(loc_info["longitud"]),
                    etiqueta_lugar=str(loc_info["etiqueta"]),
                    tipo_mapa=tipo_mapa_sel,
                    precip_mm=p_mm_map,
                    prob_lluvia_pct=prob_map,
                    viento_kmh=viento_map,
                    temp_actual_c=tact_map,
                    temp_max_c=tmax_map,
                    humedad_pct=hum_map,
                )
                ui.callout(msg_mapa)
                components.html(html_mapa, height=430, scrolling=False)
            except Exception as exc_map:
                st.warning(f"No se pudo renderizar el mapa: {exc_map}")

        if not df_pron.empty:
            with st.container(key="card_pronostico"):
                ui.titulo_seccion(
                    "Predicción diaria",
                    "Estado estimado por el modelo local para los próximos días. Guardala para verificar después si acertó.",
                    "🔮",
                )
                filas_pred = []
                for _, row in df_pron.iterrows():
                    feats_row = {
                        "temp_max": float(row["temp_max"]),
                        "temp_min": float(row["temp_min"]),
                        "precipitacion_mm": float(row["precipitacion_mm"]),
                        "prob_lluvia_pct": float(row["prob_lluvia_pct"]),
                        "viento_max_kmh": float(row["viento_max_kmh"]),
                        "humedad_rel_media": float(row["humedad_rel_media"]),
                        "presion_hpa_media": float(row["presion_hpa_media"]),
                    }
                    est_pred, conf_pred, motor_pred = pronostico_argentina.predecir_dia_con_modelo(feats_row)
                    filas_pred.append(
                        {
                            "fecha_str": row["fecha_str"],
                            "Condición API": row["condicion_api"],
                            "Estado Predicho": est_pred,
                            "Confianza (%)": conf_pred,
                            "Motor": motor_pred,
                            "Temp Máx (°C)": row["temp_max"],
                            "Temp Mín (°C)": row["temp_min"],
                            "Prob. Lluvia (%)": row["prob_lluvia_pct"],
                            "Lluvia (mm)": row["precipitacion_mm"],
                            "Viento Máx (km/h)": row["viento_max_kmh"],
                            "_feats": feats_row,
                        }
                    )

                ui.render_pronostico(filas_pred)

                with st.expander("Ver tabla detallada"):
                    st.dataframe(
                        pd.DataFrame([{k: v for k, v in f.items() if not k.startswith("_")} for f in filas_pred]),
                        width="stretch",
                        hide_index=True,
                    )

                dia_sel_idx = st.selectbox(
                    "Registrar predicción de un día en SQLite para verificar luego si acertó:",
                    options=range(len(filas_pred)),
                    format_func=lambda i: f"{filas_pred[i]['fecha_str']} → {filas_pred[i]['Estado Predicho']} ({filas_pred[i]['Confianza (%)']}%)",
                )
                if st.button("💾 Guardar esta predicción en SQLite"):
                    f_sel = filas_pred[dia_sel_idx]
                    pid = base_datos.guardar_prediccion_clima(
                        localidad=loc_info["localidad"],
                        provincia=loc_info["provincia"],
                        latitud=loc_info["latitud"],
                        longitud=loc_info["longitud"],
                        fecha_objetivo=f_sel["fecha_str"],
                        features=f_sel["_feats"],
                        estado_predicho=f_sel["Estado Predicho"],
                        prob_lluvia_pred=float(f_sel["Prob. Lluvia (%)"]),
                        temp_max_pred=float(f_sel["Temp Máx (°C)"]),
                    )
                    st.success(f"Predicción #{pid} guardada para {f_sel['fecha_str']} en skylens.db.")

        if not df_hist_clima.empty:
            with st.container(key="card_patrones"):
                ui.titulo_seccion(
                    f"Estadísticas y patrones ({pack_clima['ventana']})",
                    "Resumen del período anterior según el archivo histórico de Open-Meteo.",
                    "📈",
                )
                res_s = stats.get("resumen") or {}
                ui.render_stats(
                    [
                        ("Máx. promedio", res_s.get("temp_max_prom", "—"), "°C"),
                        ("Mín. promedio", res_s.get("temp_min_prom", "—"), "°C"),
                        ("Lluvia acumulada", res_s.get("lluvia_total", "—"), "mm"),
                        ("Racha seca máx.", res_s.get("racha_seca_max", "—"), "días"),
                    ]
                )
                for p_txt in stats.get("patrones") or []:
                    ui.callout(ui.traducir_dias(p_txt))

                st.plotly_chart(
                    ui.grafico_clima(df_hist_clima, loc_info["localidad"]),
                    width="stretch",
                    config={"displayModeBar": False},
                )

                agrup_df = stats.get("agrupacion")
                if agrup_df is not None and not agrup_df.empty:
                    agrup_vista = agrup_df.copy()
                    if "dia_semana" in agrup_vista.columns:
                        agrup_vista["dia_semana"] = agrup_vista["dia_semana"].map(
                            lambda d: ui.DIAS_ES.get(d, d)
                        )
                    with st.expander("Detalle por período"):
                        st.dataframe(agrup_vista, width="stretch", hide_index=True)

    with st.container(key="card_verificacion"):
        ui.titulo_seccion(
            "Verificación de aciertos y reentrenamiento climático",
            "Marcá si cada pronóstico acertó con los datos reales: así mejora el modelo del clima.",
            "✅",
        )
        preds_db = base_datos.listar_predicciones_clima(limite=50)
        muestras_clima = base_datos.obtener_muestras_clima_verificadas()
        ents_clima = base_datos.listar_entrenamientos_clima(limite=15)

        c_tr1, c_tr2 = st.columns([2, 1])
        with c_tr1:
            st.caption(
                f"Predicciones verificadas en SQLite: **{len(muestras_clima)}** · "
                f"Reentrenamientos: **{len(ents_clima)}**"
            )
        with c_tr2:
            if st.button("🚀 Reentrenar modelo climático", width="stretch"):
                r_cl = pronostico_argentina.entrenar_modelo_clima(
                    localidad=pack_clima["loc"]["localidad"] if pack_clima else "Argentina"
                )
                if r_cl["ok"]:
                    ui.avisar("success", r_cl["mensaje"])
                    st.rerun()
                else:
                    st.warning(r_cl["mensaje"])

        if preds_db:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": p["id"],
                            "Localidad": p["localidad"],
                            "Fecha Obj.": p["fecha_objetivo"],
                            "Predicción": p["estado_predicho"],
                            "Temp Máx Pred": p["temp_max_pred"],
                            "Acierto": (
                                "Pendiente"
                                if p["acerto"] is None
                                else ("✅ Acertó" if int(p["acerto"]) == 1 else "❌ Falló")
                            ),
                            "Estado Real": p["estado_real"] or "—",
                            "Lluvia Real (mm)": str(p["lluvia_real_mm"]) if p["lluvia_real_mm"] is not None else "—",
                        }
                        for p in preds_db
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

            id_verif = st.selectbox(
                "Seleccioná predicción ID para marcar si acertó con los datos reales del día:",
                options=[p["id"] for p in preds_db],
            )
            p_sel = next(p for p in preds_db if p["id"] == id_verif)
            v_col1, v_col2 = st.columns(2)
            with v_col1:
                acerto_sel = st.radio(
                    "¿Acertó el pronóstico?",
                    options=["si", "no"],
                    format_func=lambda x: "✅ Sí, acertó" if x == "si" else "❌ No acertó",
                    horizontal=True,
                    key=f"clim_ac_{id_verif}",
                )
            with v_col2:
                estados_clim = [
                    "Estable / Cielo variable",
                    "Cálido / Alta radiación diurna",
                    "Ventoso / Rotación de masa de aire",
                    "Inestable / Chaparrones aislados",
                    "Lluvia / Tormenta probable",
                ]
                estado_real_in = st.selectbox(
                    "Estado real observado",
                    options=estados_clim,
                    index=estados_clim.index(p_sel["estado_predicho"]) if p_sel["estado_predicho"] in estados_clim else 0,
                    key=f"clim_est_{id_verif}",
                )
            v_col3, v_col4 = st.columns(2)
            with v_col3:
                lluvia_real_in = st.number_input(
                    "Lluvia real del día (mm)",
                    min_value=0.0,
                    value=float(p_sel["lluvia_real_mm"] or 0.0),
                    step=0.5,
                    key=f"clim_mm_{id_verif}",
                )
            with v_col4:
                tmax_real_in = st.number_input(
                    "Temp. máxima real (°C)",
                    value=float(p_sel["temp_max_real"] if p_sel["temp_max_real"] is not None else p_sel["temp_max_pred"]),
                    step=0.5,
                    key=f"clim_tm_{id_verif}",
                )
            if st.button("💾 Guardar verificación climática", type="primary"):
                base_datos.verificar_prediccion_clima(
                    prediccion_id=id_verif,
                    acerto=(acerto_sel == "si"),
                    estado_real=p_sel["estado_predicho"] if acerto_sel == "si" else estado_real_in,
                    lluvia_real_mm=float(lluvia_real_in),
                    temp_max_real=float(tmax_real_in),
                )
                ui.avisar("success", f"Predicción #{id_verif} verificada en SQLite.")
                st.rerun()
        else:
            st.info(
                "Todavía no guardaste predicciones. Consultá una localidad y guardá la predicción de un día para poder verificarla."
            )

# ===========================================================================
# 3) HISTORIAL SQLITE
# ===========================================================================
with tab_hist:
    registros_db = base_datos.listar_analisis_con_feedback(limite=100)
    if not registros_db:
        with st.container(key="card_hist_vacio"):
            ui.titulo_seccion("Registros guardados en skylens.db", icono="🗄️")
            st.info("Todavía no hay análisis guardados en la base de datos.")
    else:
        revisados = [r for r in registros_db if r["es_correcta"] is not None]
        correctos = sum(1 for r in revisados if int(r["es_correcta"]) == 1)
        acierto_txt = f"{round(100 * correctos / len(revisados), 1)}" if revisados else "—"
        ui.render_stats(
            [
                ("Análisis guardados", len(registros_db), ""),
                ("Revisados con feedback", len(revisados), ""),
                ("Acierto según tu feedback", acierto_txt, "%" if revisados else ""),
            ]
        )

        filas_db = []
        for r in registros_db:
            estado_fb_h = "Sin revisar"
            if r["es_correcta"] is not None:
                estado_fb_h = (
                    f"✅ Correcta ({r['etiqueta_real']})"
                    if int(r["es_correcta"]) == 1
                    else f"❌ Corregida → {r['etiqueta_real']}"
                )
            filas_db.append(
                {
                    "ID": r["id"],
                    "Fecha": r["creado_en"][:19].replace("T", " "),
                    "Archivo": r["nombre_archivo"],
                    "Predicción": r["nombre_nube_es"],
                    "Confianza (%)": r["confianza_pct"],
                    "Motor": r["metodo_usado"],
                    "Feedback": estado_fb_h,
                }
            )
        df_historial = pd.DataFrame(filas_db)

        with st.container(key="card_hist_dist"):
            conteo = df_historial["Predicción"].value_counts()
            st.plotly_chart(
                ui.grafico_barras(
                    list(conteo.index),
                    [int(v) for v in conteo.values],
                    "Nubes detectadas (últimos 100 análisis)",
                ),
                width="stretch",
                config={"displayModeBar": False},
            )

        with st.container(key="card_hist_tabla"):
            ui.titulo_seccion("Registros guardados en skylens.db", icono="🗄️")
            st.dataframe(df_historial, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Exportar historial (CSV)",
                data=df_historial.to_csv(index=False).encode("utf-8"),
                file_name="historial_skylens.csv",
                mime="text/csv",
            )

        with st.container(key="card_hist_inspector"):
            ui.titulo_seccion("Inspeccionar o corregir un registro", icono="🔎")
            ids_disp = [r["id"] for r in registros_db]
            id_inspec = st.selectbox("Inspeccionar o corregir registro ID:", options=ids_disp)
            reg_sel = next(r for r in registros_db if r["id"] == id_inspec)

            c1, c2 = st.columns([1, 1.8], gap="large")
            with c1:
                st.image(
                    Image.open(io.BytesIO(reg_sel["imagen_blob"])),
                    caption=f"ID #{reg_sel['id']} · {reg_sel['nombre_archivo']}",
                    width="stretch",
                )
            with c2:
                st.markdown(f"**Predicción original:** {reg_sel['nombre_nube_es']} ({reg_sel['confianza_pct']}%)")
                st.markdown(f"**Motor usado:** {reg_sel['metodo_usado']}")
                if reg_sel["diagnostico_extra"]:
                    st.markdown(f"**Diagnóstico extra:** {reg_sel['diagnostico_extra']}")
                with st.expander("Métricas visuales"):
                    st.json(reg_sel["metricas"])

                ver_h = st.radio(
                    "Estado de este registro:",
                    options=["correcta", "incorrecta"],
                    index=0 if (reg_sel["es_correcta"] in (None, 1)) else 1,
                    format_func=lambda v: "✅ Correcta" if v == "correcta" else "❌ Incorrecta",
                    horizontal=True,
                    key=f"hist_ver_{id_inspec}",
                )
                idx_real_h = (
                    claves_nube.index(reg_sel["etiqueta_real"])
                    if reg_sel["etiqueta_real"] in claves_nube
                    else (claves_nube.index(reg_sel["clave_nube"]) if reg_sel["clave_nube"] in claves_nube else 0)
                )
                real_h = st.selectbox(
                    "Etiqueta real:",
                    options=claves_nube,
                    index=idx_real_h,
                    format_func=lambda c: catalogo_activo[c]["nombre_es"],
                    disabled=(ver_h == "correcta"),
                    key=f"hist_real_{id_inspec}",
                )
                if st.button("Actualizar feedback en SQLite", key=f"hist_btn_{id_inspec}", type="primary"):
                    ok_h = ver_h == "correcta"
                    val_h = reg_sel["clave_nube"] if ok_h else real_h
                    base_datos.guardar_feedback(id_inspec, ok_h, val_h)
                    ui.avisar("success", f"Registro #{id_inspec} actualizado en SQLite.")
                    st.rerun()

# ===========================================================================
# 4) ENTRENAMIENTO DEL MODELO
# ===========================================================================
with tab_train:
    muestras_tr = base_datos.obtener_muestras_entrenamiento()
    entrenamientos_db = base_datos.listar_entrenamientos(limite=25)

    ui.render_stats(
        [
            ("Muestras con feedback", len(muestras_tr), ""),
            ("Entrenamientos realizados", len(entrenamientos_db), ""),
            ("Archivo de modelo", "Activo" if clasificador_nubes.RUTA_MODELO_ENTRENADO.exists() else "Pendiente", ""),
        ]
    )

    with st.container(key="card_modelo"):
        ui.titulo_seccion(
            "Estado del modelo entrenable y sesiones de entrenamiento",
            "Con pocas muestras etiquetadas, el modelo local reconoce mejor casos cercanos a las fotos corregidas; "
            "al sumar varios ejemplos variados por tipo de nube y usar las variables superior/inferior, mejora su generalización.",
            "🧠",
        )
        if st.button("🚀 Reentrenar modelo ahora", type="primary", width="stretch"):
            out_tr = clasificador_nubes.entrenar_modelo_con_feedback()
            if out_tr["ok"]:
                ui.avisar("success", out_tr["mensaje"])
                st.rerun()
            else:
                st.warning(out_tr["mensaje"])

        if entrenamientos_db:
            puntos = [
                (e["creado_en"][:16].replace("T", " "), e["accuracy_cv"])
                for e in reversed(entrenamientos_db)
                if e["accuracy_cv"] is not None
            ]
            if len(puntos) >= 2:
                st.plotly_chart(
                    ui.grafico_linea(
                        [p[0] for p in puntos],
                        [p[1] for p in puntos],
                        "Precisión (CV) por entrenamiento",
                        "CV Accuracy (%)",
                    ),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": e["id"],
                            "Fecha": e["creado_en"][:19].replace("T", " "),
                            "Muestras": e["cantidad_muestras"],
                            "Clases": ", ".join(e["clases"]),
                            "CV Accuracy (%)": str(e["accuracy_cv"]) if e["accuracy_cv"] is not None else "—",
                            "Detalle": e["detalle"],
                        }
                        for e in entrenamientos_db
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Aún no se ejecutaron entrenamientos. Marcá feedback en fotos y pulsá **Reentrenar modelo ahora**.")

# ===========================================================================
# 5) GUÍA DE NUBES
# ===========================================================================
with tab_guia:
    ui.titulo_seccion(
        "Catálogo técnico de géneros nubosos",
        "El recuadro del medidor marca a qué altura suele encontrarse cada género.",
        "📚",
    )
    FILTROS_PISO = {"Todas": None, "Bajas": "baja", "Medias": "media", "Altas": "alta", "Vertical": "vertical"}
    filtro = st.segmented_control(
        "Filtrar por piso",
        options=list(FILTROS_PISO.keys()),
        default="Todas",
        key="guia_piso",
    ) or "Todas"

    fichas_vista = [
        (clave, ficha)
        for clave, ficha in catalogo_activo.items()
        if FILTROS_PISO[filtro] is None or ui.piso_clave(ficha["piso"]) == FILTROS_PISO[filtro]
    ]
    if not fichas_vista:
        st.info("No hay géneros en este piso.")
    cols_guia = st.columns(2, gap="medium")
    for n, (clave, ficha) in enumerate(fichas_vista):
        with cols_guia[n % 2]:
            with st.container(key=f"card_guia_{clave}"):
                ui.render_guia_nube(ficha)

ui.pie_de_pagina()
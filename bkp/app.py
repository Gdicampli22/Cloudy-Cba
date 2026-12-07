from __future__ import annotations

import importlib
import io
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

import base_datos
import catalogo_nubes
import clasificador_nubes
import pronostico_argentina

st.set_page_config(
    page_title="SkyLens · Observatorio de Nubes y Clima",
    page_icon="⛅",
    layout="wide",
    initial_sidebar_state="expanded",
)

base_datos.inicializar_bd()

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #d6ecff 0%, #eef6fc 38%, #f9fbfd 100%);
            color: #16324f;
        }
        .atm-banner {
            background: linear-gradient(125deg, #123c63 0%, #246fa8 58%, #6fb3e0 100%);
            color: #ffffff;
            padding: 1.35rem 1.7rem;
            border-radius: 18px;
            margin-bottom: 1rem;
            box-shadow: 0 10px 28px rgba(18, 60, 99, 0.16);
        }
        .atm-banner h1 {
            margin: 0 0 0.25rem 0;
            font-size: 1.78rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .atm-banner p {
            margin: 0;
            font-size: 0.96rem;
            opacity: 0.95;
        }
        .step-pill {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.35);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            margin-right: 0.35rem;
            margin-top: 0.6rem;
        }
        .weather-card {
            background: #ffffff;
            border: 1px solid #d4e6f5;
            border-radius: 16px;
            padding: 1.2rem 1.4rem;
            box-shadow: 0 6px 18px rgba(22, 50, 79, 0.05);
            margin-bottom: 0.85rem;
        }
        .tag-chip {
            display: inline-block;
            background: #e7f3fc;
            color: #124570;
            border: 1px solid #b9dbf5;
            border-radius: 999px;
            padding: 0.22rem 0.72rem;
            font-size: 0.83rem;
            font-weight: 600;
            margin-right: 0.45rem;
            margin-bottom: 0.45rem;
        }
        .diag-box {
            background: #f4f9fe;
            border-left: 4px solid #246fa8;
            border-radius: 0 10px 10px 0;
            padding: 0.8rem 1rem;
            margin: 0.6rem 0;
        }
        .wsp-plus-hint {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-weight: 600;
            color: #124570;
            margin-bottom: 0.35rem;
        }
        .wsp-circle-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 30px;
            height: 30px;
            border-radius: 50%;
            background: #25d366;
            color: #ffffff;
            font-size: 1.25rem;
            font-weight: 700;
            line-height: 1;
            box-shadow: 0 3px 10px rgba(37, 211, 102, 0.35);
        }
    </style>
    <div class="atm-banner">
        <h1>⛅ SkyLens · Clasificador, Entrenamiento, Clima y Patrones</h1>
        <p>Géneros nubosos, feedback y reentrenamiento en SQLite, pronóstico en Argentina y patrones semana/mes/año</p>
        <span class="step-pill">1. Subí o sacá fotos (+)</span>
        <span class="step-pill">2. Analizá o predecí</span>
        <span class="step-pill">3. Verificá aciertos y entrená</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if "resultados_sesion" not in st.session_state:
    st.session_state.resultados_sesion = []
if "clima_consulta" not in st.session_state:
    st.session_state.clima_consulta = None
if "camara_abierta" not in st.session_state:
    st.session_state.camara_abierta = False

api_guardada = base_datos.obtener_config(
    "gemini_api_key", os.environ.get("GEMINI_API_KEY", "")
)
modelo_gemini_guardado = base_datos.obtener_config(
    "gemini_model", clasificador_nubes.MODELOS_GEMINI_DISPONIBLES[0]
)
modo_guardado = base_datos.obtener_config("modo_motor", "auto")

with st.sidebar:
    st.markdown("### 🎛️ Panel de Control")
    archivos = st.file_uploader(
        "1. Seleccioná una o varias fotos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        help="Podés analizar una o varias imágenes adjuntas y/o sacadas con cámara.",
    )

    st.markdown(
        '<div class="wsp-plus-hint"><span class="wsp-circle-badge">+</span><span>Sacar foto con cámara</span></div>',
        unsafe_allow_html=True,
    )
    if st.button(
        "➕ Abrir/cerrar cámara" if not st.session_state.camara_abierta else "✖ Ocultar cámara",
        key="btn_wsp_plus_cam",
        use_container_width=True,
    ):
        st.session_state.camara_abierta = not st.session_state.camara_abierta
        st.rerun()

    foto_camara = None
    if st.session_state.camara_abierta:
        foto_camara = st.camera_input(
            "Capturá una foto del cielo",
            key="camara_wsp_input",
        )

    modos_opciones = ["auto", "gemini", "entrenado", "rapido", "hf"]
    idx_modo = modos_opciones.index(modo_guardado) if modo_guardado in modos_opciones else 0
    modo_motor = st.radio(
        "2. Motor de clasificación",
        options=modos_opciones,
        format_func=lambda x: {
            "auto": "Automático (Gemini / Modelo entrenado / Físico)",
            "gemini": "IA Externa · Google Gemini API",
            "entrenado": "Modelo Local Entrenado con tu Feedback",
            "rapido": "Rápido Físico-Visual (Local sin red)",
            "hf": "Hugging Face Vision (Local/Caché)",
        }[x],
        index=idx_modo,
    )

    st.markdown("### 🔑 API de Google Gemini (IA)")
    api_input = st.text_input(
        "Gemini API Key",
        value=api_guardada,
        type="password",
        help="Se guarda en SQLite (skylens.db) para usar cuando elijas Gemini.",
    )
    modelos_gem = clasificador_nubes.MODELOS_GEMINI_DISPONIBLES
    idx_gem = modelos_gem.index(modelo_gemini_guardado) if modelo_gemini_guardado in modelos_gem else 0
    modelo_gem_sel = st.selectbox("Modelo Gemini", options=modelos_gem, index=idx_gem)
    if st.button("💾 Guardar configuración IA", use_container_width=True):
        base_datos.guardar_config("gemini_api_key", api_input.strip())
        base_datos.guardar_config("gemini_model", modelo_gem_sel)
        base_datos.guardar_config("modo_motor", modo_motor)
        st.success("Configuración guardada en SQLite.")

    lote_entrada = []
    if archivos:
        for a in archivos:
            a.seek(0)
            lote_entrada.append((a.name, a.size, a))
    if foto_camara is not None:
        foto_camara.seek(0)
        lote_entrada.append(("captura_camara.jpg", foto_camara.size, foto_camara))

    analizar_btn = st.button(
        "🔍 Analizar y guardar en SQLite",
        type="primary",
        use_container_width=True,
        disabled=not lote_entrada,
    )

    st.divider()
    st.markdown("### 🧠 Entrenamiento por Feedback")
    muestras_actuales = base_datos.obtener_muestras_entrenamiento()
    st.caption(f"Muestras etiquetadas en SQLite: **{len(muestras_actuales)}**")
    if st.button("🚀 Entrenar modelo ahora", use_container_width=True):
        res_train = clasificador_nubes.entrenar_modelo_con_feedback()
        if res_train["ok"]:
            st.success(res_train["mensaje"])
        else:
            st.warning(res_train["mensaje"])

if analizar_btn and lote_entrada:
    importlib.reload(catalogo_nubes)
    importlib.reload(clasificador_nubes)

    base_datos.guardar_config("gemini_api_key", api_input.strip())
    base_datos.guardar_config("gemini_model", modelo_gem_sel)
    base_datos.guardar_config("modo_motor", modo_motor)

    catalogo = catalogo_nubes.CATALOGO_NUBES
    total_fotos = len(lote_entrada)
    barra = st.progress(0, text="Preparando análisis...")
    estado_txt = st.empty()
    nuevos_resultados = []

    for i, (nombre_item, tam_bytes, fuente_item) in enumerate(lote_entrada):
        fuente_item.seek(0)
        peso_kb = round(float(tam_bytes or 0) / 1024, 1)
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

        _cb(0, f"Cargando {nombre_item}...")
        img = Image.open(fuente_item)
        res = clasificador_nubes.clasificar_imagen_nube(
            img,
            modo=modo_motor,
            gemini_api_key=api_input.strip(),
            gemini_model=modelo_gem_sel,
            on_progress=_cb,
        )
        ficha = catalogo[res.clave_nube]
        analisis_id = base_datos.guardar_analisis(
            nombre_archivo=nombre_item,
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
                "nombre": nombre_item,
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

tab_diag, tab_clima, tab_hist, tab_train, tab_guia = st.tabs(
    [
        "🌤️ Diagnóstico y Feedback",
        "🌦️ Clima Argentina y Patrones",
        "🗄️ Historial SQLite",
        "🧠 Entrenamiento del Modelo",
        "📚 Guía de Nubes",
    ]
)

with tab_diag:
    if st.session_state.resultados_sesion:
        resultados = st.session_state.resultados_sesion
        ids_sesion = {r["analisis_id"] for r in resultados}
        feedback_por_id = {
            reg["id"]: reg
            for reg in base_datos.listar_analisis_con_feedback(limite=max(200, len(ids_sesion) + 20))
            if reg["id"] in ids_sesion
        }

        st.markdown('<div class="weather-card">', unsafe_allow_html=True)
        st.markdown(f"### 📋 Resultados del lote ({len(resultados)} foto(s))")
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
            use_container_width=True,
            hide_index=True,
        )

        vista_modo = st.radio(
            "Modo de visualización en detalle:",
            options=["todas", "una"],
            format_func=lambda m: "Mostrar todas las fotos del lote a la vez" if m == "todas" else "Mostrar solo una foto elegida",
            horizontal=True,
        )

        if vista_modo == "una":
            nombres_fotos = [
                f"#{r['analisis_id']} · {r['nombre']} → {r['ficha']['nombre_es']} ({r['res'].confianza}%)"
                for r in resultados
            ]
            idx_sel = st.selectbox(
                "Seleccioná una foto:",
                options=range(len(resultados)),
                format_func=lambda idx: nombres_fotos[idx],
            )
            items_a_mostrar = [resultados[idx_sel]]
        else:
            items_a_mostrar = resultados
        st.markdown("</div>", unsafe_allow_html=True)

        if "ultimo_msg_train" in st.session_state:
            nivel_m, txt_m = st.session_state.pop("ultimo_msg_train")
            if nivel_m == "success":
                st.success(txt_m)
            else:
                st.warning(txt_m)

        for pos, item in enumerate(items_a_mostrar, start=1):
            res = item["res"]
            ficha = item["ficha"]
            fb_actual = feedback_por_id.get(item["analisis_id"])

            st.markdown(f"#### Foto {pos} de {len(items_a_mostrar)} · `{item['nombre']}` (#{item['analisis_id']})")
            col_izq, col_der = st.columns([1, 1.85], gap="large")

            with col_izq:
                st.markdown('<div class="weather-card">', unsafe_allow_html=True)
                st.image(
                    item["imagen"],
                    caption=f"{item['nombre']} ({item['peso_kb']} KB) · ID #{item['analisis_id']}",
                    use_container_width=True,
                )
                st.progress(
                    min(100, int(round(res.confianza))),
                    text=f"Confianza: {res.confianza}%",
                )
                with st.expander("Métricas visuales"):
                    st.json(res.metricas_visuales)
                st.markdown("</div>", unsafe_allow_html=True)

            with col_der:
                st.markdown('<div class="weather-card">', unsafe_allow_html=True)
                st.markdown(
                    f'<span class="tag-chip">Piso: {ficha["piso"]}</span>'
                    f'<span class="tag-chip">Altura: {ficha["altitud_km"]}</span>'
                    f'<span class="tag-chip">Confianza: {res.confianza}%</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"## {ficha['nombre_es']}")
                st.caption(f"Motor: {res.metodo} · Etiqueta: `{res.etiqueta_modelo}`")

                if fb_actual and fb_actual.get("es_correcta") is not None:
                    estado_txt_fb = (
                        f"Marcada como CORRECTA ({fb_actual['etiqueta_real']})"
                        if int(fb_actual["es_correcta"]) == 1
                        else f"Corregida a {fb_actual['etiqueta_real']}"
                    )
                    st.success(f"Estado en SQLite: {estado_txt_fb}")

                if res.alternativas:
                    alt_str = " · ".join(
                        [
                            f"**{catalogo_activo[k]['nombre_es']}** ({p}%)"
                            for k, p in res.alternativas
                            if k in catalogo_activo
                        ]
                    )
                    if alt_str:
                        st.markdown(f"**Otras posibilidades:** {alt_str}")

                st.markdown(f"**Aspecto visual:** {ficha['aspecto']}")
                st.markdown(f"**Composición:** {ficha['composicion']}")
                st.markdown(
                    f'<div class="diag-box"><strong>Señal meteorológica:</strong> {ficha["senial_meteorologica"]}<br>'
                    f'<strong>Evolución esperada:</strong> {ficha["evolucion"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Relación con el terreno y relieve:** {ficha['relacion_terreno_geologia']}")
                if res.diagnostico_extra:
                    st.info(f"**Observación IA:** {res.diagnostico_extra}")
                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown('<div class="weather-card">', unsafe_allow_html=True)
                st.markdown("### ✍️ Validar o corregir clasificación (alimenta el entrenamiento)")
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
                    if st.button("💾 Guardar feedback en SQLite", key=f"btn_fb_{item['analisis_id']}", use_container_width=True):
                        es_ok = veredicto == "correcta"
                        real_final = res.clave_nube if es_ok else etiqueta_real_sel
                        base_datos.guardar_feedback(
                            analisis_id=item["analisis_id"],
                            es_correcta=es_ok,
                            etiqueta_real=real_final,
                            nota=nota_fb,
                        )
                        st.rerun()
                with c_fb2:
                    if st.button("💾 Guardar y reentrenar modelo", key=f"btn_fb_train_{item['analisis_id']}", use_container_width=True):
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
                            st.session_state["ultimo_msg_train"] = ("success", f"Feedback guardado y {r_tr['mensaje']}")
                        else:
                            st.session_state["ultimo_msg_train"] = ("warning", str(r_tr["mensaje"]))
                        st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info(
            "Subí una o varias fotos o usá el botón **+** de cámara en el panel izquierdo y pulsá **🔍 Analizar y guardar en SQLite**."
        )

with tab_clima:
    st.markdown('<div class="weather-card">', unsafe_allow_html=True)
    st.markdown("### 📍 Clima en Argentina · Predicción Entrenable y Patrones")
    st.caption("Catálogo en SQLite (`localidades_argentina`) + Open-Meteo (Pronóstico y Archivo Histórico).")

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

    l_col1, l_col2 = st.columns([2.5, 1])
    with l_col1:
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
    with l_col2:
        st.write("")
        st.write("")
        consultar_clima_btn = st.button("🌐 Consultar clima y patrones", type="primary", use_container_width=True)

    with st.expander("➕ Agregar o actualizar localidad en SQLite"):
        a_col1, a_col2, a_col3, a_col4 = st.columns(4)
        with a_col1:
            n_prov = st.text_input("Nueva/existente Provincia", value="Córdoba")
        with a_col2:
            n_loc = st.text_input("Nombre de Localidad", value="")
        with a_col3:
            n_lat = st.number_input("Latitud", value=-31.3167, format="%.4f")
        with a_col4:
            n_lon = st.number_input("Longitud", value=-64.4667, format="%.4f")
        if st.button("💾 Guardar localidad en SQLite"):
            if n_prov.strip() and n_loc.strip():
                base_datos.guardar_localidad_argentina(n_prov, n_loc, n_lat, n_lon)
                st.success(f"Guardada {n_loc.strip()}, {n_prov.strip()} en SQLite.")
                st.rerun()
            else:
                st.warning("Completá provincia y localidad.")

    if consultar_clima_btn and loc_sel:
        try:
            pack = pronostico_argentina.obtener_datos_clima_open_meteo(
                latitud=loc_sel["latitud"],
                longitud=loc_sel["longitud"],
                ventana_patron=ventana_sel,
            )
            df_hist = pronostico_argentina.construir_df_historico(pack["archive"])
            df_pron = pronostico_argentina.construir_df_pronostico_diario(pack["forecast"])
            stats = pronostico_argentina.detectar_estadisticas_y_patrones(df_hist, ventana_sel)
            st.session_state.clima_consulta = {
                "loc": loc_sel,
                "forecast": pack["forecast"],
                "df_hist": df_hist,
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
        df_hist = pack_clima["df_hist"]
        df_pron = pack_clima["df_pron"]
        stats = pack_clima["stats"]

        st.markdown(
            f"**Ubicación:** `{loc_info['etiqueta']}` · Lat `{loc_info['latitud']}`, Lon `{loc_info['longitud']}`"
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Temperatura actual", f"{curr.get('temperature_2m', '—')} °C")
        m2.metric("Humedad relativa", f"{curr.get('relative_humidity_2m', '—')} %")
        m3.metric("Viento actual", f"{curr.get('wind_speed_10m', '—')} km/h")
        m4.metric("Presión superficie", f"{curr.get('surface_pressure', '—')} hPa")

        if not df_pron.empty:
            st.markdown("#### 🔮 Predicción diaria y guardado para verificación/entrenamiento")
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

            st.dataframe(
                pd.DataFrame([{k: v for k, v in f.items() if not k.startswith("_")} for f in filas_pred]),
                use_container_width=True,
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

        if not df_hist.empty:
            st.markdown(f"#### 📈 Estadísticas y patrones ({pack_clima['ventana']})")
            res_s = stats.get("resumen") or {}
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Máx. promedio", f"{res_s.get('temp_max_prom', '—')} °C")
            s2.metric("Mín. promedio", f"{res_s.get('temp_min_prom', '—')} °C")
            s3.metric("Lluvia acumulada", f"{res_s.get('lluvia_total', '—')} mm")
            s4.metric("Racha seca máx.", f"{res_s.get('racha_seca_max', '—')} días")

            for p_txt in stats.get("patrones") or []:
                st.markdown(f'<div class="diag-box">{p_txt}</div>', unsafe_allow_html=True)

            fig_t = px.line(
                df_hist,
                x="fecha",
                y=["temp_max", "temp_min"],
                title=f"Evolución térmica ({loc_info['localidad']})",
            )
            st.plotly_chart(fig_t, use_container_width=True)

            agrup_df = stats.get("agrupacion")
            if agrup_df is not None and not agrup_df.empty:
                st.dataframe(agrup_df, use_container_width=True, hide_index=True)

    st.markdown("#### ✅ Verificación de aciertos y reentrenamiento del modelo climático")
    preds_db = base_datos.listar_predicciones_clima(limite=50)
    muestras_clima = base_datos.obtener_muestras_clima_verificadas()
    ents_clima = base_datos.listar_entrenamientos_clima(limite=15)

    c_tr1, c_tr2 = st.columns([2, 1])
    with c_tr1:
        st.caption(f"Predicciones verificadas en SQLite: **{len(muestras_clima)}** · Reentrenamientos: **{len(ents_clima)}**")
    with c_tr2:
        if st.button("🚀 Reentrenar modelo climático", use_container_width=True):
            r_cl = pronostico_argentina.entrenar_modelo_clima(
                localidad=pack_clima["loc"]["localidad"] if pack_clima else "Argentina"
            )
            if r_cl["ok"]:
                st.success(r_cl["mensaje"])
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
                        "Lluvia Real (mm)": p["lluvia_real_mm"] if p["lluvia_real_mm"] is not None else "—",
                    }
                    for p in preds_db
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        id_verif = st.selectbox(
            "Seleccioná predicción ID para marcar si acertó con los datos reales del día:",
            options=[p["id"] for p in preds_db],
        )
        p_sel = next(p for p in preds_db if p["id"] == id_verif)
        v_col1, v_col2, v_col3, v_col4 = st.columns(4)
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
        if st.button("💾 Guardar verificación climática"):
            base_datos.verificar_prediccion_clima(
                prediccion_id=id_verif,
                acerto=(acerto_sel == "si"),
                estado_real=p_sel["estado_predicho"] if acerto_sel == "si" else estado_real_in,
                lluvia_real_mm=float(lluvia_real_in),
                temp_max_real=float(tmax_real_in),
            )
            st.success(f"Predicción #{id_verif} verificada en SQLite.")
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

with tab_hist:
    st.markdown("### Registros guardados en `skylens.db`")
    registros_db = base_datos.listar_analisis_con_feedback(limite=100)
    if not registros_db:
        st.info("Todavía no hay análisis guardados en la base de datos.")
    else:
        filas_db = []
        for r in registros_db:
            estado_fb = "Sin revisar"
            if r["es_correcta"] is not None:
                estado_fb = (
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
                    "Feedback": estado_fb,
                }
            )
        df_hist = pd.DataFrame(filas_db)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Exportar historial (CSV)",
            data=df_hist.to_csv(index=False).encode("utf-8"),
            file_name="historial_skylens.csv",
            mime="text/csv",
        )

        ids_disp = [r["id"] for r in registros_db]
        id_inspec = st.selectbox("Inspeccionar o corregir registro ID:", options=ids_disp)
        reg_sel = next(r for r in registros_db if r["id"] == id_inspec)

        c1, c2 = st.columns([1, 1.8], gap="large")
        with c1:
            st.image(
                Image.open(io.BytesIO(reg_sel["imagen_blob"])),
                caption=f"ID #{reg_sel['id']} · {reg_sel['nombre_archivo']}",
                use_container_width=True,
            )
        with c2:
            st.markdown(f"**Predicción original:** {reg_sel['nombre_nube_es']} ({reg_sel['confianza_pct']}%)")
            st.markdown(f"**Motor usado:** {reg_sel['metodo_usado']}")
            if reg_sel["diagnostico_extra"]:
                st.markdown(f"**Diagnóstico extra:** {reg_sel['diagnostico_extra']}")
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
            if st.button("Actualizar feedback en SQLite", key=f"hist_btn_{id_inspec}"):
                ok_h = ver_h == "correcta"
                val_h = reg_sel["clave_nube"] if ok_h else real_h
                base_datos.guardar_feedback(id_inspec, ok_h, val_h)
                st.success("Registro actualizado en SQLite.")
                st.rerun()

with tab_train:
    st.markdown("### Estado del modelo entrenable y sesiones de entrenamiento")
    st.caption(
        "Con pocas muestras etiquetadas, el modelo local reconoce mejor casos cercanos a las fotos corregidas; "
        "al sumar varios ejemplos variados por tipo de nube y usar las variables superior/inferior, mejora su generalización."
    )
    muestras_tr = base_datos.obtener_muestras_entrenamiento()
    entrenamientos_db = base_datos.listar_entrenamientos(limite=25)

    m1, m2, m3 = st.columns(3)
    m1.metric("Muestras con feedback", len(muestras_tr))
    m2.metric("Entrenamientos realizados", len(entrenamientos_db))
    m3.metric(
        "Archivo de modelo",
        "Activo" if clasificador_nubes.RUTA_MODELO_ENTRENADO.exists() else "Pendiente",
    )

    if st.button("🚀 Reentrenar modelo ahora", type="primary"):
        out_tr = clasificador_nubes.entrenar_modelo_con_feedback()
        if out_tr["ok"]:
            st.success(out_tr["mensaje"])
            st.rerun()
        else:
            st.warning(out_tr["mensaje"])

    if entrenamientos_db:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": e["id"],
                        "Fecha": e["creado_en"][:19].replace("T", " "),
                        "Muestras": e["cantidad_muestras"],
                        "Clases": ", ".join(e["clases"]),
                        "CV Accuracy (%)": e["accuracy_cv"] if e["accuracy_cv"] is not None else "—",
                        "Detalle": e["detalle"],
                    }
                    for e in entrenamientos_db
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Aún no se ejecutaron entrenamientos. Marcá feedback en fotos y pulsá **Reentrenar modelo ahora**.")

with tab_guia:
    st.markdown("### Catálogo técnico de géneros nubosos")
    for _, ficha in catalogo_activo.items():
        with st.expander(f"{ficha['nombre_es']} · {ficha['piso']} ({ficha['altitud_km']})"):
            st.markdown(f"**Aspecto:** {ficha['aspecto']}")
            st.markdown(f"**Composición:** {ficha['composicion']}")
            st.markdown(f"**Señal meteorológica:** {ficha['senial_meteorologica']}")
            st.markdown(f"**Evolución:** {ficha['evolucion']}")
            st.markdown(f"**Terreno y relieve:** {ficha['relacion_terreno_geologia']}")
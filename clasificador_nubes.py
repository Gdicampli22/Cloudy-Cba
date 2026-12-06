from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from base_datos import obtener_muestras_entrenamiento, registrar_entrenamiento
from catalogo_nubes import CATALOGO_NUBES

MODELOS_HF_CANDIDATOS = [
    "dima806/cloud_classification",
    "google/vit-base-patch16-224",
]

MODELOS_GEMINI_DISPONIBLES = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]

CLAVES_FEATURE = [
    "brillo_medio",
    "contraste",
    "pct_cielo_azul",
    "densidad_bordes",
    "varianza_bordes",
    "pct_zonas_oscuras",
    "pct_zonas_brillantes",
    "saturacion_media",
    "brillo_sup",
    "brillo_inf",
    "contraste_sup",
    "contraste_inf",
    "bordes_sup",
    "bordes_inf",
    "oscuro_sup",
    "oscuro_inf",
]

RUTA_MODELO_ENTRENADO = Path(__file__).resolve().parent / "modelo_nubes_feedback.joblib"

_HF_CACHE = None
_HF_ESTADO = "no_inicializado"
_HF_MODELO = "Ninguno"


@dataclass
class ResultadoClasificacion:
    clave_nube: str
    etiqueta_modelo: str
    confianza: float
    metodo: str
    alternativas: List[Tuple[str, float]]
    metricas_visuales: Dict[str, float]
    diagnostico_extra: str = ""


def _normalizar_a_catalogo(etiqueta_raw: str) -> str:
    texto = (etiqueta_raw or "").lower().strip()
    if texto in CATALOGO_NUBES:
        return texto

    mapeo = [
        ("cumulonimbus", "Cumulonimbus"),
        ("cumulonimbo", "Cumulonimbus"),
        ("nimbostratus", "Nimbostratus"),
        ("nimboestrato", "Nimbostratus"),
        ("stratocumulus", "Stratocumulus"),
        ("estratocúmulo", "Stratocumulus"),
        ("estratocumulo", "Stratocumulus"),
        ("altocumulus", "Altocumulus"),
        ("altocúmulo", "Altocumulus"),
        ("altocumulo", "Altocumulus"),
        ("altostratus", "Altostratus"),
        ("altoestrato", "Altostratus"),
        ("cumulus", "Cumulus"),
        ("cúmulo", "Cumulus"),
        ("cumulo", "Cumulus"),
        ("stratus", "Stratus"),
        ("estrato", "Stratus"),
        ("cirrus", "Cirrus"),
        ("cirro", "Cirrus"),
        ("cirrostratus", "Cirrus"),
        ("cirrocumulus", "Altocumulus"),
    ]
    for clave, destino in mapeo:
        if clave in texto:
            return destino
    return "Cumulus"


def extraer_metricas_visuales(img: Image.Image) -> Dict[str, float]:
    rgb = img.convert("RGB").resize((256, 256))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    luminancia = 0.299 * r + 0.587 * g + 0.114 * b
    brillo_medio = float(np.mean(luminancia))
    contraste = float(np.std(luminancia))

    cielo_azul = (b > r + 0.08) & (b > g + 0.04) & (luminancia > 0.35)
    pct_cielo = float(np.mean(cielo_azul) * 100.0)

    gx = np.diff(luminancia, axis=1, prepend=luminancia[:, :1])
    gy = np.diff(luminancia, axis=0, prepend=luminancia[:1, :])
    magnitud_borde = np.sqrt(gx**2 + gy**2)
    densidad_bordes = float(np.mean(magnitud_borde))
    varianza_bordes = float(np.var(magnitud_borde))

    pct_oscuro = float(np.mean(luminancia < 0.28) * 100.0)
    pct_brillante = float(np.mean(luminancia > 0.78) * 100.0)

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    saturacion_media = float(
        np.mean(
            np.where(max_c > 1e-5, (max_c - min_c) / np.maximum(max_c, 1e-5), 0.0)
        )
    )

    # Mitad superior (topes/niveles altos) vs mitad inferior (bases/niveles bajos)
    mitad = luminancia.shape[0] // 2
    lum_sup, lum_inf = luminancia[:mitad, :], luminancia[mitad:, :]
    bordes_sup, bordes_inf = magnitud_borde[:mitad, :], magnitud_borde[mitad:, :]

    return {
        "brillo_medio": round(brillo_medio, 4),
        "contraste": round(contraste, 4),
        "pct_cielo_azul": round(pct_cielo, 2),
        "densidad_bordes": round(densidad_bordes, 5),
        "varianza_bordes": round(varianza_bordes, 6),
        "pct_zonas_oscuras": round(pct_oscuro, 2),
        "pct_zonas_brillantes": round(pct_brillante, 2),
        "saturacion_media": round(saturacion_media, 4),
        "brillo_sup": round(float(np.mean(lum_sup)), 4),
        "brillo_inf": round(float(np.mean(lum_inf)), 4),
        "contraste_sup": round(float(np.std(lum_sup)), 4),
        "contraste_inf": round(float(np.std(lum_inf)), 4),
        "bordes_sup": round(float(np.mean(bordes_sup)), 5),
        "bordes_inf": round(float(np.mean(bordes_inf)), 5),
        "oscuro_sup": round(float(np.mean(lum_sup < 0.28) * 100.0), 2),
        "oscuro_inf": round(float(np.mean(lum_inf < 0.28) * 100.0), 2),
    }


def _vector_features(metricas: Dict[str, float]) -> np.ndarray:
    return np.array(
        [float(metricas.get(k, 0.0)) for k in CLAVES_FEATURE], dtype=np.float64
    ).reshape(1, -1)


def _cargar_modelo_entrenado() -> Optional[object]:
    if not RUTA_MODELO_ENTRENADO.exists():
        return None
    try:
        return joblib.load(RUTA_MODELO_ENTRENADO)
    except Exception:
        return None


def entrenar_modelo_con_feedback(db_path: Optional[Path] = None) -> Dict[str, object]:
    """Entrena un clasificador local con todas las muestras corregidas/validadas en SQLite."""
    muestras = (
        obtener_muestras_entrenamiento(db_path)
        if db_path is not None
        else obtener_muestras_entrenamiento()
    )
    if len(muestras) < 3:
        return {
            "ok": False,
            "mensaje": f"Se necesitan al menos 3 fotos con feedback guardado en SQLite (actuales: {len(muestras)}).",
            "muestras": len(muestras),
        }

    X = np.vstack([_vector_features(m["metricas"]) for m in muestras])
    y = np.array([_normalizar_a_catalogo(m["etiqueta_real"]) for m in muestras])
    clases_unicas = sorted(list(set(y.tolist())))

    if len(clases_unicas) < 2:
        return {
            "ok": False,
            "mensaje": f"Se necesitan al menos 2 tipos de nubes distintos con feedback (actualmente solo hay: {', '.join(clases_unicas)}).",
            "muestras": len(muestras),
        }

    n_estimators = 120 if len(muestras) >= 12 else 80
    modelo = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
        ),
    )

    modelo.fit(X, y)

    acc_cv: Optional[float] = None
    min_por_clase = min(list(y).count(c) for c in clases_unicas)
    if len(muestras) >= 6 and min_por_clase >= 2:
        splits = min(5, min_por_clase)
        skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
        scores = cross_val_score(modelo, X, y, cv=skf, scoring="accuracy")
        acc_cv = round(float(np.mean(scores)) * 100.0, 1)

    joblib.dump(modelo, RUTA_MODELO_ENTRENADO)

    detalle = (
        f"RandomForest entrenado con {len(muestras)} muestras y {len(clases_unicas)} clases"
        + (f" · Validación cruzada (CV): {acc_cv}%" if acc_cv is not None else " · Sumá más ejemplos por clase para medir CV")
    )
    if db_path is not None:
        registrar_entrenamiento(
            cantidad_muestras=len(muestras),
            clases=clases_unicas,
            accuracy_cv=acc_cv,
            ruta_modelo=str(RUTA_MODELO_ENTRENADO),
            detalle=detalle,
            db_path=db_path,
        )
    else:
        registrar_entrenamiento(
            cantidad_muestras=len(muestras),
            clases=clases_unicas,
            accuracy_cv=acc_cv,
            ruta_modelo=str(RUTA_MODELO_ENTRENADO),
            detalle=detalle,
        )

    return {
        "ok": True,
        "mensaje": detalle,
        "muestras": len(muestras),
        "clases": clases_unicas,
        "accuracy_cv": acc_cv,
    }


def _predecir_con_modelo_entrenado(
    metricas: Dict[str, float],
) -> Optional[Tuple[str, float, List[Tuple[str, float]]]]:
    modelo = _cargar_modelo_entrenado()
    if modelo is None:
        return None
    try:
        x = _vector_features(metricas)
        pred = _normalizar_a_catalogo(str(modelo.predict(x)[0]))
        if hasattr(modelo, "predict_proba"):
            probs = modelo.predict_proba(x)[0]
            clases = list(modelo.classes_)
            pares = sorted(
                [
                    (_normalizar_a_catalogo(str(c)), round(float(p) * 100.0, 1))
                    for c, p in zip(clases, probs)
                ],
                key=lambda item: item[1],
                reverse=True,
            )
            mejor_c, mejor_p = pares[0]
            return mejor_c, mejor_p, pares[1:4]
        return pred, 75.0, []
    except Exception:
        return None


def _clasificar_heuristico_fisico(
    metricas: Dict[str, float],
) -> Tuple[str, float, List[Tuple[str, float]]]:
    brillo = metricas["brillo_medio"]
    contraste = metricas["contraste"]
    cielo = metricas["pct_cielo_azul"]
    bordes = metricas["densidad_bordes"]
    oscuro = metricas["pct_zonas_oscuras"]
    brillante = metricas["pct_zonas_brillantes"]

    scores: Dict[str, float] = {k: 0.12 for k in CATALOGO_NUBES.keys()}

    if oscuro > 24 and contraste > 0.21:
        scores["Cumulonimbus"] += 0.62
        scores["Nimbostratus"] += 0.24
    elif brillo < 0.42 and contraste < 0.14:
        scores["Stratus"] += 0.52
        scores["Nimbostratus"] += 0.36
    elif cielo > 22 and contraste >= 0.16 and bordes >= 0.034:
        scores["Cumulus"] += 0.58
        scores["Stratocumulus"] += 0.24
    elif bordes < 0.033 and brillo >= 0.45 and brillante >= 12.0:
        scores["Cirrus"] += 0.48
        scores["Altostratus"] += 0.34
    elif contraste < 0.18 and 0.38 <= brillo <= 0.68:
        scores["Altostratus"] += 0.44
        scores["Stratocumulus"] += 0.34
    else:
        scores["Altocumulus"] += 0.44
        scores["Stratocumulus"] += 0.36

    total = sum(scores.values())
    ordenado = sorted(
        ((k, round((v / total) * 100.0, 1)) for k, v in scores.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    mejor_clave, mejor_pct = ordenado[0]
    return mejor_clave, mejor_pct, ordenado[1:4]


def _clasificar_gemini(
    imagen: Image.Image,
    api_key: str,
    modelo_gemini: str,
) -> Optional[Tuple[str, str, float, List[Tuple[str, float]], str]]:
    clave = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not clave:
        return None

    try:
        from google import genai  # type: ignore

        buf = io.BytesIO()
        rgb = imagen.convert("RGB")
        rgb.thumbnail((1280, 1280))
        rgb.save(buf, format="JPEG", quality=88)
        img_bytes = buf.getvalue()

        claves_validas = list(CATALOGO_NUBES.keys())
        prompt = (
            "Sos un meteorólogo y geólogo experto. Analizá la fotografía de nubes y devolvé "
            "ÚNICAMENTE un objeto JSON válido con las claves exactas:\n"
            '{"clave_nube": "<uno de ' + ", ".join(claves_validas) + '>", '
            '"etiqueta_descriptiva": "<nombre técnico en español>", '
            '"confianza_pct": <número entre 0 y 100>, '
            '"alternativas": [{"clave": "<clave_nube>", "pct": <número>}], '
            '"diagnostico_extra": "<observación breve de dinámica atmosférica y relieve>"}'
        )

        client = genai.Client(api_key=clave)
        resp = client.models.generate_content(
            model=modelo_gemini or "gemini-2.5-flash",
            contents=[
                prompt,
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": img_bytes,
                    }
                },
            ],
        )
        texto = (getattr(resp, "text", "") or "").strip()
        if "```" in texto:
            partes = texto.split("```")
            for p in partes:
                limpio = p.strip()
                if limpio.startswith("json"):
                    limpio = limpio[4:].strip()
                if limpio.startswith("{") and limpio.endswith("}"):
                    texto = limpio
                    break

        datos = json.loads(texto)
        clave_nube = _normalizar_a_catalogo(str(datos.get("clave_nube", "Cumulus")))
        etiqueta_desc = str(datos.get("etiqueta_descriptiva") or clave_nube)
        confianza = float(datos.get("confianza_pct", 80.0))
        confianza = round(max(1.0, min(100.0, confianza)), 1)

        alts_raw = datos.get("alternativas") or []
        alternativas: List[Tuple[str, float]] = []
        for a in alts_raw[:3]:
            if isinstance(a, dict):
                c_alt = _normalizar_a_catalogo(str(a.get("clave", "")))
                p_alt = round(max(0.0, min(100.0, float(a.get("pct", 10.0)))), 1)
                if c_alt != clave_nube:
                    alternativas.append((c_alt, p_alt))

        diag_extra = str(datos.get("diagnostico_extra") or "").strip()
        return clave_nube, etiqueta_desc, confianza, alternativas, diag_extra
    except Exception:
        return None


def _obtener_hf_pipeline(on_progress: Optional[Callable[[int, str], None]] = None):
    global _HF_CACHE, _HF_ESTADO, _HF_MODELO

    if _HF_ESTADO == "listo" and _HF_CACHE is not None:
        if on_progress:
            on_progress(35, f"Modelo HF {_HF_MODELO} listo en memoria")
        return _HF_CACHE

    if on_progress:
        on_progress(20, "Cargando clasificador de visión Hugging Face...")

    try:
        from transformers import pipeline  # type: ignore

        for idx, modelo_id in enumerate(MODELOS_HF_CANDIDATOS):
            if on_progress:
                on_progress(24 + idx * 5, f"Verificando {modelo_id}...")
            try:
                clf = pipeline("image-classification", model=modelo_id)
                _HF_CACHE = clf
                _HF_ESTADO = "listo"
                _HF_MODELO = modelo_id
                if on_progress:
                    on_progress(35, f"Modelo {modelo_id} listo")
                return _HF_CACHE
            except Exception:
                continue
    except Exception:
        pass

    _HF_ESTADO = "no_disponible"
    _HF_CACHE = None
    return None


def clasificar_imagen_nube(
    imagen: Image.Image,
    modo: str = "auto",
    gemini_api_key: str = "",
    gemini_model: str = "gemini-2.5-flash",
    on_progress: Optional[Callable[[int, str], None]] = None,
) -> ResultadoClasificacion:
    modo_limpio = (modo or "auto").lower().strip()
    if modo_limpio not in ("auto", "gemini", "entrenado", "rapido", "hf"):
        modo_limpio = "auto"

    if on_progress:
        on_progress(8, "Extrayendo métricas visuales y estructura vertical...")
    metricas = extraer_metricas_visuales(imagen)

    if modo_limpio in ("gemini", "auto"):
        if on_progress:
            on_progress(35, f"Consultando API de Google ({gemini_model})...")
        res_gemini = _clasificar_gemini(imagen, gemini_api_key, gemini_model)
        if res_gemini is not None:
            c_gem, etq_gem, conf_gem, alt_gem, diag_gem = res_gemini
            if on_progress:
                on_progress(100, "Clasificación con Gemini completada")
            return ResultadoClasificacion(
                clave_nube=c_gem,
                etiqueta_modelo=etq_gem,
                confianza=conf_gem,
                metodo=f"Google Gemini API ({gemini_model})",
                alternativas=alt_gem,
                metricas_visuales=metricas,
                diagnostico_extra=diag_gem,
            )
        if modo_limpio == "gemini":
            if on_progress:
                on_progress(
                    55, "Gemini no disponible sin API key válida; usando modelo entrenado/físico..."
                )

    if modo_limpio in ("entrenado", "auto", "gemini"):
        if on_progress:
            on_progress(60, "Evaluando modelo entrenado con tu feedback...")
        pred_ent = _predecir_con_modelo_entrenado(metricas)
        if pred_ent is not None and modo_limpio in ("entrenado", "gemini"):
            c_ent, p_ent, alt_ent = pred_ent
            if on_progress:
                on_progress(100, "Clasificación con modelo entrenado completada")
            return ResultadoClasificacion(
                clave_nube=c_ent,
                etiqueta_modelo=f"Entrenado ({c_ent})",
                confianza=p_ent,
                metodo="Modelo Entrenado con Feedback (SQLite + sklearn)",
                alternativas=alt_ent,
                metricas_visuales=metricas,
            )

    if modo_limpio == "hf":
        clf = _obtener_hf_pipeline(on_progress=on_progress)
        if clf is not None:
            if on_progress:
                on_progress(75, "Clasificando con red neuronal Hugging Face...")
            try:
                preds = clf(imagen.convert("RGB"), top_k=4)
                if preds:
                    top1 = preds[0]
                    c_hf = _normalizar_a_catalogo(str(top1["label"]))
                    conf_hf = round(float(top1["score"]) * 100.0, 1)
                    alts_hf = [
                        (
                            _normalizar_a_catalogo(str(p["label"])),
                            round(float(p["score"]) * 100.0, 1),
                        )
                        for p in preds[1:4]
                    ]
                    if on_progress:
                        on_progress(100, "Clasificación Hugging Face completada")
                    return ResultadoClasificacion(
                        clave_nube=c_hf,
                        etiqueta_modelo=str(top1["label"]),
                        confianza=conf_hf,
                        metodo=f"Hugging Face ({_HF_MODELO})",
                        alternativas=alts_hf,
                        metricas_visuales=metricas,
                    )
            except Exception:
                pass

    if on_progress:
        on_progress(80, "Calculando diagnóstico físico-estructural...")
    pred_ent_auto = _predecir_con_modelo_entrenado(metricas)
    clave_h, pct_h, alt_h = _clasificar_heuristico_fisico(metricas)

    if pred_ent_auto is not None and modo_limpio == "auto":
        c_ent, p_ent, _ = pred_ent_auto
        if on_progress:
            on_progress(100, "Clasificación híbrida completada")
        return ResultadoClasificacion(
            clave_nube=c_ent,
            etiqueta_modelo=f"{c_ent} (refinado por feedback)",
            confianza=p_ent,
            metodo="Modelo Entrenado + Reglas Físicas",
            alternativas=[(clave_h, pct_h)] + alt_h[:2],
            metricas_visuales=metricas,
        )

    if on_progress:
        on_progress(100, "Clasificación física completada")
    return ResultadoClasificacion(
        clave_nube=clave_h,
        etiqueta_modelo=clave_h,
        confianza=pct_h,
        metodo="Análisis Físico-Visual (Local)",
        alternativas=alt_h,
        metricas_visuales=metricas,
    )
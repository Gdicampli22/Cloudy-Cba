from __future__ import annotations

import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

DB_PATH = Path(__file__).resolve().parent / "skylens.db"

LOCALIDADES_INICIALES_AR: List[Dict[str, Any]] = [
    {"provincia": "Córdoba", "localidad": "Bialet Massé", "latitud": -31.3167, "longitud": -64.4667},
    {"provincia": "Córdoba", "localidad": "Villa Parque Síquiman", "latitud": -31.3417, "longitud": -64.4583},
    {"provincia": "Córdoba", "localidad": "Córdoba", "latitud": -31.4201, "longitud": -64.1888},
    {"provincia": "Córdoba", "localidad": "Villa Carlos Paz", "latitud": -31.4241, "longitud": -64.4978},
    {"provincia": "Córdoba", "localidad": "Cosquín", "latitud": -31.2447, "longitud": -64.4658},
    {"provincia": "Córdoba", "localidad": "La Falda", "latitud": -31.0872, "longitud": -64.4889},
    {"provincia": "Córdoba", "localidad": "Alta Gracia", "latitud": -31.6528, "longitud": -64.4283},
    {"provincia": "Córdoba", "localidad": "Río Cuarto", "latitud": -33.1232, "longitud": -64.3493},
    {"provincia": "Córdoba", "localidad": "Villa María", "latitud": -32.4075, "longitud": -63.2406},
    {"provincia": "Buenos Aires", "localidad": "Ciudad Autónoma de Buenos Aires", "latitud": -34.6037, "longitud": -58.3816},
    {"provincia": "Buenos Aires", "localidad": "La Plata", "latitud": -34.9205, "longitud": -57.9536},
    {"provincia": "Buenos Aires", "localidad": "Mar del Plata", "latitud": -38.0055, "longitud": -57.5426},
    {"provincia": "Buenos Aires", "localidad": "Bahía Blanca", "latitud": -38.7196, "longitud": -62.2724},
    {"provincia": "Santa Fe", "localidad": "Rosario", "latitud": -32.9468, "longitud": -60.6393},
    {"provincia": "Santa Fe", "localidad": "Santa Fe", "latitud": -31.6333, "longitud": -60.7000},
    {"provincia": "Mendoza", "localidad": "Mendoza", "latitud": -32.8895, "longitud": -68.8458},
    {"provincia": "Mendoza", "localidad": "San Rafael", "latitud": -34.6177, "longitud": -68.3301},
    {"provincia": "Río Negro", "localidad": "San Carlos de Bariloche", "latitud": -41.1335, "longitud": -71.3103},
    {"provincia": "Salta", "localidad": "Salta", "latitud": -24.7821, "longitud": -65.4232},
    {"provincia": "Jujuy", "localidad": "San Salvador de Jujuy", "latitud": -24.1858, "longitud": -65.2995},
    {"provincia": "Tucumán", "localidad": "San Miguel de Tucumán", "latitud": -26.8083, "longitud": -65.2176},
    {"provincia": "Neuquén", "localidad": "Neuquén", "latitud": -38.9516, "longitud": -68.0591},
    {"provincia": "Chubut", "localidad": "Puerto Madryn", "latitud": -42.7692, "longitud": -65.0385},
    {"provincia": "Santa Cruz", "localidad": "El Calafate", "latitud": -50.3379, "longitud": -72.2648},
    {"provincia": "Tierra del Fuego", "localidad": "Ushuaia", "latitud": -54.8019, "longitud": -68.3030},
    {"provincia": "Entre Ríos", "localidad": "Paraná", "latitud": -31.7319, "longitud": -60.5238},
    {"provincia": "Corrientes", "localidad": "Corrientes", "latitud": -27.4692, "longitud": -58.8306},
    {"provincia": "Misiones", "localidad": "Posadas", "latitud": -27.3671, "longitud": -55.8961},
    {"provincia": "San Luis", "localidad": "San Luis", "latitud": -33.2950, "longitud": -66.3356},
    {"provincia": "San Juan", "localidad": "San Juan", "latitud": -31.5375, "longitud": -68.5364},
    {"provincia": "La Rioja", "localidad": "La Rioja", "latitud": -29.4131, "longitud": -66.8558},
    {"provincia": "Catamarca", "localidad": "San Fernando del Valle de Catamarca", "latitud": -28.4696, "longitud": -65.7852},
    {"provincia": "Santiago del Estero", "localidad": "Santiago del Estero", "latitud": -27.7834, "longitud": -64.2642},
    {"provincia": "Chaco", "localidad": "Resistencia", "latitud": -27.4514, "longitud": -58.9867},
    {"provincia": "Formosa", "localidad": "Formosa", "latitud": -26.1849, "longitud": -58.1731},
    {"provincia": "La Pampa", "localidad": "Santa Rosa", "latitud": -36.6167, "longitud": -64.2833},
]


def _ahora_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conectar(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def inicializar_bd(db_path: Path = DB_PATH) -> None:
    with _conectar(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS configuracion (
                clave TEXT PRIMARY KEY,
                valor TEXT NOT NULL,
                actualizado_en TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analisis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                creado_en TEXT NOT NULL,
                nombre_archivo TEXT NOT NULL,
                peso_kb REAL NOT NULL,
                modo_solicitado TEXT NOT NULL,
                metodo_usado TEXT NOT NULL,
                clave_nube TEXT NOT NULL,
                nombre_nube_es TEXT NOT NULL,
                etiqueta_modelo TEXT NOT NULL,
                confianza_pct REAL NOT NULL,
                alternativas_json TEXT NOT NULL,
                metricas_json TEXT NOT NULL,
                diagnostico_extra TEXT DEFAULT '',
                imagen_blob BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analisis_id INTEGER NOT NULL UNIQUE,
                creado_en TEXT NOT NULL,
                actualizado_en TEXT NOT NULL,
                es_correcta INTEGER NOT NULL,
                etiqueta_real TEXT NOT NULL,
                nota TEXT DEFAULT '',
                FOREIGN KEY (analisis_id) REFERENCES analisis(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS entrenamientos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                creado_en TEXT NOT NULL,
                cantidad_muestras INTEGER NOT NULL,
                clases_json TEXT NOT NULL,
                accuracy_cv REAL,
                ruta_modelo TEXT NOT NULL,
                detalle TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS localidades_argentina (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provincia TEXT NOT NULL,
                localidad TEXT NOT NULL,
                latitud REAL NOT NULL,
                longitud REAL NOT NULL,
                UNIQUE(provincia, localidad)
            );

            CREATE TABLE IF NOT EXISTS predicciones_clima (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                creado_en TEXT NOT NULL,
                localidad TEXT NOT NULL,
                provincia TEXT NOT NULL,
                latitud REAL NOT NULL,
                longitud REAL NOT NULL,
                fecha_objetivo TEXT NOT NULL,
                features_json TEXT NOT NULL,
                estado_predicho TEXT NOT NULL,
                prob_lluvia_pred REAL NOT NULL,
                temp_max_pred REAL NOT NULL,
                acerto INTEGER,
                estado_real TEXT DEFAULT '',
                lluvia_real_mm REAL,
                temp_max_real REAL,
                verificado_en TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS entrenamientos_clima (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                creado_en TEXT NOT NULL,
                localidad TEXT NOT NULL,
                cantidad_muestras INTEGER NOT NULL,
                accuracy_score REAL,
                detalle TEXT DEFAULT ''
            );
            """
        )

        for item in LOCALIDADES_INICIALES_AR:
            conn.execute(
                """
                INSERT OR IGNORE INTO localidades_argentina (provincia, localidad, latitud, longitud)
                VALUES (?, ?, ?, ?)
                """,
                (item["provincia"], item["localidad"], float(item["latitud"]), float(item["longitud"])),
            )
        conn.commit()


def guardar_localidad_argentina(
    provincia: str,
    localidad: str,
    latitud: float,
    longitud: float,
    db_path: Path = DB_PATH,
) -> None:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        conn.execute(
            """
            INSERT INTO localidades_argentina (provincia, localidad, latitud, longitud)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(provincia, localidad) DO UPDATE SET
                latitud = excluded.latitud,
                longitud = excluded.longitud
            """,
            (provincia.strip(), localidad.strip(), float(latitud), float(longitud)),
        )
        conn.commit()


def listar_provincias_argentina(db_path: Path = DB_PATH) -> List[str]:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        filas = conn.execute(
            "SELECT DISTINCT provincia FROM localidades_argentina ORDER BY provincia ASC"
        ).fetchall()
    return [str(r["provincia"]) for r in filas]


def buscar_localidades_bd(
    filtro_texto: str = "",
    provincia: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    inicializar_bd(db_path)
    query = "SELECT id, provincia, localidad, latitud, longitud FROM localidades_argentina WHERE 1=1"
    params: List[Any] = []
    if provincia and provincia != "Todas":
        query += " AND provincia = ?"
        params.append(provincia)
    texto = (filtro_texto or "").strip()
    if texto:
        query += " AND (LOWER(localidad) LIKE ? OR LOWER(provincia) LIKE ?)"
        patron = f"%{texto.lower()}%"
        params.extend([patron, patron])
    query += " ORDER BY provincia ASC, localidad ASC"

    with _conectar(db_path) as conn:
        filas = conn.execute(query, params).fetchall()

    salida: List[Dict[str, Any]] = []
    for r in filas:
        loc = str(r["localidad"])
        prov = str(r["provincia"])
        salida.append(
            {
                "id": int(r["id"]),
                "etiqueta": f"{loc}, {prov}",
                "localidad": loc,
                "provincia": prov,
                "latitud": float(r["latitud"]),
                "longitud": float(r["longitud"]),
            }
        )
    return salida


def guardar_config(clave: str, valor: str, db_path: Path = DB_PATH) -> None:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        conn.execute(
            """
            INSERT INTO configuracion (clave, valor, actualizado_en)
            VALUES (?, ?, ?)
            ON CONFLICT(clave) DO UPDATE SET
                valor = excluded.valor,
                actualizado_en = excluded.actualizado_en
            """,
            (clave, valor, _ahora_iso()),
        )
        conn.commit()


def obtener_config(clave: str, default: str = "", db_path: Path = DB_PATH) -> str:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        fila = conn.execute(
            "SELECT valor FROM configuracion WHERE clave = ?", (clave,)
        ).fetchone()
        return str(fila["valor"]) if fila else default


def _imagen_a_jpeg_bytes(imagen: Image.Image) -> bytes:
    copia = imagen.convert("RGB")
    copia.thumbnail((1024, 1024))
    buf = io.BytesIO()
    copia.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def guardar_analisis(
    nombre_archivo: str,
    peso_kb: float,
    modo_solicitado: str,
    metodo_usado: str,
    clave_nube: str,
    nombre_nube_es: str,
    etiqueta_modelo: str,
    confianza_pct: float,
    alternativas: List[tuple],
    metricas: Dict[str, float],
    imagen: Image.Image,
    diagnostico_extra: str = "",
    db_path: Path = DB_PATH,
) -> int:
    inicializar_bd(db_path)
    blob = _imagen_a_jpeg_bytes(imagen)
    with _conectar(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analisis (
                creado_en, nombre_archivo, peso_kb, modo_solicitado, metodo_usado,
                clave_nube, nombre_nube_es, etiqueta_modelo, confianza_pct,
                alternativas_json, metricas_json, diagnostico_extra, imagen_blob
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _ahora_iso(),
                nombre_archivo,
                float(peso_kb),
                modo_solicitado,
                metodo_usado,
                clave_nube,
                nombre_nube_es,
                etiqueta_modelo,
                float(confianza_pct),
                json.dumps(alternativas, ensure_ascii=False),
                json.dumps(metricas, ensure_ascii=False),
                diagnostico_extra,
                blob,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def guardar_feedback(
    analisis_id: int,
    es_correcta: bool,
    etiqueta_real: str,
    nota: str = "",
    db_path: Path = DB_PATH,
) -> None:
    inicializar_bd(db_path)
    ahora = _ahora_iso()
    with _conectar(db_path) as conn:
        conn.execute(
            """
            INSERT INTO feedback (
                analisis_id, creado_en, actualizado_en, es_correcta, etiqueta_real, nota
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(analisis_id) DO UPDATE SET
                actualizado_en = excluded.actualizado_en,
                es_correcta = excluded.es_correcta,
                etiqueta_real = excluded.etiqueta_real,
                nota = excluded.nota
            """,
            (
                int(analisis_id),
                ahora,
                ahora,
                1 if es_correcta else 0,
                etiqueta_real,
                nota.strip(),
            ),
        )
        conn.commit()


def registrar_entrenamiento(
    cantidad_muestras: int,
    clases: List[str],
    accuracy_cv: Optional[float],
    ruta_modelo: str,
    detalle: str = "",
    db_path: Path = DB_PATH,
) -> int:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO entrenamientos (
                creado_en, cantidad_muestras, clases_json, accuracy_cv, ruta_modelo, detalle
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                _ahora_iso(),
                int(cantidad_muestras),
                json.dumps(clases, ensure_ascii=False),
                accuracy_cv,
                ruta_modelo,
                detalle,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def listar_analisis_con_feedback(
    limite: int = 200, db_path: Path = DB_PATH
) -> List[Dict[str, Any]]:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        filas = conn.execute(
            """
            SELECT
                a.id, a.creado_en, a.nombre_archivo, a.peso_kb, a.modo_solicitado,
                a.metodo_usado, a.clave_nube, a.nombre_nube_es, a.etiqueta_modelo,
                a.confianza_pct, a.alternativas_json, a.metricas_json,
                a.diagnostico_extra, a.imagen_blob,
                f.es_correcta, f.etiqueta_real, f.nota AS feedback_nota
            FROM analisis a
            LEFT JOIN feedback f ON f.analisis_id = a.id
            ORDER BY a.id DESC
            LIMIT ?
            """,
            (int(limite),),
        ).fetchall()

    salida: List[Dict[str, Any]] = []
    for r in filas:
        item = dict(r)
        item["alternativas"] = json.loads(item.pop("alternativas_json") or "[]")
        item["metricas"] = json.loads(item.pop("metricas_json") or "{}")
        salida.append(item)
    return salida


def obtener_muestras_entrenamiento(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        filas = conn.execute(
            """
            SELECT a.id, a.metricas_json, a.clave_nube, f.es_correcta, f.etiqueta_real
            FROM analisis a
            INNER JOIN feedback f ON f.analisis_id = a.id
            ORDER BY a.id ASC
            """
        ).fetchall()

    muestras: List[Dict[str, Any]] = []
    for r in filas:
        metricas = json.loads(r["metricas_json"] or "{}")
        if not metricas:
            continue
        etiqueta_final = (
            r["clave_nube"] if int(r["es_correcta"]) == 1 else r["etiqueta_real"]
        )
        muestras.append(
            {
                "analisis_id": int(r["id"]),
                "metricas": metricas,
                "etiqueta_real": etiqueta_final,
            }
        )
    return muestras


def listar_entrenamientos(limite: int = 30, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        filas = conn.execute(
            """
            SELECT id, creado_en, cantidad_muestras, clases_json, accuracy_cv, ruta_modelo, detalle
            FROM entrenamientos
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limite),),
        ).fetchall()
    out = []
    for r in filas:
        d = dict(r)
        d["clases"] = json.loads(d.pop("clases_json") or "[]")
        out.append(d)
    return out


def guardar_prediccion_clima(
    localidad: str,
    provincia: str,
    latitud: float,
    longitud: float,
    fecha_objetivo: str,
    features: Dict[str, float],
    estado_predicho: str,
    prob_lluvia_pred: float,
    temp_max_pred: float,
    db_path: Path = DB_PATH,
) -> int:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predicciones_clima (
                creado_en, localidad, provincia, latitud, longitud, fecha_objetivo,
                features_json, estado_predicho, prob_lluvia_pred, temp_max_pred
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _ahora_iso(),
                localidad,
                provincia,
                float(latitud),
                float(longitud),
                fecha_objetivo,
                json.dumps(features, ensure_ascii=False),
                estado_predicho,
                float(prob_lluvia_pred),
                float(temp_max_pred),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def verificar_prediccion_clima(
    prediccion_id: int,
    acerto: bool,
    estado_real: str,
    lluvia_real_mm: Optional[float],
    temp_max_real: Optional[float],
    db_path: Path = DB_PATH,
) -> None:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        conn.execute(
            """
            UPDATE predicciones_clima
            SET acerto = ?,
                estado_real = ?,
                lluvia_real_mm = ?,
                temp_max_real = ?,
                verificado_en = ?
            WHERE id = ?
            """,
            (
                1 if acerto else 0,
                estado_real,
                lluvia_real_mm,
                temp_max_real,
                _ahora_iso(),
                int(prediccion_id),
            ),
        )
        conn.commit()


def listar_predicciones_clima(
    limite: int = 100, db_path: Path = DB_PATH
) -> List[Dict[str, Any]]:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        filas = conn.execute(
            """
            SELECT
                id, creado_en, localidad, provincia, latitud, longitud, fecha_objetivo,
                features_json, estado_predicho, prob_lluvia_pred, temp_max_pred,
                acerto, estado_real, lluvia_real_mm, temp_max_real, verificado_en
            FROM predicciones_clima
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limite),),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in filas:
        item = dict(r)
        item["features"] = json.loads(item.pop("features_json") or "{}")
        out.append(item)
    return out


def obtener_muestras_clima_verificadas(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        filas = conn.execute(
            """
            SELECT id, features_json, acerto, estado_predicho, estado_real
            FROM predicciones_clima
            WHERE acerto IS NOT NULL
            ORDER BY id ASC
            """
        ).fetchall()
    muestras: List[Dict[str, Any]] = []
    for r in filas:
        feats = json.loads(r["features_json"] or "{}")
        if not feats:
            continue
        etiqueta = (
            r["estado_predicho"]
            if int(r["acerto"]) == 1
            else (r["estado_real"] or r["estado_predicho"])
        )
        muestras.append({"id": int(r["id"]), "features": feats, "etiqueta": etiqueta})
    return muestras


def registrar_entrenamiento_clima(
    localidad: str,
    cantidad_muestras: int,
    accuracy_score_val: Optional[float],
    detalle: str = "",
    db_path: Path = DB_PATH,
) -> int:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO entrenamientos_clima (
                creado_en, localidad, cantidad_muestras, accuracy_score, detalle
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                _ahora_iso(),
                localidad,
                int(cantidad_muestras),
                accuracy_score_val,
                detalle,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def listar_entrenamientos_clima(
    limite: int = 25, db_path: Path = DB_PATH
) -> List[Dict[str, Any]]:
    inicializar_bd(db_path)
    with _conectar(db_path) as conn:
        filas = conn.execute(
            """
            SELECT id, creado_en, localidad, cantidad_muestras, accuracy_score, detalle
            FROM entrenamientos_clima
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limite),),
        ).fetchall()
    return [dict(r) for r in filas]
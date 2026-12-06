from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from base_datos import registrar_entrenamiento
from catalogo_nubes import CATALOGO_NUBES
from clasificador_nubes import CLAVES_FEATURE, RUTA_MODELO_ENTRENADO, extraer_metricas_visuales

MAPEO_CCSN: Dict[str, str] = {
    "ac": "Altocumulus",
    "as": "Altostratus",
    "cb": "Cumulonimbus",
    "cc": "Altocumulus",
    "ci": "Cirrus",
    "cs": "Cirrus",
    "ct": "Cirrus",
    "cu": "Cumulus",
    "ns": "Nimbostratus",
    "sc": "Stratocumulus",
    "st": "Stratus",
}


def _detectar_clase_desde_ruta(ruta_relativa: str) -> Optional[str]:
    partes = [p.strip().lower() for p in Path(ruta_relativa).parts if p.strip()]
    for parte in partes:
        if parte in MAPEO_CCSN:
            destino = MAPEO_CCSN[parte]
            return destino if destino in CATALOGO_NUBES else None
    nombre = Path(ruta_relativa).stem.lower()
    if "-" in nombre:
        prefijo = nombre.split("-", 1)[0].strip()
        if prefijo in MAPEO_CCSN:
            destino = MAPEO_CCSN[prefijo]
            return destino if destino in CATALOGO_NUBES else None
    return None


def _metricas_a_vector(metricas: Dict[str, float]) -> np.ndarray:
    return np.array([float(metricas.get(k, 0.0)) for k in CLAVES_FEATURE], dtype=np.float64)


def cargar_dataset_desde_zip(
    ruta_zip: Path, max_por_clase: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    conteo_clase: Dict[str, int] = {}

    with zipfile.ZipFile(ruta_zip, "r") as zf:
        nombres = [
            n
            for n in zf.namelist()
            if not n.endswith("/") and n.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
        for nombre in nombres:
            clase = _detectar_clase_desde_ruta(nombre)
            if not clase:
                continue
            actual = conteo_clase.get(clase, 0)
            if max_por_clase is not None and actual >= max_por_clase:
                continue
            try:
                raw = zf.read(nombre)
                with Image.open(io.BytesIO(raw)) as img:
                    metricas = extraer_metricas_visuales(img)
                X_list.append(_metricas_a_vector(metricas))
                y_list.append(clase)
                conteo_clase[clase] = actual + 1
            except Exception:
                continue

    if not X_list:
        raise RuntimeError(f"No se pudieron cargar imágenes válidas desde {ruta_zip}")

    return np.vstack(X_list), np.array(y_list), conteo_clase


def cargar_dataset_desde_carpeta(
    ruta_carpeta: Path, max_por_clase: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    conteo_clase: Dict[str, int] = {}

    archivos = [
        p
        for p in ruta_carpeta.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    ]
    for ruta_img in archivos:
        rel = str(ruta_img.relative_to(ruta_carpeta))
        clase = _detectar_clase_desde_ruta(rel)
        if not clase:
            continue
        actual = conteo_clase.get(clase, 0)
        if max_por_clase is not None and actual >= max_por_clase:
            continue
        try:
            with Image.open(ruta_img) as img:
                metricas = extraer_metricas_visuales(img)
            X_list.append(_metricas_a_vector(metricas))
            y_list.append(clase)
            conteo_clase[clase] = actual + 1
        except Exception:
            continue

    if not X_list:
        raise RuntimeError(f"No se pudieron cargar imágenes válidas desde {ruta_carpeta}")

    return np.vstack(X_list), np.array(y_list), conteo_clase


def entrenar_y_guardar(
    fuente: Path,
    salida_modelo: Path = RUTA_MODELO_ENTRENADO,
    test_size: float = 0.2,
    max_por_clase: Optional[int] = None,
) -> None:
    if not fuente.exists():
        raise FileNotFoundError(f"No existe la ruta: {fuente}")

    if fuente.is_file() and fuente.suffix.lower() == ".zip":
        X, y, conteo = cargar_dataset_desde_zip(fuente, max_por_clase=max_por_clase)
    elif fuente.is_dir():
        X, y, conteo = cargar_dataset_desde_carpeta(fuente, max_por_clase=max_por_clase)
    else:
        raise ValueError("La fuente debe ser un archivo .zip o una carpeta con imágenes.")

    print("Imágenes cargadas por clase:")
    for k, v in sorted(conteo.items()):
        print(f"  - {k}: {v}")
    print(f"Total muestras: {len(y)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )

    modelo = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=15,
        random_state=42,
    )
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    acc = round(float(accuracy_score(y_test, y_pred)) * 100.0, 2)
    print(f"\nAccuracy en validación ({int(test_size * 100)}%): {acc}%")
    print("\nReporte por clase:")
    print(classification_report(y_test, y_pred, zero_division=0))

    salida_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, salida_modelo)
    print(f"Modelo guardado en: {salida_modelo}")

    clases_unicas = sorted(list(set(y.tolist())))
    registrar_entrenamiento(
        cantidad_muestras=int(len(y)),
        clases=clases_unicas,
        accuracy_cv=acc,
        ruta_modelo=str(salida_modelo),
        detalle=f"Dataset CCSN_v2 ({fuente.name}) · Test Accuracy: {acc}%",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena el clasificador de nubes con CCSN_v2 (.zip o carpeta) y lo guarda en disco."
    )
    parser.add_argument(
        "fuente",
        type=Path,
        help="Ruta a 'archive (3).zip' o a la carpeta 'CCSN_v2'",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=RUTA_MODELO_ENTRENADO,
        help="Ruta de salida del modelo .joblib",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporción de validación (por defecto 0.2)",
    )
    parser.add_argument(
        "--max-por-clase",
        type=int,
        default=None,
        help="Límite opcional de imágenes por clase para pruebas rápidas",
    )
    args = parser.parse_args()
    entrenar_y_guardar(
        fuente=args.fuente,
        salida_modelo=args.salida,
        test_size=args.test_size,
        max_por_clase=args.max_por_clase,
    )


if __name__ == "__main__":
    main()
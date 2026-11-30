from collections import Counter
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from feature_extractor import FEATURE_NAMES, FeatureExtractor
from landmarks_test import EYE_CONNECTIONS, FACE_CONNECTIONS, HAND_CONNECTIONS, draw_connections


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
PROCESSED = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results"
CLASSES = ("energia", "rayos", "hielo", "transformacion", "neutral")
SESSIONS = ("S01", "S02", "S03", "S04", "S05")
METADATA = ("nombre", "ruta_relativa", "clase", "participante", "sesion")


def read_metadata():
    rows, duplicates = {}, set()
    with (RAW / "metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(METADATA).issubset(reader.fieldnames or ()):
            raise ValueError("metadata.csv no contiene todas las columnas requeridas.")
        for row in reader:
            relative = (row["ruta_relativa"] or "").replace("\\", "/")
            if relative in rows:
                duplicates.add(relative)
            rows[relative] = {field: row[field] for field in METADATA}
            rows[relative]["ruta_relativa"] = relative
    return rows, duplicates


def quality_reason(label, extraction):
    needs_hand = label in ("energia", "rayos") and not extraction.hands
    needs_face = label in ("rayos", "hielo", "transformacion") and extraction.face is None
    if needs_hand and needs_face:
        return "falta_mano_y_rostro"
    if needs_hand:
        return "falta_mano"
    if needs_face:
        return "falta_rostro"
    return ""


def new_detection_counts():
    return dict(evaluadas=0, con_manos=0, con_rostro=0, con_manos_y_rostro=0, sin_manos_ni_rostro=0)


def count_detections(counts, extraction):
    hands, face = bool(extraction.hands), extraction.face is not None
    counts["evaluadas"] += 1
    counts["con_manos"] += hands
    counts["con_rostro"] += face
    counts["con_manos_y_rostro"] += hands and face
    counts["sin_manos_ni_rostro"] += not hands and not face


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_comparison(label, frame, extraction):
    overlay = frame.copy()
    for hand in extraction.hands:
        points = [tuple(point) for point in np.rint(hand[:, :2]).astype(int)]
        draw_connections(overlay, points, HAND_CONNECTIONS, (0, 235, 0))
        for point in points:
            cv2.circle(overlay, point, 3, (0, 235, 0), -1)
    if extraction.face is not None:
        points = [tuple(point) for point in np.rint(extraction.face).astype(int)]
        for point in points:
            cv2.circle(overlay, point, 1, (220, 220, 220), -1)
        draw_connections(overlay, points, EYE_CONNECTIONS, (255, 255, 0))
        draw_connections(overlay, points, FACE_CONNECTIONS.FACE_LANDMARKS_LIPS, (96, 96, 255))
        for temple in (127, 356):
            cv2.circle(overlay, points[temple], 4, (0, 200, 255), -1)

    comparison = np.hstack((frame, overlay))
    comparison = cv2.copyMakeBorder(comparison, 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 30, 27))
    width = frame.shape[1]
    captions = (f"{label} | Original", "Landmarks" if extraction.hands or extraction.face is not None else "Sin detecciones")
    for x, caption in zip((12, width + 12), captions):
        cv2.putText(comparison, caption, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    target = RESULTS / f"comparacion_{label}.jpg"
    success, encoded = cv2.imencode(".jpg", comparison)
    if not success:
        raise OSError(f"No se pudo codificar {target.name}.")
    target.write_bytes(encoded.tobytes())
    return target.relative_to(ROOT).as_posix()


def preprocess():
    rows, duplicates = read_metadata()
    images = sorted(path for path in RAW.rglob("*") if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg"))
    if not images:
        raise ValueError("No hay imágenes JPG en el dataset.")

    valid, rejected, examples = [], [], {}
    original_by_class = Counter()
    valid_by_class, valid_by_session, rejected_by_class = Counter(), Counter(), Counter()
    quality_by_class = Counter()
    detections = {label: new_detection_counts() for label in CLASSES}
    valid_detections = {label: new_detection_counts() for label in CLASSES}
    found_paths = set()

    with FeatureExtractor() as extractor:
        for index, path in enumerate(images, 1):
            relative = path.relative_to(ROOT).as_posix()
            label = path.relative_to(RAW).parts[0]
            found_paths.add(relative)
            original_by_class[label] += 1
            row = rows.get(relative)
            metadata = dict(nombre=path.name, ruta_relativa=relative, clase=label,
                            participante=(row or {}).get("participante", ""), sesion=(row or {}).get("sesion", ""))
            reason, detail = "", ""
            if row is None:
                reason = "sin_metadatos"
            elif relative in duplicates or label not in CLASSES or row != metadata or not metadata["participante"] or metadata["sesion"] not in SESSIONS:
                reason = "metadatos_invalidos"
            else:
                try:
                    data = np.fromfile(path, dtype=np.uint8)
                    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
                except (OSError, cv2.error) as error:
                    frame, detail = None, str(error)
                if frame is None:
                    reason = "imagen_ilegible"
                else:
                    try:
                        extraction = extractor.extract(frame)
                    except (ValueError, RuntimeError, cv2.error) as error:
                        reason, detail = "error_extraccion", str(error)
                    else:
                        count_detections(detections[label], extraction)
                        reason = quality_reason(label, extraction)
                        if reason:
                            quality_by_class[label] += 1
                        else:
                            valid.append(metadata | extraction.features)
                            valid_by_class[label] += 1
                            valid_by_session[metadata["sesion"]] += 1
                            count_detections(valid_detections[label], extraction)
                        score = (not reason, len(extraction.hands) + int(extraction.face is not None))
                        if label not in examples or score > examples[label][0]:
                            examples[label] = (score, relative, frame, extraction)

            if reason:
                rejected.append(metadata | {"motivo": reason, "detalle": detail})
                rejected_by_class[label] += 1
            if index % 50 == 0 or index == len(images):
                print(f"{index}/{len(images)} revisadas | válidas: {len(valid)} | descartadas: {len(rejected)}", flush=True)

    comparisons, evidence_errors = {}, {}
    for label, (score, source, frame, extraction) in examples.items():
        try:
            output = write_comparison(label, frame, extraction)
        except (OSError, cv2.error) as error:
            evidence_errors[label] = str(error)
        else:
            comparisons[label] = {"archivo": output, "original": source, "imagen_valida": score[0]}

    reasons = Counter(row["motivo"] for row in rejected)
    report = {
        "imagenes_originales": len(images),
        "imagenes_validas": len(valid),
        "imagenes_descartadas": len(rejected),
        "originales_por_clase": dict(original_by_class),
        "validas_por_clase": {label: valid_by_class[label] for label in CLASSES},
        "descartadas_por_clase": {label: rejected_by_class[label] for label in (*CLASSES, *(original_by_class.keys() - set(CLASSES)))},
        "validas_por_sesion": {session: valid_by_session[session] for session in SESSIONS},
        "numero_caracteristicas": len(FEATURE_NAMES),
        "detecciones": {key: sum(counts[key] for counts in detections.values()) for key in new_detection_counts()},
        "detecciones_por_clase_antes_del_filtro": detections,
        "detecciones_por_clase_en_validas": valid_detections,
        "filtrado": {
            "descartadas_por_deteccion_insuficiente": {label: quality_by_class[label] for label in CLASSES},
            "tasa_valida_por_clase": {
                label: round(valid_by_class[label] / original_by_class[label], 4) if original_by_class[label] else None
                for label in CLASSES
            },
            "riesgo": (
                "El filtro exige detecciones distintas según la clase. Condiciona la presencia de manos o rostro "
                "en las filas válidas, puede acentuar diferencias por calidad de imagen y producir atajos para "
                "el modelo. Las tablas permiten comparar la presencia antes y después del filtro."
            ),
        },
        "errores": {
            "motivos_de_descarte": dict(reasons),
            "rutas_en_metadata_sin_imagen": sorted(rows.keys() - found_paths),
            "rutas_duplicadas_en_metadata": sorted(duplicates),
            "evidencias": evidence_errors,
        },
        "evidencias": comparisons,
    }
    write_csv(PROCESSED / "features.csv", (*METADATA, *FEATURE_NAMES), valid)
    write_csv(RESULTS / "rejected_images.csv", (*METADATA, "motivo", "detalle"), rejected)
    (RESULTS / "preprocessing_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    try:
        preprocess()
    except (OSError, ValueError, RuntimeError, csv.Error, cv2.error) as error:
        print(f"No se pudo completar el preprocesamiento: {error}", file=sys.stderr)
        raise SystemExit(1)

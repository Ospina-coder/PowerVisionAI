from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version
from time import perf_counter

import cv2
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)

from feature_extractor import FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CLASSES = ("energia", "rayos", "hielo", "transformacion", "neutral")
LABELS = ("Energía", "Rayos", "Hielo", "Transformación", "Neutral")
DISPLAY = dict(zip(CLASSES, LABELS))
METADATA = ("nombre", "ruta_relativa", "clase", "participante", "sesion")
SESSIONS = {"entrenamiento": ("S01", "S02", "S03"), "validacion": ("S04",), "prueba": ("S05",)}
SPLIT_LABELS = ("Entrenamiento · S01–S03", "Validación · S04", "Prueba · S05")
BASE_PARAMS = dict(
    n_estimators=200, max_depth=None, min_samples_split=4, min_samples_leaf=2,
    max_features="sqrt", criterion="gini", class_weight="balanced", random_state=42, n_jobs=-1,
)
CANDIDATES = (
    ("Base", {}),
    ("Profundidad 12", {"max_depth": 12}),
    ("350 árboles · profundidad 18", {"n_estimators": 350, "max_depth": 18}),
)
COLORS = ("#2463a0", "#087e83", "#a4502d")


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def distribution(frame):
    return {name: int(count) for name, count in frame["clase"].value_counts().reindex(CLASSES, fill_value=0).items()}


def image_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(RAW) or not path.is_file():
        raise ValueError(f"Ruta de imagen inválida: {relative}")
    return path


def load_dataset():
    path = ROOT / "dataset" / "processed" / "features.csv"
    data = pd.read_csv(path, dtype=dict.fromkeys(METADATA, str))
    report = json.loads((RESULTS / "preprocessing_report.json").read_text(encoding="utf-8"))
    raw_data = pd.read_csv(RAW / "metadata.csv", dtype=str)
    # La lista del extractor define las entradas. Solo esas columnas llegan al modelo.
    if len(FEATURE_NAMES) != 187 or tuple(data.columns) != (*METADATA, *FEATURE_NAMES):
        raise ValueError("Las columnas no coinciden con las 187 características del extractor.")
    features = data.loc[:, FEATURE_NAMES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Hay características NaN o infinitas.")
    sessions = sum(SESSIONS.values(), ())
    if set(data["sesion"]) != set(sessions) or set(data["clase"]) != set(CLASSES):
        raise ValueError("Las clases o sesiones difieren de lo esperado.")
    if set(data["participante"]) != {"P01"} or set(raw_data["participante"]) != {"P01"}:
        raise ValueError("El dataset debe contener solo muestras de P01.")
    by_session = pd.crosstab(data["sesion"], data["clase"]).reindex(index=sessions, columns=CLASSES)
    if (by_session == 0).any().any():
        raise ValueError("Alguna sesión carece de muestras válidas de una clase.")
    if len(data) != report["imagenes_validas"] or len(raw_data) != report["imagenes_originales"]:
        raise ValueError("El conteo de los CSV difiere del reporte de preprocesamiento.")
    if report["numero_caracteristicas"] != len(FEATURE_NAMES):
        raise ValueError("El reporte de preprocesamiento tiene otra cantidad de características.")
    if distribution(data) != report["validas_por_clase"] or by_session.sum(axis=1).to_dict() != report["validas_por_sesion"]:
        raise ValueError("Las distribuciones no coinciden con el reporte de preprocesamiento.")
    if (data.loc[:, METADATA].isna().any().any() or data["nombre"].duplicated().any()
            or data["ruta_relativa"].duplicated().any() or raw_data["ruta_relativa"].duplicated().any()):
        raise ValueError("Hay identificadores de imágenes repetidos o incompletos.")
    index = data["ruta_relativa"].tolist()
    raw_index = raw_data.set_index("ruta_relativa")
    if not data.set_index("ruta_relativa")[["nombre", "clase", "participante", "sesion"]].equals(
        raw_index.reindex(index)[["nombre", "clase", "participante", "sesion"]]
    ):
        raise ValueError("Los metadatos de las muestras válidas difieren del registro original.")

    # También busca copias idénticas con nombres distintos en sesiones diferentes.
    hashes = {}
    for row in data.itertuples(index=False):
        path = image_path(row.ruta_relativa)
        fingerprint = sha256(path.read_bytes()).digest()
        if hashes.setdefault(fingerprint, row.sesion) != row.sesion:
            raise ValueError(f"Hay imágenes idénticas en más de una sesión: {row.nombre}.")

    if not features["manos_presentes"].isin((0, 1)).all():
        raise ValueError("La variable manos_presentes debe ser binaria.")
    hand_counts = features["manos_presentes"].groupby(data["clase"]).sum()
    hands = {
        label: {"detectadas": int(hand_counts[label]), "validas": int(by_session[label].sum()),
                "proporcion": float(hand_counts[label] / by_session[label].sum())}
        for label in CLASSES
    }
    print(f"{len(data)} imágenes válidas de {len(raw_data)} | {features.shape[1]} características finitas.", flush=True)
    print(by_session.to_string(), flush=True)
    print("Presencia de manos:", {label: f"{row['detectadas']}/{row['validas']}" for label, row in hands.items()}, flush=True)
    return data, features, raw_data, by_session, hands


def train_and_select(features, targets, train, validation):
    comparisons = []
    for name, changes in CANDIDATES:
        params = BASE_PARAMS | changes
        model = RandomForestClassifier(**params)
        started = perf_counter()
        model.fit(features.loc[train], targets.loc[train])
        elapsed = perf_counter() - started
        train_f1 = f1_score(targets.loc[train], model.predict(features.loc[train]), labels=CLASSES, average="macro", zero_division=0)
        validation_f1 = f1_score(
            targets.loc[validation], model.predict(features.loc[validation]), labels=CLASSES, average="macro", zero_division=0,
        )
        comparisons.append(dict(
            nombre=name, hiperparametros=params, f1_macro_entrenamiento=float(train_f1),
            f1_macro_validacion=float(validation_f1), ajuste_segundos=elapsed,
        ))
        print(f"{name} | F1 macro entrenamiento {train_f1:.4f} | validación {validation_f1:.4f}", flush=True)
    # En caso de empate, conserva la primera configuración de la lista.
    winner = max(comparisons, key=lambda item: item["f1_macro_validacion"])
    return winner, comparisons


def evaluate(model, test_features, test_rows):
    started = perf_counter()
    probabilities = model.predict_proba(test_features)
    best = probabilities.argmax(axis=1)
    predicted = model.classes_[best]
    milliseconds = (perf_counter() - started) * 1000 / len(test_rows)
    actual = test_rows["clase"]
    precision, recall, f1, supports = precision_recall_fscore_support(actual, predicted, labels=CLASSES, zero_division=0)
    per_class = pd.DataFrame(dict(clase=CLASSES, precision=precision, recall=recall, f1_score=f1, support=supports))
    matrix = confusion_matrix(actual, predicted, labels=CLASSES)
    metrics = dict(
        accuracy=float(accuracy_score(actual, predicted)),
        balanced_accuracy=float(balanced_accuracy_score(actual, predicted)),
        f1_macro=float(f1_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0)),
        f1_weighted=float(f1_score(actual, predicted, labels=CLASSES, average="weighted", zero_division=0)),
        por_clase=per_class.to_dict(orient="records"),
        matriz_confusion=matrix.tolist(),
        orden_matriz=list(CLASSES),
        prediccion_promedio_ms_por_muestra_en_lote=milliseconds,
    )
    predictions = test_rows.loc[:, METADATA].rename(columns={"clase": "clase_real"}).assign(
        clase_predicha=predicted, probabilidad_estimada=probabilities[np.arange(len(best)), best],
        acierto=actual.to_numpy() == predicted,
    )
    return metrics, per_class, matrix, predictions


def save_figure(figure, name):
    figure.savefig(RESULTS / name, dpi=240, facecolor=figure.get_facecolor())
    plt.close(figure)


def style_axis(axis, grid="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color="#dde5ec", linewidth=0.7)


def plot_confusion(matrix, normalized=False):
    figure, axis = plt.subplots(figsize=(7.6, 5.9), layout="constrained")
    values = matrix / matrix.sum(axis=1, keepdims=True) if normalized else matrix
    image = axis.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalized else values.max())
    figure.colorbar(image, ax=axis, shrink=0.83, label="Proporción por clase real" if normalized else "Imágenes")
    axis.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), xticklabels=LABELS,
             yticklabels=LABELS, xlabel="Clase predicha", ylabel="Clase real",
             title="Matriz de confusión normalizada · S05" if normalized else "Matriz de confusión · S05")
    axis.tick_params(axis="x", labelrotation=21)
    for (row, column), value in np.ndenumerate(values):
        axis.text(column, row, f"{value:.1%}" if normalized else str(value), ha="center", va="center",
                  color="white" if value > image.norm.vmax * 0.55 else "#142c44", weight="bold")
    save_figure(figure, "confusion_matrix_normalized.png" if normalized else "confusion_matrix.png")


def plot_grouped(values, column_titles, categories, title, ylabel, filename, percentage=False):
    figure, axis = plt.subplots(figsize=(9.2, 5.1), layout="constrained")
    x = np.arange(len(categories))
    width = 0.24
    for index, label in enumerate(column_titles):
        bars = axis.bar(x + (index - (len(column_titles) - 1) / 2) * width, values[:, index], width,
                        color=COLORS[index], label=label)
        axis.bar_label(bars, fmt="%.2f" if percentage else "%.0f", padding=2, fontsize=8)
    axis.set(xticks=x, xticklabels=categories, ylabel=ylabel, title=title,
             ylim=(0, 1.12 if percentage else values.max() * 1.18))
    axis.legend(loc="upper center", ncols=len(column_titles), bbox_to_anchor=(0.5, -0.10), frameon=False)
    style_axis(axis)
    save_figure(figure, filename)


def plot_importance(importance):
    figure, axis = plt.subplots(figsize=(9.0, 6.0), layout="constrained")
    top = importance.head(15).iloc[::-1]
    bars = axis.barh(top["caracteristica"], top["importancia"], color=COLORS[0])
    axis.bar_label(bars, fmt="%.3f", padding=4, fontsize=8)
    axis.set(title="15 características con mayor importancia", xlabel="Disminución media de impureza",
             xlim=(0, top["importancia"].max() * 1.19))
    style_axis(axis, grid="x")
    save_figure(figure, "feature_importance.png")


def plot_examples(predictions):
    errors = predictions.loc[~predictions["acierto"]].sort_values("probabilidad_estimada", ascending=False, kind="stable")
    correct = predictions.loc[predictions["acierto"]].sort_values("probabilidad_estimada", ascending=False, kind="stable")
    diverse_errors = errors.drop_duplicates(["clase_real", "clase_predicha"])
    chosen_errors = pd.concat([diverse_errors, errors.loc[~errors.index.isin(diverse_errors.index)]]).head(4)
    diverse_correct = correct.drop_duplicates("clase_real")
    chosen_correct = pd.concat([diverse_correct, correct.loc[~correct.index.isin(diverse_correct.index)]])
    chosen = pd.concat([chosen_errors, chosen_correct]).head(8)
    figure, axes = plt.subplots(2, 4, figsize=(13.0, 7.4), layout="constrained")
    figure.suptitle("PowerVision AI · Ejemplos de predicción en S05", fontsize=17, weight="bold")
    for axis in axes.flat:
        axis.axis("off")
    for axis, row in zip(axes.flat, chosen.itertuples()):
        image = cv2.imdecode(np.fromfile(image_path(row.ruta_relativa), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"No se pudo abrir la imagen de evidencia {row.nombre}.")
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(
            f"Real: {DISPLAY[row.clase_real]}\nPredicha: {DISPLAY[row.clase_predicha]}\n"
            f"{'Acierto' if row.acierto else 'Error'} · Prob. estimada: {row.probabilidad_estimada:.1%}",
            color="#14544c" if row.acierto else "#9a3d22", fontsize=9, loc="left", pad=8,
        )
    save_figure(figure, "prediction_examples.jpg")
    return chosen["nombre"].tolist()


def main():
    matplotlib.use("Agg")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "figure.facecolor": "#f5f8fc", "axes.facecolor": "#ffffff",
        "text.color": "#132c45", "axes.labelcolor": "#132c45", "axes.titleweight": "bold",
        "xtick.color": "#30475d", "ytick.color": "#30475d",
    })
    data, features, raw_data, by_session, hands = load_dataset()
    split = {name: data["sesion"].isin(sessions) for name, sessions in SESSIONS.items()}
    if not pd.DataFrame(split).sum(axis=1).eq(1).all():
        raise ValueError("Hay muestras sin asignar o presentes en más de un conjunto.")
    by_split = {name: dict(sesiones=SESSIONS[name], total=int(mask.sum()), por_clase=distribution(data.loc[mask]))
                for name, mask in split.items()}
    print("Separación por sesiones:", {name: item["total"] for name, item in by_split.items()}, flush=True)
    train, validation, test = (split[name] for name in SESSIONS)
    winner, comparisons = train_and_select(features, data["clase"], train, validation)

    # S05 se evalúa con el modelo definitivo. Los candidatos solo usan S01–S04.
    model = RandomForestClassifier(**winner["hiperparametros"])
    development = train | validation
    started = perf_counter()
    model.fit(features.loc[development], data.loc[development, "clase"])
    final_training_seconds = perf_counter() - started
    model_path = MODELS / "random_forest.joblib"
    joblib.dump(model, model_path)
    reloaded = joblib.load(model_path)
    reference = features.loc[validation]
    if not (np.array_equal(model.predict(reference), reloaded.predict(reference))
            and np.allclose(model.predict_proba(reference), reloaded.predict_proba(reference), rtol=0, atol=1e-12)):
        raise ValueError("El modelo recargado difiere en las predicciones de verificación.")
    metrics, per_class, matrix, predictions = evaluate(reloaded, features.loc[test], data.loc[test])
    original_test = raw_data.loc[raw_data["sesion"].isin(SESSIONS["prueba"])]
    coverage = dict(
        originales=len(original_test), validas=int(test.sum()), descartadas=len(original_test) - int(test.sum()),
        proporcion=float(test.sum() / len(original_test)),
        originales_por_clase=distribution(original_test), validas_por_clase=by_split["prueba"]["por_clase"],
    )
    importance = pd.DataFrame(dict(caracteristica=FEATURE_NAMES, importancia=reloaded.feature_importances_))
    importance = importance.sort_values("importancia", ascending=False, kind="stable")
    split_rows = data.loc[:, METADATA].copy()
    split_rows["conjunto"] = pd.DataFrame(split).idxmax(axis=1)

    versions = {package: version(package) for package in (
        "scikit-learn", "numpy", "scipy", "pandas", "joblib", "matplotlib", "opencv-contrib-python", "mediapipe",
    )}
    versions["python"] = python_version()
    write_json(MODELS / "model_metadata.json", dict(
        algoritmo="RandomForestClassifier", clases=reloaded.classes_.tolist(), caracteristicas=list(FEATURE_NAMES),
        hiperparametros=reloaded.get_params(), versiones=versions,
    ))
    per_class.to_csv(RESULTS / "classification_report.csv", index=False, encoding="utf-8")
    predictions.to_csv(RESULTS / "test_predictions.csv", index=False, encoding="utf-8")
    importance.to_csv(RESULTS / "feature_importance.csv", index=False, encoding="utf-8")
    split_rows.to_csv(RESULTS / "data_split.csv", index=False, encoding="utf-8")

    plot_confusion(matrix)
    plot_confusion(matrix, normalized=True)
    plot_grouped(per_class[["precision", "recall", "f1_score"]].to_numpy(), ("Precisión", "Recall", "F1"),
                 LABELS, "Métricas por clase · Prueba S05", "Puntuación", "classification_metrics.png", percentage=True)
    plot_importance(importance)
    plot_grouped(np.column_stack([list(item["por_clase"].values()) for item in by_split.values()]),
                 SPLIT_LABELS, LABELS, "Imágenes válidas por clase y conjunto", "Imágenes", "class_distribution.png")
    plot_grouped(np.array([[item["f1_macro_entrenamiento"], item["f1_macro_validacion"]] for item in comparisons]),
                 ("Entrenamiento · S01–S03", "Validación · S04"), [item["nombre"] for item in comparisons],
                 "Comparación de configuraciones", "F1 macro", "hyperparameter_comparison.png", percentage=True)
    shown_examples = plot_examples(predictions)
    confusion_pairs = sorted(
        (dict(real=CLASSES[row], predicha=CLASSES[column], cantidad=int(value))
         for (row, column), value in np.ndenumerate(matrix) if row != column and value),
        key=lambda item: -item["cantidad"],
    )
    write_json(RESULTS / "training_report.json", dict(
        dataset=dict(
            originales=len(raw_data), validas=len(data), caracteristicas=len(FEATURE_NAMES), participante="P01",
            validas_por_sesion_y_clase=by_session.to_dict(orient="index"), manos_detectadas_por_clase=hands,
        ),
        conjuntos=by_split, seleccion=dict(criterio="F1 macro en S04", configuraciones=comparisons, ganadora=winner["nombre"]),
        entrenamiento_definitivo=dict(
            sesiones=SESSIONS["entrenamiento"] + SESSIONS["validacion"], muestras=int(development.sum()),
            ajuste_segundos=final_training_seconds, recarga_verificada_en="S04",
        ),
        prueba_final=dict(**metrics, cobertura_preprocesamiento=coverage, confusiones=confusion_pairs, ejemplos=shown_examples),
        importancia_principales=importance.head(15).to_dict(orient="records"),
    ))
    print(f"Modelo definitivo: {winner['nombre']} | Ajuste: {final_training_seconds:.3f} s | S05: "
          f"accuracy {metrics['accuracy']:.4f}, F1 macro {metrics['f1_macro']:.4f} | "
          f"Cobertura {coverage['validas']}/{coverage['originales']}", flush=True)


if __name__ == "__main__":
    main()

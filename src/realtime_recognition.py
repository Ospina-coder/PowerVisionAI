from collections import deque
from dataclasses import dataclass
import json
import sys
from time import perf_counter

import cv2
import joblib
import numpy as np
import pandas as pd

from effects.energy import EnergyEffect
from effects.ice import IceEffect
from effects.lightning import LightningEffect
from effects.transformation import TransformationEffect
from feature_extractor import FEATURE_NAMES, MODELS_DIR, Extraction, FeatureExtractor, vision
from landmarks_test import FACE_CONNECTIONS, HAND_CONNECTIONS, draw_connections


WINDOW_NAME = "PowerVision AI - Reconocimiento en vivo"
LABELS = {
    "energia": "Energia", "rayos": "Rayos", "hielo": "Hielo",
    "transformacion": "Transformacion", "neutral": "Neutral",
}
# Confianza mínima y segundos continuos para confirmar cada predicción.
GESTURE_RULES = {
    "energia": (0.80, 0.30), "rayos": (0.70, 0.30), "hielo": (0.80, 0.50),
    "transformacion": (0.85, 2.00), "neutral": (0.80, 0.20),
}
PROBABILITY_WINDOW = 0.18
MAX_FRAME_GAP = 0.50
VIDEO_WIDTH, VIDEO_HEIGHT = 640, 480
FEATURE_KEYS = frozenset(FEATURE_NAMES)
LEFT_EYE = FACE_CONNECTIONS.FACE_LANDMARKS_LEFT_EYE
RIGHT_EYE = FACE_CONNECTIONS.FACE_LANDMARKS_RIGHT_EYE
FACE_OVAL = FACE_CONNECTIONS.FACE_LANDMARKS_FACE_OVAL


@dataclass
class Decision:
    instant: str
    confidence: float
    stable: str | None
    active: str | None
    progress: float


def anatomy_allows(label, has_hand, has_face):
    # Estas comprobaciones habilitan la activación. La clase la decide el bosque.
    needs_hand = label in ("energia", "rayos")
    needs_face = label in ("rayos", "hielo", "transformacion")
    return (not needs_hand or has_hand) and (not needs_face or has_face)


class Stabilizer:
    def __init__(self, classes, rules=None, window=PROBABILITY_WINDOW):
        self.classes = classes
        self.rules = GESTURE_RULES if rules is None else rules
        self.window = window
        self.history = deque()
        self.candidate = None
        self.candidate_since = 0.0

    def update(self, probabilities, now, has_hand, has_face):
        if self.history and now - self.history[-1][0] > MAX_FRAME_GAP:
            self.history.clear()
            self.candidate = None
        self.history.append((now, probabilities))
        while self.history[0][0] < now - self.window:
            self.history.popleft()
        average = np.mean([sample for _, sample in self.history], axis=0)
        index = int(np.argmax(probabilities))
        instant = self.classes[index]
        confidence = float(probabilities[index])
        minimum, duration = self.rules[instant]

        # Una caída instantánea, otro candidato o la pérdida anatómica reinician la espera.
        eligible = (
            index == int(np.argmax(average))
            and confidence >= minimum and average[index] + 1e-12 >= minimum
            and anatomy_allows(instant, has_hand, has_face)
        )
        if not eligible:
            self.candidate = None
            return Decision(instant, confidence, None, None, 0.0)
        if instant != self.candidate:
            self.candidate = instant
            self.candidate_since = now
        elapsed = now - self.candidate_since
        stable = instant if elapsed + 1e-12 >= duration else None
        active = stable if stable != "neutral" else None
        progress = 1.0 if stable else elapsed / duration
        return Decision(instant, confidence, stable, active, progress if instant != "neutral" else 0.0)


@dataclass
class RecognitionFrame:
    landmarks: Extraction
    probabilities: dict[str, float]
    decision: Decision

    def effect_points(self):
        """Puntos flotantes en píxeles del cuadro en espejo, sin repetir la detección."""
        face = self.landmarks.face

        def segments(connections):
            return [(face[edge.start], face[edge.end]) for edge in connections]

        return {
            "manos": [{"indice": hand[8, :2], "medio": hand[12, :2]} for hand in self.landmarks.hands],
            "rostro": None if face is None else {
                "sienes": face[[127, 356]],
                "centro_boca": (face[13] + face[14]) / 2,
                "contorno_ojo_izquierdo": segments(LEFT_EYE),
                "contorno_ojo_derecho": segments(RIGHT_EYE),
                "contorno_rostro": segments(FACE_OVAL),
            },
        }


class RealtimeRecognizer:
    def __init__(self, model, features, classes, extractor):
        self.model = model
        self.features = features
        self.classes = classes
        self.extractor = extractor
        self.stabilizer = Stabilizer(classes)
        self.origin = None
        self.last_timestamp = -1

    def recognize(self, frame, now):
        if self.origin is None:
            self.origin = now
        timestamp = max(self.last_timestamp + 1, int((now - self.origin) * 1000))
        self.last_timestamp = timestamp
        landmarks = self.extractor.extract(frame, timestamp_ms=timestamp)
        if landmarks.features.keys() != FEATURE_KEYS:
            raise ValueError("El extractor produjo un conjunto de características incompatible.")
        values = np.array([landmarks.features[key] for key in self.features], dtype=np.float64)
        if values.shape != (len(self.features),):
            raise ValueError("El extractor debe producir un solo valor por característica.")
        if not np.isfinite(values).all():
            raise ValueError("El extractor produjo características no finitas.")
        row = pd.DataFrame(values.reshape(1, -1), columns=self.features)
        probabilities = self.model.predict_proba(row)[0]
        decision = self.stabilizer.update(probabilities, now, bool(landmarks.hands), landmarks.face is not None)
        return RecognitionFrame(landmarks, dict(zip(self.classes, probabilities)), decision)


def load_classifier():
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "random_forest.joblib")
    features = tuple(metadata["caracteristicas"])
    classes = tuple(metadata["clases"])
    if not (len(features) == 187 == model.n_features_in_
            and features == FEATURE_NAMES == tuple(model.feature_names_in_)):
        raise ValueError("El modelo, sus metadatos y el extractor no coinciden en las 187 características.")
    if classes != tuple(model.classes_) or set(classes) != LABELS.keys():
        raise ValueError("Las clases del modelo no coinciden con los metadatos del proyecto.")
    # Una fila por cuadro. Evita el costo de iniciar trabajo paralelo para cada predicción.
    model.set_params(n_jobs=1)
    return model, features, classes


def draw_landmarks(frame, landmarks):
    for hand in landmarks.hands:
        points = [tuple(point) for point in np.rint(hand[:, :2]).astype(int)]
        draw_connections(frame, points, HAND_CONNECTIONS, (110, 232, 121))
        for point in points:
            cv2.circle(frame, point, 2, (110, 232, 121), -1)
    if landmarks.face is not None:
        points = [tuple(point) for point in np.rint(landmarks.face).astype(int)]
        draw_connections(frame, points, FACE_OVAL, (170, 205, 235))
        draw_connections(frame, points, LEFT_EYE, (240, 210, 125))
        draw_connections(frame, points, RIGHT_EYE, (240, 210, 125))
        draw_connections(frame, points, FACE_CONNECTIONS.FACE_LANDMARKS_LIPS, (145, 115, 255))


def draw_preview(frame, result, show_landmarks, diagnostics, fps, started, effects_enabled=True):
    if not diagnostics:
        if show_landmarks:
            draw_landmarks(frame, result.landmarks)
        return frame

    panel_width = 348
    preview = np.full((VIDEO_HEIGHT, VIDEO_WIDTH + panel_width, 3), (24, 18, 14), dtype=np.uint8)
    height, width = frame.shape[:2]
    x, y = (VIDEO_WIDTH - width) // 2, (VIDEO_HEIGHT - height) // 2
    preview[y:y + height, x:x + width] = frame
    if show_landmarks:
        draw_landmarks(preview[y:y + height, x:x + width], result.landmarks)

    panel = preview[:, VIDEO_WIDTH:]
    panel[:] = (39, 30, 23)
    accent = (209, 220, 112)
    muted = (195, 180, 164)
    bright = (247, 243, 237)

    def text(value, px, py, scale=0.52, color=bright, weight=1):
        cv2.putText(panel, value, (px, py), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)

    def bar(left, top, right, height, value, color):
        cv2.rectangle(panel, (left, top), (right, top + height), (70, 53, 44), -1)
        if value > 0:
            cv2.rectangle(panel, (left, top), (left + round((right - left) * value), top + height), color, -1)

    decision = result.decision
    text("PowerVision AI", 17, 34, 0.89, accent, 2)
    text(f"Instantanea: {LABELS[decision.instant]}  {decision.confidence:.0%}", 17, 69)
    text(f"Estabilizada: {LABELS.get(decision.stable, 'Sin confirmar')}", 17, 94)
    text(f"Poder activo: {LABELS.get(decision.active, 'Ninguno')}", 17, 123, 0.59, accent, 2)
    text(f"Activacion  {int(decision.progress * 100)}%", 17, 150, 0.45, muted)
    bar(17, 159, 330, 6, decision.progress, accent)

    text("Probabilidades del modelo", 17, 194, 0.57, bright, 2)
    for index, (label, name) in enumerate(LABELS.items()):
        row = 223 + index * 27
        probability = result.probabilities[label]
        color = accent if label == decision.instant else muted
        text(name, 17, row, 0.49, color)
        bar(146, row - 9, 275, 6, probability, color)
        text(f"{probability:.0%}", 289, row, 0.46, color)

    cv2.line(panel, (17, 354), (330, 354), (74, 58, 48), 1)
    text(f"L Landmarks {'SI' if show_landmarks else 'NO'}    D Diagnostico", 17, 439, 0.45, muted)
    text(f"E Efectos {'SI' if effects_enabled else 'NO'}    Q / ESC Salir", 17, 461, 0.45, muted)
    face = "Si" if result.landmarks.face is not None else "No"
    text(f"Manos: {len(result.landmarks.hands)}   Rostro: {face}   FPS: {fps:.1f}", 17, 381, 0.48)
    latency = (perf_counter() - started) * 1000
    text(f"Latencia de procesamiento: {latency:.1f} ms", 17, 405, 0.46)
    return preview


def show_video(camera, recognizer):
    show_landmarks, diagnostics = False, True
    effects_enabled = True
    energy = EnergyEffect()
    lightning = LightningEffect()
    ice = IceEffect()
    transformation = TransformationEffect()
    shown_power = None
    frames, fps = 0, 0.0
    fps_start = perf_counter()
    while True:
        started = perf_counter()
        received, frame = camera.read()
        if not received or frame is None or not frame.size:
            print("No se pudo leer el video de la cámara principal.", file=sys.stderr)
            return 1
        observed_at = perf_counter()
        height, width = frame.shape[:2]
        scale = min(VIDEO_WIDTH / width, VIDEO_HEIGHT / height)
        if scale < 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frame = cv2.flip(frame, 1)
        result = recognizer.recognize(frame, observed_at)
        if effects_enabled:
            active = result.decision.active
            # Al cambiar de poder, solo se renderiza el nuevo. Sin gesto se permite el fundido.
            if active is not None and active != shown_power:
                energy.reset()
                lightning.reset()
                ice.reset()
                transformation.reset()
                shown_power = active
            if shown_power == "energia":
                energy.render(frame, result.landmarks.hands, active=active == "energia", now=observed_at)
            elif shown_power == "rayos":
                lightning.render(frame, result.landmarks.face, active=active == "rayos", now=observed_at)
            elif shown_power == "hielo":
                ice.render(frame, result.landmarks.face, active=active == "hielo", now=observed_at)
            elif shown_power == "transformacion":
                transformation.render(frame, result.landmarks.face, active=active == "transformacion", now=observed_at)

        frames += 1
        now = perf_counter()
        elapsed = now - fps_start
        if elapsed >= 0.5:
            fps = frames / elapsed
            frames, fps_start = 0, now
        preview = draw_preview(frame, result, show_landmarks, diagnostics, fps, started, effects_enabled)
        cv2.imshow(WINDOW_NAME, preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            return 0
        if key in (ord("l"), ord("L")):
            show_landmarks = not show_landmarks
        elif key in (ord("d"), ord("D")):
            diagnostics = not diagnostics
        elif key in (ord("e"), ord("E")):
            effects_enabled = not effects_enabled
            energy.reset()
            lightning.reset()
            ice.reset()
            transformation.reset()
            shown_power = None


def main():
    camera = None
    try:
        model, features, classes = load_classifier()
        with FeatureExtractor(mode=vision.RunningMode.VIDEO) as extractor:
            camera = cv2.VideoCapture()
            if not camera.open(0):
                print("No se pudo acceder a la cámara principal.", file=sys.stderr)
                return 1
            # Reutiliza la configuración de cámara probada en modo de baja resolución.
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT)
            return show_video(camera, RealtimeRecognizer(model, features, classes, extractor))
    except (OSError, ValueError, KeyError, AttributeError, RuntimeError, cv2.error) as error:
        print(f"No se pudo completar el reconocimiento: {error}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())

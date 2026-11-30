from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DIGITS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
HAND_COORDS = tuple(f"p{i:02d}_{axis}" for i in range(1, 21) for axis in "xyz")
FINGER_FEATURES = tuple(
    f"{name}_{metric}" for name in DIGITS
    for metric in ("angulo_proximal", "angulo_distal", "extension", "punta_muneca")
)
TEMPLE_FEATURES = tuple(
    f"{digit}_sien_{side}" for digit in ("index", "middle") for side in ("a", "b")
)
FACE_FEATURES = (
    "boca_apertura", "boca_ancho", "boca_apertura_ancho", "labio_superior_grosor",
    "labio_inferior_grosor", "labios_altura_ancho", "boca_apertura_lateral_media",
    "boca_asimetria_apertura", "boca_comisuras_altura", "boca_comisuras_asimetria",
    "sien_a_boca", "sien_b_boca",
)
EPSILON = 1e-6


@dataclass
class Extraction:
    features: dict[str, float]
    hands: list[np.ndarray]
    face: np.ndarray | None


def distance(first, second):
    return float(np.linalg.norm(first - second))


def angle(first, center, last):
    left, right = first - center, last - center
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    if scale <= EPSILON:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(left, right) / scale, -1, 1))))


def hand_scale(hand):
    return (distance(hand[0], hand[9]) + distance(hand[5], hand[17])) / 2


def hand_features(hand, face):
    values = dict.fromkeys(
        ("presente", *HAND_COORDS, *FINGER_FEATURES, "index_middle_distancia", *TEMPLE_FEATURES), 0.0,
    )
    if hand is None:
        return values

    scale = hand_scale(hand)
    local = (hand - hand[0]) / scale
    values["presente"] = 1.0
    values.update(zip(HAND_COORDS, local[1:].ravel().tolist()))
    for name, indices in DIGITS.items():
        a, b, c, d = local[list(indices)]
        length = distance(a, b) + distance(b, c) + distance(c, d)
        values[f"{name}_angulo_proximal"] = angle(a, b, c)
        values[f"{name}_angulo_distal"] = angle(b, c, d)
        values[f"{name}_extension"] = distance(a, d) / max(length, EPSILON)
        values[f"{name}_punta_muneca"] = float(np.linalg.norm(d))
    values["index_middle_distancia"] = distance(local[8], local[12])

    # Las profundidades de mano y rostro tienen orígenes distintos. Compara solo x e y.
    if face is not None:
        width = distance(face[127], face[356])
        for digit, tip in (("index", 8), ("middle", 12)):
            for side, temple in (("a", 127), ("b", 356)):
                values[f"{digit}_sien_{side}"] = distance(hand[tip, :2], face[temple]) / width
    return values


def face_features(face):
    values = dict.fromkeys(("presente", *FACE_FEATURES), 0.0)
    if face is None:
        return values

    width = distance(face[127], face[356])
    # Mide la apertura y la altura en un eje vertical que gira con la cabeza.
    axis = (face[152] - face[10])
    axis /= max(float(np.linalg.norm(axis)), EPSILON)
    opening = abs(float(np.dot(face[14] - face[13], axis)))
    mouth_width = distance(face[61], face[291])
    left_opening = abs(float(np.dot(face[178] - face[81], axis)))
    right_opening = abs(float(np.dot(face[402] - face[311], axis)))
    mouth_center = (face[13] + face[14]) / 2
    left_height = float(np.dot(face[61] - mouth_center, axis))
    right_height = float(np.dot(face[291] - mouth_center, axis))
    values.update(
        presente=1.0,
        boca_apertura=opening / width,
        boca_ancho=mouth_width / width,
        boca_apertura_ancho=opening / max(mouth_width, EPSILON),
        labio_superior_grosor=distance(face[0], face[13]) / width,
        labio_inferior_grosor=distance(face[17], face[14]) / width,
        labios_altura_ancho=distance(face[0], face[17]) / max(mouth_width, EPSILON),
        boca_apertura_lateral_media=(left_opening + right_opening) / (2 * width),
        boca_asimetria_apertura=abs(left_opening - right_opening) / width,
        boca_comisuras_altura=(left_height + right_height) / (2 * width),
        boca_comisuras_asimetria=abs(left_height - right_height) / width,
        sien_a_boca=distance(face[127], mouth_center) / width,
        sien_b_boca=distance(face[356], mouth_center) / width,
    )
    return values


def build_features(hands, face):
    values = {"manos_presentes": float(bool(hands)), "manos_cantidad": float(len(hands))}
    for index in range(2):
        hand = hands[index] if index < len(hands) else None
        values.update({f"mano_{index + 1}_{name}": value for name, value in hand_features(hand, face).items()})
    values.update({f"rostro_{name}": value for name, value in face_features(face).items()})
    if not np.isfinite(tuple(values.values())).all():
        raise ValueError("La geometría produjo características no finitas.")
    return values


FEATURE_NAMES = tuple(build_features([], None))


class FeatureExtractor:
    """Reutiliza los modelos para imágenes BGR o video, con el mismo esquema numérico."""

    def __init__(self, mode=vision.RunningMode.IMAGE, models_dir=MODELS_DIR):
        if mode not in (vision.RunningMode.IMAGE, vision.RunningMode.VIDEO):
            raise ValueError("Utiliza modo IMAGE o VIDEO.")
        self.mode = mode
        self.models_dir = Path(models_dir)

    def __enter__(self):
        self.last_timestamp = -1
        with ExitStack() as opening:
            hand_options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.models_dir / "hand_landmarker.task")),
                running_mode=self.mode, num_hands=2,
            )
            face_options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.models_dir / "face_landmarker.task")),
                running_mode=self.mode, num_faces=1,
            )
            self.hand_detector = opening.enter_context(vision.HandLandmarker.create_from_options(hand_options))
            self.face_detector = opening.enter_context(vision.FaceLandmarker.create_from_options(face_options))
            self.resources = opening.pop_all()
        return self

    def __exit__(self, *exc):
        return self.resources.__exit__(*exc)

    def extract(self, bgr, timestamp_ms=None):
        """Extrae una fila y sus landmarks en píxeles, sin cambiar el espejo de la imagen."""
        height, width = bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.mode == vision.RunningMode.VIDEO:
            if timestamp_ms is None or timestamp_ms <= self.last_timestamp:
                raise ValueError("VIDEO requiere timestamps estrictamente crecientes en milisegundos.")
            self.last_timestamp = timestamp_ms
            hand_result = self.hand_detector.detect_for_video(image, timestamp_ms)
            face_result = self.face_detector.detect_for_video(image, timestamp_ms)
        else:
            hand_result = self.hand_detector.detect(image)
            face_result = self.face_detector.detect(image)

        # MediaPipe normaliza x y z con el ancho, e y con el alto de la imagen.
        hands = []
        for landmarks in hand_result.hand_landmarks:
            points = np.array([(p.x * width, p.y * height, p.z * width) for p in landmarks])
            if points.shape == (21, 3) and np.isfinite(points).all() and hand_scale(points) > EPSILON:
                hands.append(points)
        # Orden por muñeca de izquierda a derecha en la imagen. Una sola mano ocupa la primera ranura.
        hands.sort(key=lambda points: tuple(points.ravel()))
        face = None
        if face_result.face_landmarks:
            candidate = np.array([(p.x * width, p.y * height) for p in face_result.face_landmarks[0]])
            if len(candidate) >= 468 and np.isfinite(candidate).all() and distance(candidate[127], candidate[356]) > EPSILON:
                face = candidate
        return Extraction(build_features(hands, face), hands, face)

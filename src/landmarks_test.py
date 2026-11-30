import argparse
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision


WINDOW_NAME = "PowerVision AI - Landmarks Test"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS
FACE_CONNECTIONS = vision.FaceLandmarksConnections
EYE_CONNECTIONS = (
    *FACE_CONNECTIONS.FACE_LANDMARKS_LEFT_EYE,
    *FACE_CONNECTIONS.FACE_LANDMARKS_RIGHT_EYE,
)
GREEN = (0, 255, 0)


def pixel_points(frame, landmarks):
    height, width = frame.shape[:2]
    return [(int(point.x * width), int(point.y * height)) for point in landmarks]


def draw_connections(frame, points, connections, color):
    for connection in connections:
        cv2.line(frame, points[connection.start], points[connection.end], color, 2)


def show_video(camera, hand_detector, face_detector, low_res):
    start = fps_start = perf_counter_ns()
    timestamp_ms = -1
    frames = 0
    fps = "--"

    while True:
        received, frame = camera.read()
        if not received:
            print("No se pudo leer el video de la cámara principal.", file=sys.stderr)
            return 1

        # Limita el tamaño conservando la proporción si la cámara ignora la solicitud.
        if low_res:
            height, width = frame.shape[:2]
            scale = min(640 / width, 480 / height)
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Ambos detectores reciben el mismo instante, siempre mayor que el anterior.
        timestamp_ms = max(timestamp_ms + 1, (perf_counter_ns() - start) // 1_000_000)
        hands = hand_detector.detect_for_video(image, timestamp_ms).hand_landmarks
        faces = face_detector.detect_for_video(image, timestamp_ms).face_landmarks

        for hand in hands:
            points = pixel_points(frame, hand)
            draw_connections(frame, points, HAND_CONNECTIONS, GREEN)
            for point in points:
                cv2.circle(frame, point, 3, GREEN, -1)

        for face in faces:
            points = pixel_points(frame, face)
            for point in points:
                cv2.circle(frame, point, 1, (210, 210, 210), -1)
            draw_connections(frame, points, EYE_CONNECTIONS, (255, 255, 0))
            draw_connections(frame, points, FACE_CONNECTIONS.FACE_LANDMARKS_LIPS, (96, 96, 255))

        frames += 1
        now = perf_counter_ns()
        elapsed = (now - fps_start) / 1_000_000_000
        if elapsed >= 0.5:
            fps = f"{frames / elapsed:.1f}"
            frames = 0
            fps_start = now

        status = f"Manos: {len(hands)} | Rostro: {'Si' if faces else 'No'} | FPS: {fps}"
        cv2.putText(frame, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return 0


def main():
    parser = argparse.ArgumentParser(description="Prueba de manos y rostro con la cámara web.")
    parser.add_argument("--low-res", action="store_true", help="Limita el video a 640 x 480.")
    args = parser.parse_args()

    hand_path = MODELS_DIR / "hand_landmarker.task"
    face_path = MODELS_DIR / "face_landmarker.task"
    for path in (hand_path, face_path):
        if not path.is_file():
            print(f"No se encontró el modelo: {path}", file=sys.stderr)
            return 1

    hand_options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hand_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    face_options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(face_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )

    camera = cv2.VideoCapture()
    try:
        if not camera.open(0):
            print("No se pudo acceder a la cámara principal.", file=sys.stderr)
            return 1

        # Conserva la apertura de cámara y la negociación de resolución de camera_test.py.
        width, height = (640, 480) if args.low_res else (1280, 720)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        with (
            vision.HandLandmarker.create_from_options(hand_options) as hand_detector,
            vision.FaceLandmarker.create_from_options(face_options) as face_detector,
        ):
            return show_video(camera, hand_detector, face_detector, args.low_res)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())

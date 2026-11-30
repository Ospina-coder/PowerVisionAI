import sys
from time import perf_counter

import cv2


WINDOW_NAME = "PowerVision AI - Camera Test"


def main():
    camera = cv2.VideoCapture()
    try:
        if not camera.open(0):
            print("No se pudo acceder a la cámara principal.", file=sys.stderr)
            return 1

        # Solicita 720p y acepta la resolución que entregue la cámara.
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        fps_label = "FPS: --"
        frames = 0
        start = perf_counter()

        while True:
            received, frame = camera.read()
            if not received:
                print("No se pudo leer el video de la cámara principal.", file=sys.stderr)
                return 1

            # Estima los FPS a partir de los cuadros recibidos en cada intervalo.
            frames += 1
            now = perf_counter()
            elapsed = now - start
            if elapsed >= 0.5:
                fps_label = f"FPS: {frames / elapsed:.1f}"
                frames = 0
                start = now

            frame = cv2.flip(frame, 1)
            cv2.putText(
                frame, fps_label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2, cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return 0
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())

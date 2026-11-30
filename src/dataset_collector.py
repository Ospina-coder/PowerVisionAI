import argparse
import csv
from collections import Counter
from datetime import datetime
from math import ceil
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WINDOW_NAME = "PowerVision AI - Captura de dataset"
CLASSES = ("energia", "rayos", "hielo", "transformacion", "neutral")
SUPPLEMENTAL_TARGETS = {"neutral": 20, "hielo": 5, "transformacion": 5}
SESSIONS = tuple(f"S{number:02d}" for number in range(1, 6))
PARTICIPANT = "P01"
SESSION_TARGET = 40
COUNTDOWN_SECONDS = 3
CAPTURE_INTERVAL = 0.5
METADATA_FIELDS = ("nombre", "ruta_relativa", "clase", "participante", "sesion", "fecha_captura")
CLASS_KEYS = dict(zip(map(ord, "12345"), CLASSES))
# HighGUI Win32 devuelve el código de la tecla de función desplazado 16 bits.
SESSION_KEYS = {(0x70 + index) << 16: session for index, session in enumerate(SESSIONS)}


class Dataset:
    def __init__(self, root, supplemental=False):
        self.root = root
        self.raw = root / "dataset" / "raw"
        self.metadata = self.raw / "metadata.csv"
        self.supplemental = supplemental
        self.targets = SUPPLEMENTAL_TARGETS if supplemental else dict.fromkeys(CLASSES, SESSION_TARGET)
        self.counts = Counter()
        previous_rows = {}
        if self.metadata.exists():
            with self.metadata.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames != list(METADATA_FIELDS):
                    raise ValueError("metadata.csv tiene un encabezado incompatible.")
                previous_rows = {row["ruta_relativa"]: row for row in reader}

        # Los JPG son la fuente del progreso. Si falta una fila, recupera su fecha del archivo.
        self.rows = previous_rows.copy()
        for label in CLASSES:
            pattern = re.compile(rf"{label}_{PARTICIPANT}_(S0[1-5])(_SUP)?_[0-9]{{4}}\.jpg", re.IGNORECASE)
            for path in sorted((self.raw / label).iterdir()):
                match = pattern.fullmatch(path.name)
                if match is None or not path.is_file():
                    continue
                session = match[1].upper()
                relative = path.relative_to(root).as_posix()
                if relative not in self.rows:
                    date = datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
                    self.rows[relative] = self.metadata_row(path, label, session, date)
                if label in self.targets and bool(match[2]) == self.supplemental:
                    self.counts[label, session] += 1

        if self.rows != previous_rows:
            self.write_metadata(self.rows.values())

    def metadata_row(self, path, label, session, date):
        return dict(zip(METADATA_FIELDS, (
            path.name, path.relative_to(self.root).as_posix(), label, PARTICIPANT, session, date,
        )))

    def class_total(self, label):
        return sum(self.counts[label, session] for session in SESSIONS)

    def write_metadata(self, rows):
        # Reemplaza el CSV solo después de escribirlo completo.
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=self.raw, suffix=".tmp", delete=False,
        ) as file:
            temporary = Path(file.name)
            try:
                writer = csv.DictWriter(file, fieldnames=METADATA_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
                file.close()
                temporary.replace(self.metadata)
            finally:
                file.close()
                temporary.unlink(missing_ok=True)

    def save(self, frame, label, session, extractor=None):
        target = self.targets.get(label)
        if target is None or session not in SESSIONS:
            raise ValueError("Clase o sesión no disponible en este modo.")
        folder = self.raw / label
        if self.counts[label, session] >= target:
            raise ValueError("Esta clase ya está completa en la sesión.")
        date = datetime.now().astimezone().isoformat(timespec="seconds")
        suffix = "_SUP" if self.supplemental else ""
        for index in range(1, target + 1):
            path = folder / f"{label}_{PARTICIPANT}_{session}{suffix}_{index:04d}.jpg"
            if not path.exists() and path.relative_to(self.root).as_posix() not in self.rows:
                break
        else:
            raise FileExistsError("No queda un nombre libre para esta clase y sesión.")

        success, encoded = cv2.imencode(".jpg", frame)
        if not success or not encoded.size:
            raise OSError("OpenCV no pudo codificar el JPG.")
        if self.supplemental:
            if extractor is None:
                raise ValueError("El modo complementario requiere validar los landmarks.")
            # Verifica el mismo JPG que leerá el preprocesador, antes de guardarlo.
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is None:
                raise OSError("OpenCV no pudo leer el JPG codificado.")
            detection = extractor.extract(decoded)
            if not detection.hands:
                return "Muestra al menos una mano completa a la camara."
            if label != "neutral" and detection.face is None:
                return "Manten el rostro visible junto con la mano."
        with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            try:
                if file.write(encoded) != encoded.nbytes:
                    raise OSError("La escritura del JPG quedó incompleta.")
                file.close()
                # En Windows, rename falla si el destino existe y conserva el JPG anterior.
                temporary.rename(path)
            finally:
                file.close()
                temporary.unlink(missing_ok=True)

        row = self.metadata_row(path, label, session, date)
        try:
            self.write_metadata([*self.rows.values(), row])
        except (OSError, csv.Error):
            path.unlink()
            raise
        self.rows[row["ruta_relativa"]] = row
        self.counts[label, session] += 1
        return ""


def draw_preview(frame, dataset, label, session, status, message, fps):
    # El panel se dibuja solo en la vista previa, sobre una copia del cuadro.
    height, width = frame.shape[:2]
    if width == 640:
        preview = frame.copy()
    else:
        interpolation = cv2.INTER_AREA if width > 640 else cv2.INTER_LINEAR
        preview = cv2.resize(frame, (640, round(height * 640 / width)), interpolation=interpolation)
    bottom = preview.shape[0] - 92
    panel = (34, 27, 22)
    accent = (229, 214, 111)
    muted = (201, 190, 178)
    cv2.rectangle(preview, (0, 0), (639, 111), panel, -1)
    cv2.rectangle(preview, (0, bottom), (639, preview.shape[0] - 1), panel, -1)

    def text(value, x, y, size=0.50, color=(246, 243, 239), weight=1):
        cv2.putText(preview, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    text("PowerVision AI", 14, 29, 0.80, accent, 2)
    if dataset.supplemental:
        text("MODO COMPLEMENTARIO", 274, 28, 0.52, accent, 2)
    text(f"FPS {fps}", 514, 27, 0.48, muted)
    text(f"{label.upper()}  /  {PARTICIPANT}  /  {session}", 14, 56, 0.62, weight=2)
    text(status, 14, 81, 0.57, accent, 2)
    text(
        f"Sesion {dataset.counts[label, session]}/{dataset.targets[label]}   "
        f"Clase {dataset.class_total(label)}/{dataset.targets[label] * len(SESSIONS)}   "
        f"{'Adicionales' if dataset.supplemental else 'Dataset'} "
        f"{sum(dataset.counts.values())}/{sum(dataset.targets.values()) * len(SESSIONS)}",
        14, 103,
    )
    text(message, 14, bottom + 18, 0.49, accent)
    for index, name in enumerate(CLASSES, 1):
        if name not in dataset.targets:
            continue
        x = 14 + (index - 1) * 125
        text(f"{index} {name}", x, bottom + 41, 0.44, accent if name == label else muted)
        text(f"{dataset.class_total(name)}/{dataset.targets[name] * len(SESSIONS)}", x, bottom + 60, 0.45)
    text("F1-F5 Sesion    ESPACIO Iniciar / Pausar    Q o ESC Salir", 14, bottom + 82, 0.48, muted)
    return preview


def collect(camera, dataset, extractor=None):
    label, session = next(iter(dataset.targets)), SESSIONS[0]
    next_shot = None
    countdown_end = 0.0
    message = ""
    fps = "--"
    fps_start = perf_counter()
    frames = 0

    while True:
        received, frame = camera.read()
        if not received or frame is None or not frame.size:
            print("No se pudo leer el video de la cámara principal.", file=sys.stderr)
            return 1
        frame = cv2.flip(frame, 1)
        now = perf_counter()
        frames += 1
        elapsed = now - fps_start
        if elapsed >= 0.5:
            fps = f"{frames / elapsed:.1f}"
            fps_start, frames = now, 0

        complete = dataset.counts[label, session] >= dataset.targets[label]
        if complete:
            status = "COMPLETADA"
            notice = "Clase completada en esta sesion. Selecciona la siguiente clase."
        elif next_shot is None:
            status, notice = "EN PAUSA", message
        elif now < countdown_end:
            status, notice = f"CAPTURA EN {ceil(countdown_end - now)} s", message
        else:
            status, notice = "CAPTURANDO", message
        cv2.imshow(WINDOW_NAME, draw_preview(frame, dataset, label, session, status, notice, fps))

        # Atiende el teclado antes de guardar para impedir una foto tras pausar o cambiar.
        key = cv2.waitKeyEx(1)
        if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            return 0
        new_label = CLASS_KEYS.get(key, label)
        new_session = SESSION_KEYS.get(key, session)
        now = perf_counter()
        if new_label not in dataset.targets:
            next_shot, message = None, "Modo complementario: usa las teclas 3, 4 o 5."
        elif (new_label, new_session) != (label, session):
            label, session = new_label, new_session
            next_shot, message = None, ""
        elif key == ord(" "):
            if next_shot is not None:
                next_shot, message = None, ""
            elif not complete:
                countdown_end = now + COUNTDOWN_SECONDS
                next_shot, message = countdown_end, ""

        if next_shot is not None and now >= next_shot:
            try:
                message = dataset.save(frame, label, session, extractor)
            except (OSError, ValueError, RuntimeError, cv2.error, csv.Error) as error:
                print(f"No se pudo guardar la captura: {error}", file=sys.stderr)
                next_shot, message = None, "Error al guardar. Consulta la terminal."
            else:
                next_shot = now + CAPTURE_INTERVAL
                if dataset.counts[label, session] >= dataset.targets[label]:
                    next_shot = None


def run_camera(dataset, extractor=None):
    camera = cv2.VideoCapture()
    try:
        if not camera.open(0):
            print("No se pudo acceder a la cámara principal.", file=sys.stderr)
            return 1

        # Usa el mismo acceso que camera_test.py y solicita 640 × 480 para mayor fluidez.
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return collect(camera, dataset, extractor)
    except cv2.error as error:
        print(f"Error de OpenCV al usar la cámara o la ventana: {error}", file=sys.stderr)
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Captura de imágenes para PowerVision AI.")
    parser.add_argument("--supplemental", action="store_true", help="Captura adicional con manos visibles.")
    args = parser.parse_args()

    # Windows elimina el archivo temporal al cerrar el descriptor o el proceso.
    # La creación exclusiva impide que dos recolectores escriban el mismo CSV.
    lock_path = PROJECT_ROOT / "dataset" / "raw" / ".captura.lock"
    try:
        descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_TEMPORARY)
    except FileExistsError:
        print("Ya hay otra instancia del recolector abierta.", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"No se pudo acceder al directorio del dataset: {error}", file=sys.stderr)
        return 1
    try:
        try:
            dataset = Dataset(PROJECT_ROOT, supplemental=args.supplemental)
        except (OSError, ValueError, csv.Error) as error:
            print(f"No se pudo cargar el progreso del dataset: {error}", file=sys.stderr)
            return 1
        if not args.supplemental:
            return run_camera(dataset)

        from feature_extractor import FeatureExtractor

        try:
            with FeatureExtractor() as extractor:
                return run_camera(dataset, extractor)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            print(f"No se pudo usar MediaPipe en modo complementario: {error}", file=sys.stderr)
            return 1
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    raise SystemExit(main())

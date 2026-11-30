from math import exp, hypot, sin

import cv2
import numpy as np


EYES = ((33, 133, 159, 145), (362, 263, 386, 374))
RISE_SECONDS = 0.32
FADE_SECONDS = 0.22
BOOST_SECONDS = 5.0
MAX_TRACKING_GAP = 0.50
YAW_THRESHOLD = 0.12
BEAM_STEPS = np.linspace(0.0, 1.0, 24, dtype=np.float32)


def eye_pose(face, shape):
    if face is None or face.ndim != 2 or face.shape[0] <= 386 or face.shape[1] < 2:
        return None
    height, width = shape[:2]
    eyes = []
    for indices in EYES:
        contour = face[list(indices), :2]
        if not np.isfinite(contour).all() or hypot(*(contour[1] - contour[0])) < 2:
            return None
        center = contour.mean(axis=0)
        if not (0 <= center[0] < width and 0 <= center[1] < height):
            return None
        eyes.append(center)
    eyes = np.array(sorted(eyes, key=lambda center: center[0]), dtype=np.float64)
    axis = eyes[1] - eyes[0]
    eye_distance = hypot(*axis)
    nose, temple_a, temple_b = face[[1, 127, 356], :2]
    if eye_distance < 6 or not np.isfinite([nose, temple_a, temple_b]).all():
        return None
    # El desplazamiento de la nariz sobre el eje ocular aproxima el giro en 2D.
    midpoint = eyes.mean(axis=0)
    yaw = float(np.dot(nose - midpoint, axis) / eye_distance ** 2)
    scale = float(np.clip(max(eye_distance, 0.55 * hypot(*(temple_a - temple_b))), 12, 130))
    return eyes, yaw, scale


def draw_beam(plasma, core, source, direction, length, thickness, now, boost, index):
    u = BEAM_STEPS
    normal = np.array((-direction[1], direction[0]))
    phase = now * 18 + index * 1.7
    flicker = np.sin(u * 18 - phase) + 0.34 * np.sin(u * 41 + phase * 0.72)
    offset = thickness * 0.23 * np.sin(np.pi * u) * flicker
    path = source + (length * u)[:, None] * direction + offset[:, None] * normal
    width = thickness * (1 - 0.84 * u ** 2) * (1 + 0.22 * np.sin(u * 25 - phase))

    def ribbon(layer, band, color):
        spread = width[:, None] * band * normal
        outline = np.rint(np.vstack((path + spread, (path - spread)[::-1]))).astype(np.int32)
        cv2.fillPoly(layer, [outline], color, cv2.LINE_AA)

    ribbon(plasma, 1.0, (224, 28, 214 + round(36 * boost)))
    ribbon(core, 0.58, (247, 106, 255))
    ribbon(core, 0.25, (255, 250, 255))

    # Vetillas luminosas recorren el interior del haz.
    for streak in range(3):
        t = (now * (1.35 + 0.46 * streak) + 0.31 * streak + 0.17 * index) % 1
        center = source + direction * (t * length)
        start = center - direction * min(t * length, 9 + 8 * boost) + normal * (thickness * 0.51)
        end = center + normal * (thickness * 0.30)
        cv2.line(core, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)),
                 (255, 197, 255), 1, cv2.LINE_AA)

    origin = tuple(np.rint(source).astype(int))
    cv2.circle(plasma, origin, max(2, round(thickness * 2.2)), (181, 23, 211), -1, cv2.LINE_AA)
    cv2.circle(core, origin, max(1, round(thickness * 0.55)), (255, 250, 255), -1, cv2.LINE_AA)
    for particle in range(5 + int(boost * 3)):
        turn = (now * (2.7 + particle * 0.36) + particle * 0.37 + index * 0.21) % 1
        lateral = sin(2.4 * particle + 0.7) * thickness * (1.8 + 2.3 * turn)
        outward = thickness * (1.0 + 6.0 * turn)
        end = source + outward * direction + lateral * normal
        start = end - direction * (2.0 + 2.4 * (1 - turn)) - normal * lateral * 0.15
        strength = 1 - 0.74 * turn
        color = tuple(round(value * strength) for value in (250, 176, 255))
        cv2.line(core, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)),
                 color, 1, cv2.LINE_AA)


def draw_lightning(frame, eyes, side, scale, now, charge, fade, boost):
    height, width = frame.shape[:2]
    roll = (eyes[1, 1] - eyes[0, 1]) / max(6, hypot(*(eyes[1] - eyes[0])))
    # La leve inclinación común mantiene visibles los dos núcleos incluso de frente.
    dy = -0.19 + 0.17 * side * np.clip(roll, -0.5, 0.5)
    direction = np.array((side, dy), dtype=np.float64) / hypot(side, dy)
    length = float(np.clip(scale * 4.05, 92, 355)) * (0.11 + 0.89 * charge) * (1 + 0.18 * boost)
    thickness = float(np.clip(scale * 0.090, 2.5, 8.0)) * (0.50 + 0.50 * charge) * (1 + 0.22 * boost)
    thickness *= 1 + 0.07 * sin(now * 11)
    ends = eyes + direction * length
    bounds = np.vstack((eyes, ends))
    margin = int(np.ceil(thickness * 5.3 + 10))
    x0, y0 = np.maximum(0, np.floor(bounds.min(axis=0)).astype(int) - margin)
    x1, y1 = np.minimum((width, height), np.ceil(bounds.max(axis=0)).astype(int) + margin + 1)
    if x1 <= x0 or y1 <= y0:
        return

    region = frame[y0:y1, x0:x1]
    plasma, core = np.zeros_like(region), np.zeros_like(region)
    for index, eye in enumerate(eyes - (x0, y0)):
        draw_beam(plasma, core, eye, direction, length, thickness, now, boost, index)
    glow = cv2.GaussianBlur(plasma, (0, 0), sigmaX=2.5 + thickness * 0.42)
    light = cv2.addWeighted(plasma, 0.39, glow, 1.25 + boost * 0.39, 0, dtype=cv2.CV_32F)
    light += core
    opacity = (0.32 + 0.68 * charge) * (1 - fade) ** 2 * (0.95 + 0.05 * sin(now * 13))
    cv2.addWeighted(region, 1, light, opacity, 0, dst=region, dtype=cv2.CV_8U)


def smoothstep(progress):
    progress = min(1.0, max(0.0, progress))
    return progress * progress * (3 - 2 * progress)


class LightningEffect:
    def __init__(self):
        self.reset()

    def reset(self):
        self.eyes = self.side = self.started = self.released = self.last_frame = None
        self.yaw = self.scale = 0.0

    def render(self, frame, face, active, now):
        """Proyecta ambos haces sobre el cuadro BGR desde los ojos ya detectados."""
        if not active and self.started is None:
            return
        pose = eye_pose(face, frame.shape)
        if pose is None:
            self.reset()
            return
        eyes, yaw, scale = pose
        if self.last_frame is None or now - self.last_frame > MAX_TRACKING_GAP:
            self.reset()
            if not active:
                return
            self.started = now
            self.eyes, self.yaw, self.scale = eyes, yaw, scale
        else:
            blend = 1 - exp(-(now - self.last_frame) / 0.038)
            self.eyes += (eyes - self.eyes) * blend
            self.yaw += (yaw - self.yaw) * blend
            self.scale += (scale - self.scale) * blend
        self.last_frame = now

        # La histéresis evita cambiar de lado al oscilar cerca de la postura frontal.
        if abs(self.yaw) > YAW_THRESHOLD:
            self.side = 1 if self.yaw > 0 else -1
        elif self.side is None:
            self.side = 1 if self.eyes[:, 0].mean() <= frame.shape[1] / 2 else -1

        if active:
            if self.released is not None:
                self.started = now
            self.released = None
        elif self.released is None:
            self.released = now
        until = now if self.released is None else self.released
        fade = 0.0 if self.released is None else (now - self.released) / FADE_SECONDS
        if fade >= 1.0:
            self.reset()
            return
        age = until - self.started
        charge = smoothstep(age / RISE_SECONDS)
        boost = smoothstep((age - BOOST_SECONDS) / 0.65)
        draw_lightning(frame, self.eyes, self.side, self.scale, now, charge, fade, boost)

from dataclasses import dataclass
from math import hypot, sin, tau

import cv2
import numpy as np


# Contornos cerrados ordenados a partir de las conexiones de Face Landmarker.
EYE_LOOPS = (
    (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
)
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
             379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
             234, 127, 162, 21, 54, 103, 67, 109)
SKIN_PATHS = ((127, 93, 58), (356, 323, 288), (67, 10, 297), (172, 150, 148), (397, 379, 377))
RISE_SECONDS = 0.40
FADE_SECONDS = 0.40
BOOST_SECONDS = 5.0
BOOST_BLEND_SECONDS = 0.70
MAX_FRAME_GAP = 0.50
MAX_PARTICLES = 40
PATH_STEPS = np.linspace(0.0, 1.0, 13)


@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    age: float
    life: float
    size: float
    hue: int


def smoothstep(value):
    value = min(1.0, max(0.0, value))
    return value * value * (3 - 2 * value)


def eye_polygon(face, indices):
    points = face[list(indices), :2]
    if not np.isfinite(points).all():
        return None
    axis = points[8] - points[0]
    width = hypot(*axis)
    if width < 3:
        return None
    normal = np.array((-axis[1], axis[0])) / width
    # El grosor perpendicular distingue un ojo cerrado incluso con la cabeza inclinada.
    opening = float(np.median(np.abs((points[3:6] - points[[13, 12, 11]]) @ normal)))
    if opening < max(0.65, width * 0.021):
        return None
    return points


def eye_mask(shape, eyes, origin):
    mask = np.zeros(shape, dtype=np.uint8)
    for eye in eyes:
        if eye is not None:
            # Coordenadas subpíxel para seguir el párpado sin agrandar la máscara.
            points = np.rint((eye - origin) * 8).astype(np.int32)
            cv2.fillPoly(mask, [points], 255, lineType=cv2.LINE_AA, shift=3)
    return mask


def draw_arcs(layer, face, origin, center, scale, now, strength, boost):
    u = PATH_STEPS
    curve = u[:, None]
    for index, indices in enumerate(SKIN_PATHS):
        anchors = 0.87 * face[list(indices), :2] + 0.13 * center - origin
        start, knee, end = anchors
        axis = end - start
        normal = np.array((-axis[1], axis[0])) / max(hypot(*axis), 1.0)
        phase = now * (6.2 + 0.38 * index) + index * 2.17
        flicker = np.sin(u * 36 + phase) + 0.48 * np.sin(u * 63 - phase * .72)
        path = (1 - curve) ** 2 * start + 2 * curve * (1 - curve) * knee + curve ** 2 * end
        path += (np.sin(np.pi * u) * flicker * (scale * 0.020))[:, None] * normal
        intensity = strength * (.38 + .49 * (.5 + .5 * sin(phase * .84))) * (1 + .12 * boost)
        edge = tuple(round(value * intensity) for value in (250, 124 - 41 * boost, 130 + 83 * boost))
        core = tuple(round(value * intensity) for value in (255, 243, 245))

        def trace(points, outer, inner):
            pixels = np.rint(points).astype(np.int32)
            cv2.polylines(layer, [pixels], False, outer, 2, cv2.LINE_AA)
            cv2.polylines(layer, [pixels], False, inner, 1, cv2.LINE_AA)

        trace(path, edge, core)
        for branch, weight in ((4, 0.70), (8, boost * 0.76)):
            if weight <= .015:
                continue
            point = path[branch]
            inward = center - origin - point
            inward /= max(hypot(*inward), 1)
            offset = normal * scale * (.020 + .015 * sin(phase + branch))
            branch_path = (point, point + inward * scale * .032 + offset,
                           point + inward * scale * .092 - offset * .65)
            trace(branch_path, tuple(round(v * weight) for v in edge), tuple(round(v * weight) for v in core))


def draw_sparks(layer, particles, origin, strength, boost):
    colors = ((255, 244, 241), (255, 177 - 34 * boost, 101 + 93 * boost), (247, 109, 235))
    for spark in particles:
        progress = spark.age / spark.life
        opacity = strength * min(1.0, .27 + 7 * progress) * (1 - progress) ** 1.35
        color = tuple(round(channel * opacity) for channel in colors[spark.hue])
        x, y = spark.x - origin[0], spark.y - origin[1]
        length = spark.size * (1.1 + 1.6 * progress)
        start = round(x - length * spark.vx / max(abs(spark.vy), 1)), round(y + length)
        end = round(x), round(y)
        cv2.line(layer, start, end, color, 1, cv2.LINE_AA)
        if spark.size > 1.6:
            cv2.circle(layer, end, 1, color, -1, cv2.LINE_AA)


def composite(frame, face, outline, eyes, center, scale, particles, now, strength, boost):
    height, width = frame.shape[:2]
    left, top = outline.min(axis=0)
    right, bottom = outline.max(axis=0)
    if particles:
        left = min(left, min(p.x for p in particles))
        right = max(right, max(p.x for p in particles))
        top = min(top, min(p.y for p in particles))
        bottom = max(bottom, max(p.y for p in particles))
    margin = round(scale * .20) + 7
    x0, y0 = max(0, int(left) - margin), max(0, int(top) - margin)
    x1, y1 = min(width, int(right) + margin + 1), min(height, int(bottom) + margin + 1)
    if x1 <= x0 or y1 <= y0:
        return
    region = frame[y0:y1, x0:x1]
    origin = np.array((x0, y0))
    h, w = region.shape[:2]
    small_size = (max(1, (w + 1) // 2), max(1, (h + 1) // 2))

    # El aura se difumina fuera del óvalo a media resolución y asciende en ondas suaves.
    silhouette = np.zeros(small_size[::-1], dtype=np.uint8)
    cv2.fillPoly(silhouette, [np.rint((outline - origin) * .5).astype(np.int32)], 255, cv2.LINE_AA)
    wide = cv2.GaussianBlur(silhouette, (0, 0), max(2.5, scale * .048))
    soft_edge = cv2.GaussianBlur(silhouette, (0, 0), max(1.0, scale * .015))
    aura = cv2.resize(cv2.subtract(wide, soft_edge), (w, h)).astype(np.float32)
    vertical_wave = .84 + .16 * np.sin(np.arange(y0, y1, dtype=np.float32) / max(scale * .10, 5) + now * 4.5)
    aura *= vertical_wave[:, None] * strength * (1 + .30 * boost)

    mask = eye_mask((h, w), eyes, origin)
    eye_small = cv2.resize(mask, small_size, interpolation=cv2.INTER_AREA)
    eye_glow = cv2.GaussianBlur(eye_small, (0, 0), max(1.45, scale * .024))
    eye_glow = cv2.resize(eye_glow, (w, h)).astype(np.float32) * strength * (1 + .19 * boost)
    electrical = np.zeros_like(region)
    draw_arcs(electrical, face, origin, center, scale, now, strength, boost)
    draw_sparks(electrical, particles, origin, strength, boost)
    blur = cv2.GaussianBlur(cv2.resize(electrical, small_size, interpolation=cv2.INTER_AREA), (0, 0), 1.7)
    glow = cv2.resize(blur, (w, h))
    light = cv2.addWeighted(electrical, .83, glow, .95, 0, dtype=cv2.CV_32F)
    light += aura[..., None] * np.array((.73, .34 - .14 * boost, .28 + .28 * boost), np.float32)
    light += eye_glow[..., None] * np.array((.96, .78, .49), np.float32)
    cv2.add(region, light, dst=region, dtype=cv2.CV_8U)

    # Rellena solo la apertura visible. El brillo de piel queda en una capa separada.
    ex, ey, ew, eh = cv2.boundingRect(mask)
    if ew and eh:
        left, top = max(0, ex - 2), max(0, ey - 2)
        right, bottom = min(w, ex + ew + 2), min(h, ey + eh + 2)
        eye_region = region[top:bottom, left:right]
        core = cv2.GaussianBlur(mask[top:bottom, left:right], (3, 3), .45)
        alpha = core.astype(np.float32)[..., None] * (strength / 255)
        eye_region[:] = np.rint(eye_region + (255 - eye_region) * alpha).astype(np.uint8)


class TransformationEffect:
    def __init__(self, seed=None):
        self.random = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.started = self.released = self.last_frame = None
        self.particles = []
        self.credit = 0.0

    def render(self, frame, face, active, now):
        """Actualiza el efecto sobre el BGR con los landmarks del cuadro en espejo."""
        if not active and self.started is None:
            return
        if face is None or face.ndim != 2 or face.shape[0] < 468 or face.shape[1] < 2:
            self.reset()
            return
        outline = face[list(FACE_OVAL), :2]
        span = hypot(*(face[356, :2] - face[127, :2]))
        if not np.isfinite(outline).all() or span < 12:
            self.reset()
            return
        center = outline.mean(axis=0)
        scale = float(np.clip(span, 24, 240))
        if self.last_frame is None or now - self.last_frame > MAX_FRAME_GAP or (active and self.released is not None):
            self.reset()
            if not active:
                return
            self.started = now
        dt = 0.0 if self.last_frame is None else now - self.last_frame
        self.last_frame = now
        if not active and self.released is None:
            self.released = now
        released = self.released is not None
        age = (self.released if released else now) - self.started
        fade = smoothstep(1 - (now - self.released) / FADE_SECONDS) if released else 1.0
        if fade <= 0:
            self.reset()
            return
        charge = smoothstep(age / RISE_SECONDS)
        boost = smoothstep((age - BOOST_SECONDS) / BOOST_BLEND_SECONDS)
        strength = charge * fade
        if strength == 0:
            return

        height, width = frame.shape[:2]
        surviving = []
        for spark in self.particles:
            spark.age += dt
            spark.x += (spark.vx + sin(spark.age * 9 + spark.hue) * 10) * dt
            spark.y += spark.vy * dt
            if spark.age < spark.life and -5 < spark.x < width + 5 and -5 < spark.y < height + 5:
                surviving.append(spark)
        self.particles = surviving
        if active:
            self.credit += dt * ((12 + 13 * charge) * (1 + .32 * boost))
            count = int(self.credit)
            self.credit -= count
            for _ in range(min(count, MAX_PARTICLES - len(self.particles))):
                point = outline[self.random.integers(len(outline))]
                hue = int(self.random.choice(3, p=(.26, .55 - .24 * boost, .19 + .24 * boost)))
                self.particles.append(Spark(
                    *point, scale * self.random.uniform(-.20, .20), -scale * self.random.uniform(.27, .66),
                    0.0, self.random.uniform(.40, .82), self.random.uniform(.9, 2.4) * (1 + .13 * boost), hue,
                ))
        eyes = [eye_polygon(face, indices) for indices in EYE_LOOPS]
        composite(frame, face, outline, eyes, center, scale, self.particles, now, strength, boost)

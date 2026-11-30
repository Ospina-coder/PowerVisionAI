from functools import lru_cache
from math import cos, exp, hypot, sin

import cv2
import numpy as np


CHARGE_SECONDS = 1.0
POWER_UP_SECONDS = 5.0
POWER_BLEND_SECONDS = 0.62
WAVE_SECONDS = 0.40
FADE_SECONDS = 0.24
POSITION_RESPONSE = 0.045
MAX_TRACKING_GAP = 0.50
HALO_EXTENT = 2.6


def make_light():
    # Textura aditiva en BGR, con una fuente intensa y dos halos de diferente alcance.
    axis = np.linspace(-HALO_EXTENT, HALO_EXTENT, 161, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    radius_sq = x * x + y * y
    outer = np.exp(-radius_sq / 1.72)
    inner = np.exp(-radius_sq / 0.56)
    core = np.exp(-radius_sq / 0.115)
    glint = np.exp(-((x + 0.11) ** 2 + (y + 0.17) ** 2) / 0.041)
    edge = np.clip((HALO_EXTENT - np.sqrt(radius_sq)) / 0.55, 0, 1)
    return (
        outer[..., None] * (49, 22, 2)
        + inner[..., None] * (113, 75, 10)
        + core[..., None] * (129, 164, 229)
        + glint[..., None] * (26, 52, 76)
    ).astype(np.float32) * edge[..., None]


LIGHT = make_light()
_axis = np.linspace(-1, 1, 41, dtype=np.float32)
_distance_sq = _axis[:, None] ** 2 + _axis[None, :] ** 2
FINGER_LIGHT = (np.exp(-_distance_sq * 4.5) * np.clip(1 - _distance_sq, 0, 1))[..., None]
FINGER_LIGHT = FINGER_LIGHT * np.array((62, 36, 6), dtype=np.float32)


@lru_cache(maxsize=10)
def glow_at_radius(radius):
    diameter = 2 * round(HALO_EXTENT * radius) + 1
    return cv2.resize(LIGHT, (diameter, diameter), interpolation=cv2.INTER_LINEAR)


def add_sprite(light, sprite, center):
    height, width = sprite.shape[:2]
    left = int(round(center[0])) - width // 2
    top = int(round(center[1])) - height // 2
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(light.shape[1], left + width), min(light.shape[0], top + height)
    if x1 > x0 and y1 > y0:
        light[y0:y1, x0:x1] += sprite[y0 - top:y1 - top, x0 - left:x1 - left]


def finger_extension(hand, base):
    finger = hand[base:base + 4]
    length = float(np.linalg.norm(np.diff(finger, axis=0), axis=1).sum())
    return float(np.linalg.norm(finger[-1] - finger[0])) / max(length, 1e-6)


def choose_anchor(hands, shape, previous_tip, previous_span, fading):
    height, width = shape[:2]
    candidates = []
    for hand in hands:
        tip = hand[8, :2]
        direction = tip - hand[7, :2]
        length = hypot(*direction)
        span = (hypot(*(hand[9, :2] - hand[0, :2])) + hypot(*(hand[17, :2] - hand[5, :2]))) / 2
        if length < 0.5 or span < 3 or not (0 <= tip[0] < width and 0 <= tip[1] < height):
            continue
        jump = 0.0 if previous_tip is None else hypot(*(tip - previous_tip))
        limit = max(20.0, 0.85 * max(span, previous_span))
        if fading and jump > limit:
            continue
        candidates.append((hand, tip, tip + direction * (np.clip(span * 0.23, 8, 28) / length), span, jump, limit))

    if not candidates:
        return None
    if fading:
        chosen = min(candidates, key=lambda item: item[4])
    elif len(candidates) == 1:
        chosen = candidates[0]
    else:
        def score(item):
            hand, _, _, _, jump, limit = item
            index = finger_extension(hand, 5)
            others = sum(finger_extension(hand, base) for base in (9, 13, 17)) / 3
            return index - 0.32 * others + 0.14 * max(0.0, 1 - jump / limit)

        # La geometría elige la mano que ancla el dibujo, después de la decisión del modelo.
        chosen = max(candidates, key=score)
    _, tip, center, span, jump, limit = chosen
    return tip, center, span, jump > limit


def draw_filaments(layer, center, radius, time):
    cx, cy = center

    def point(angle, distance, squash=1.0):
        return round(cx + cos(angle) * distance), round(cy + sin(angle) * distance * squash)

    origin = round(cx), round(cy)
    for index, (stretch, tilt) in enumerate(((1.23, -24), (1.43, 35), (0.90, 70))):
        rotation = tilt + 19 * sin(time * (1.7 + index) + index)
        axes = max(1, round(radius * stretch)), max(1, round(radius * (0.29 + index * 0.12)))
        phase = (time * (125 + 31 * index) + index * 105) % 360
        cv2.ellipse(layer, origin, axes, rotation, phase, phase + 228, (189, 117 + index * 31, 34), 1, cv2.LINE_AA)
        cv2.ellipse(layer, origin, axes, rotation, phase + 26, phase + 100, (255, 233, 147), 1, cv2.LINE_AA)

    for index in range(12):
        angle = index * 2.39996 + time * (2.25 + (index % 3) * 0.62)
        phase = (time * (0.96 + 0.08 * index) + index * 0.37) % 1
        distance = radius * (1.24 + 0.28 * sin(angle + index))
        brightness = 0.60 + 0.37 * sin(angle - index)
        if index >= 8:
            distance = radius * (0.92 + 1.18 * phase)
            brightness *= (1 - phase) ** 0.7
        p = point(angle, distance, 0.78)
        color = tuple(round(value * brightness) for value in (255, 229, 162))
        cv2.line(layer, point(angle - 0.17, distance * 0.88, 0.78), p, color, 1, cv2.LINE_AA)
        cv2.circle(layer, p, 2 if index % 4 == 0 else 1, color, -1, cv2.LINE_AA)

    # Dos filamentos quebrados cambian de forma sin destellos en toda la pantalla.
    tick = int(time * 18)
    for index in range(2):
        angle = time * (1.5 + index) + index * 2.7
        zigzag = np.array([
            point(angle + step * 0.19, radius * (1.04 + 0.13 * step + 0.19 * sin(2.9 * step + 1.8 * tick + index)))
            for step in range(5)
        ], dtype=np.int32)
        cv2.polylines(layer, [zigzag], False, (255, 217, 122), 1, cv2.LINE_AA)


def composite(frame, center, tip, radius, time, opacity, boost=0.0, wave=None):
    height, width = frame.shape[:2]
    reach = round(radius * HALO_EXTENT) + 3
    spill = round(max(12, radius * 0.95))
    x0 = max(0, int(min(center[0] - reach, tip[0] - spill - 1)))
    y0 = max(0, int(min(center[1] - reach, tip[1] - spill - 1)))
    x1 = min(width, int(max(center[0] + reach, tip[0] + spill + 2)))
    y1 = min(height, int(max(center[1] + reach, tip[1] + spill + 2)))
    if x1 <= x0 or y1 <= y0:
        return

    region = frame[y0:y1, x0:x1]
    center, tip = center - (x0, y0), tip - (x0, y0)
    light = np.zeros(region.shape, dtype=np.float32)
    add_sprite(light, glow_at_radius(radius), center)
    add_sprite(light, cv2.resize(FINGER_LIGHT, (2 * spill + 1, 2 * spill + 1)), tip)
    details = np.zeros(region.shape, dtype=np.uint8)
    draw_filaments(details, center, radius, time)
    if wave is not None:
        ring_radius = round(radius * (1.18 + 1.12 * wave))
        strength = (1 - wave) ** 1.7
        ring_color = tuple(round(channel * strength) for channel in (250, 163, 248))
        cv2.circle(details, tuple(np.rint(center).astype(int)), ring_radius, ring_color, 2, cv2.LINE_AA)
    bloom = cv2.GaussianBlur(details, (0, 0), 2.3)
    light += cv2.addWeighted(details, 0.68 + 0.12 * boost, bloom, 1.25 + 0.27 * boost, 0, dtype=cv2.CV_32F)
    if boost:
        # Interpola los canales en los halos sin perder el núcleo blanco.
        tint = np.array([
            (1 + 0.04 * boost, 0, 0),
            (0, 1 - 0.43 * boost, 0.47 * boost),
            (0.66 * boost, 0, 1 - 0.42 * boost),
        ], dtype=np.float32)
        light = cv2.transform(light, tint)
    cv2.addWeighted(region, 1.0, light, opacity, 0, dst=region, dtype=cv2.CV_8U)


class EnergyEffect:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tip = self.center = None
        self.span = 0.0
        self.started = self.level_started = self.released = self.last_frame = None

    def render(self, frame, hands, active, now):
        """Dibuja sobre el cuadro BGR. El tiempo se recibe en segundos monotónicos."""
        if not active and self.started is None:
            return
        anchor = choose_anchor(hands, frame.shape, self.tip, self.span, fading=not active)
        if anchor is None:
            self.reset()
            return
        tip, center, span, jumped = anchor
        tracking_gap = self.last_frame is None or now - self.last_frame > MAX_TRACKING_GAP
        if tracking_gap or jumped:
            if not active:
                self.reset()
                return
            self.started = now
            self.center, self.span = center, span
        else:
            blend = 1 - exp(-(now - self.last_frame) / POSITION_RESPONSE)
            self.center += (center - self.center) * blend
            self.span += (span - self.span) * blend
        self.last_frame, self.tip = now, tip.copy()

        if active:
            if self.released is not None:
                self.started = now
            if tracking_gap or self.released is not None:
                self.level_started = now
            self.released = None
        elif self.released is None:
            self.released = now

        fade = 0.0 if self.released is None else (now - self.released) / FADE_SECONDS
        if fade >= 1.0:
            self.reset()
            return
        until = self.released if self.released is not None else now
        charge = min(1.0, (until - self.started) / CHARGE_SECONDS)
        growth = charge * charge * (3 - 2 * charge)
        level_time = until - self.level_started
        blend = min(1.0, max(0.0, (level_time - POWER_UP_SECONDS) / POWER_BLEND_SECONDS))
        boost = blend * blend * (3 - 2 * blend)
        wave_time = (now - self.level_started - POWER_UP_SECONDS) / WAVE_SECONDS
        wave = max(0.0, wave_time) if level_time >= POWER_UP_SECONDS and wave_time < 1 else None
        pulse = 1 + 0.065 * sin(now * 5.4)
        radius = max(3, round(np.clip(0.40 * self.span, 10, 40) * (0.36 + 0.64 * growth)
                              * pulse * (1 - 0.24 * fade) * (1 + 0.35 * boost)))
        opacity = (0.52 + 0.48 * growth) * (0.93 + 0.07 * sin(now * 6.6)) * (1 - fade) ** 2 * (1 + 0.09 * boost)
        composite(frame, self.center, self.tip, radius, now, opacity, boost, wave)

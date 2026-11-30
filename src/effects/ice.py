from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, exp, hypot, sin, tau

import cv2
import numpy as np


RISE_SECONDS = 0.4
BOOST_SECONDS = 5.0
BOOST_BLEND_SECONDS = 0.7
FADE_SECONDS = 0.28
MAX_FRAME_GAP = 0.50
MAX_PARTICLES = 88
# Contorno exterior de labios de MediaPipe, en orden alrededor de la boca.
OUTER_LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
POSE_POINTS = (13, 14, 61, 291, 1, 127, 356)
MIST, SHARD, SNOW, SPARK = range(4)
PARTICLE_TYPES = (MIST, SHARD, MIST, SPARK, MIST, SNOW, MIST, SHARD, MIST, MIST)
ICE_TINT = np.array((255, 240, 208), dtype=np.float32)


@dataclass
class MouthPose:
    center: np.ndarray
    lips: np.ndarray
    width: float
    scale: float
    turn: float


def mouth_pose(face, shape):
    if face is None or face.ndim != 2 or face.shape[0] <= max(OUTER_LIPS) or face.shape[1] < 2:
        return None
    points = face[list(POSE_POINTS), :2]
    lips = face[list(OUTER_LIPS), :2]
    if not np.isfinite(points).all() or not np.isfinite(lips).all():
        return None
    upper, lower, corner_a, corner_b, nose, temple_a, temple_b = points
    center = (upper + lower) / 2
    width = hypot(*(corner_a - corner_b))
    axis = temple_b - temple_a
    span = hypot(*axis)
    height, image_width = shape[:2]
    if width < 2 or span < 8 or not (0 <= center[0] < image_width and 0 <= center[1] < height):
        return None
    if axis[0] < 0:
        axis = -axis
    yaw = float(np.dot(nose - (temple_a + temple_b) / 2, axis) / (span * span))
    # La orientación solo dirige el dibujo. La activación llega del clasificador.
    return MouthPose(center, lips, width, float(np.clip(span, 42, 200)), float(np.clip(yaw * 4.8, -1, 1)))


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    age: float
    life: float
    size: float
    angle: float
    spin: float
    kind: int


def smoothstep(value):
    value = min(1.0, max(0.0, value))
    return value * value * (3 - 2 * value)


_axis = np.linspace(-1, 1, 41, dtype=np.float32)
_x, _y = np.meshgrid(_axis, _axis)
_falloff = np.clip((1 - (_x * _x + _y * _y)) * 2.8, 0, 1)
MIST_MASK = _falloff * (
    0.64 * np.exp(-4.2 * (_x ** 2 + _y ** 2))
    + 0.24 * np.exp(-13.0 * ((_x + 0.29) ** 2 + (_y - 0.19) ** 2))
    + 0.20 * np.exp(-12.0 * ((_x - 0.28) ** 2 + (_y + 0.22) ** 2))
)


@lru_cache(maxsize=24)
def mist_sprite(radius):
    return cv2.resize(MIST_MASK, (2 * radius + 1, 2 * round(radius * 0.73) + 1),
                      interpolation=cv2.INTER_LINEAR)


def add_mist(layer, x, y, radius, alpha):
    sprite = mist_sprite(radius)
    height, width = sprite.shape
    left, top = round(x) - width // 2, round(y) - height // 2
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(layer.shape[1], left + width), min(layer.shape[0], top + height)
    if x1 > x0 and y1 > y0:
        layer[y0:y1, x0:x1] += sprite[y0 - top:y1 - top, x0 - left:x1 - left] * alpha


def draw_crystal(layer, x, y, size, angle, kind, alpha):
    def point(turn, distance):
        return round(x + cos(turn) * distance), round(y + sin(turn) * distance)

    frost = tuple(round(value * alpha) for value in (248, 217, 161))
    white = tuple(round(value * alpha) for value in (255, 250, 232))
    origin = round(x), round(y)
    if kind == SHARD:
        ends = (point(angle, size * 1.2), point(angle + tau / 2, size))
        sides = (point(angle + tau / 4, size * 0.45), point(angle - tau / 4, size * 0.45))
        diamond = np.array((ends[0], sides[0], ends[1], sides[1]), dtype=np.int32)
        cv2.fillConvexPoly(layer, diamond, frost, cv2.LINE_AA)
        cv2.line(layer, ends[0], ends[1], white, 1, cv2.LINE_AA)
    elif kind == SNOW:
        for branch in range(6):
            turn = angle + branch * tau / 6
            cv2.line(layer, origin, point(turn, size), frost, 1, cv2.LINE_AA)
            if size >= 4:
                joint = point(turn, size * 0.60)
                cv2.line(layer, joint, point(turn + .29, size * .86), frost, 1, cv2.LINE_AA)
                cv2.line(layer, joint, point(turn - .29, size * .86), frost, 1, cv2.LINE_AA)
    else:
        cv2.line(layer, point(angle + tau / 2, size * 1.6), origin, white, 1, cv2.LINE_AA)


def composite(frame, particles, mouth, lips, mouth_width, lip_light, fade):
    height, width = frame.shape[:2]
    border = mouth_width * 0.65 + 6
    left, top = mouth - border
    right, bottom = mouth + border
    visible = []
    for particle in particles:
        life = particle.age / particle.life
        radius = particle.size * (0.53 + 1.80 * life)
        strength = min(1.0, 0.23 + 5 * life) * (1 - life) ** 1.35 * fade
        limit = radius * (1.0 if particle.kind == MIST else 1.7) + 5
        left, right = min(left, particle.x - limit), max(right, particle.x + limit)
        top, bottom = min(top, particle.y - limit), max(bottom, particle.y + limit)
        visible.append((particle, radius, strength))

    x0, y0 = max(0, int(left)), max(0, int(top))
    x1, y1 = min(width, int(right) + 1), min(height, int(bottom) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    region = frame[y0:y1, x0:x1]
    # Niebla en media resolución y un desenfoque compartido para todos los brillos.
    frost = np.zeros_like(region)
    mist = np.zeros(((region.shape[0] + 1) // 2, (region.shape[1] + 1) // 2), dtype=np.float32)
    for particle, radius, strength in visible:
        x, y = particle.x - x0, particle.y - y0
        if particle.kind == MIST:
            add_mist(mist, x * .5, y * .5, max(2, round(radius * .5)), strength * 0.52)
        else:
            draw_crystal(frost, x, y, max(1.4, radius), particle.angle, particle.kind, strength * 0.76)

    contour = np.rint(lips - (x0, y0)).astype(np.int32)
    lip_color = tuple(round(value * lip_light) for value in (95, 72, 33))
    cv2.polylines(frost, [contour], True, lip_color, 2, cv2.LINE_AA)
    add_mist(mist, (mouth[0] - x0) * .5, (mouth[1] - y0) * .5,
             max(3, round(mouth_width * .27)), lip_light * .24)
    alpha = np.minimum(cv2.resize(mist, (region.shape[1], region.shape[0])), 0.58)[..., None]
    mixed = region * (1 - alpha) + ICE_TINT * alpha
    glow = cv2.GaussianBlur(frost, (0, 0), 2.2)
    detail = cv2.addWeighted(frost, 0.72, glow, 0.58, 0, dtype=cv2.CV_32F)
    cv2.addWeighted(mixed, 1, detail, 1, 0, dst=region, dtype=cv2.CV_8U)


class IceEffect:
    def __init__(self, seed=None):
        self.random = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.mouth = self.started = self.released = self.last_frame = None
        self.width = self.scale = self.turn = 0.0
        self.particles = []
        self.credit = 0.0
        self.serial = 0

    def emit(self, boost):
        kind = PARTICLE_TYPES[self.serial % len(PARTICLE_TYPES)]
        self.serial += 1
        angle = self.random.uniform(0, tau)
        speed = self.scale * self.random.uniform(.68, 1.32) * (1 + .35 * boost)
        # De frente el flujo se abre hacia cámara. De lado concentra su avance horizontal.
        spread = 1.0 - 0.57 * abs(self.turn)
        vx = speed * (1.36 * self.turn + spread * cos(angle))
        vy = speed * (.12 + .74 * spread * sin(angle))
        x, y = self.mouth if self.serial == 1 else self.mouth + self.random.uniform(-.085, .085, 2) * self.width
        if kind == MIST:
            size = self.scale * self.random.uniform(.088, .164) * (1 + .35 * boost)
            life = self.random.uniform(.62, .91)
        else:
            size = self.scale * self.random.uniform(.019, .034) * (1 + .35 * boost)
            life = self.random.uniform(.36, .79)
        self.particles.append(Particle(
            x, y, vx, vy, 0.0, life, size,
            atan2(vy, vx) if kind == SPARK else angle, self.random.uniform(-3, 3), kind,
        ))

    def advance(self, dt, shape):
        height, width = shape[:2]
        surviving = []
        for particle in self.particles:
            particle.age += dt
            if particle.age >= particle.life:
                continue
            drift = sin(particle.angle + particle.age * 7) * 12
            particle.x += (particle.vx + drift) * dt
            particle.y += (particle.vy + drift * .60) * dt
            particle.angle += particle.spin * dt
            margin = particle.size * 2.6
            if -margin < particle.x < width + margin and -margin < particle.y < height + margin:
                surviving.append(particle)
        self.particles = surviving

    def render(self, frame, face, active, now):
        """Compone el aliento sobre el cuadro BGR con los landmarks ya disponibles."""
        if not active and self.started is None:
            return
        pose = mouth_pose(face, frame.shape)
        if pose is None:
            self.reset()
            return
        gap = self.last_frame is None or now - self.last_frame > MAX_FRAME_GAP
        if gap or (active and self.released is not None):
            self.reset()
            if not active:
                return
            self.started = now
            self.mouth, self.width, self.scale, self.turn = pose.center, pose.width, pose.scale, pose.turn
            self.credit = 1.0
        dt = 0.0 if self.last_frame is None else now - self.last_frame
        self.last_frame = now
        blend = 1 - exp(-dt / .045)
        self.mouth += (pose.center - self.mouth) * blend
        self.width += (pose.width - self.width) * blend
        self.scale += (pose.scale - self.scale) * blend
        self.turn += (pose.turn - self.turn) * (1 - exp(-dt / .095))
        self.advance(dt, frame.shape)

        if not active and self.released is None:
            self.released = now
        released = self.released is not None
        age = (self.released if released else now) - self.started
        fade = 1.0 if not released else max(0.0, 1 - (now - self.released) / FADE_SECONDS) ** 2
        if fade <= 0:
            self.reset()
            return
        charge = smoothstep(age / RISE_SECONDS)
        boost = smoothstep((age - BOOST_SECONDS) / BOOST_BLEND_SECONDS)
        if active:
            self.credit += dt * (19 + 48 * charge + 17 * boost)
            count = int(self.credit)
            self.credit -= count
            for _ in range(min(count, MAX_PARTICLES - len(self.particles))):
                self.emit(boost)
        lip_light = (0.20 + 0.40 * charge + 0.21 * boost) * fade
        composite(frame, self.particles, self.mouth, pose.lips + (self.mouth - pose.center),
                  self.width, lip_light, fade)

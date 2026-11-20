"""The shared watershed: cut banks, water, pollarded trees, reeds and pennants."""

import math

import numpy as np

from splats import (
  BARK,
  FOAM,
  INK,
  MOSS,
  PALE,
  PINE,
  REED,
  ROCK,
  SAGE,
  SALMON,
  STONE,
  TIMBER,
  WATER,
  Color,
  Field,
  Vec,
  mix,
)

TAU = math.tau


def shoreline(a: float, phase: float) -> float:
  return (
    1
    + 0.08 * math.cos(3 * a + phase)
    + 0.055 * math.sin(5 * a - phase)
    + 0.035 * math.cos(8 * a + phase)
  )


def bank(
  f: Field,
  center: Vec,
  radii: tuple[float, float],
  depth: float,
  phase: float,
  soil: Color = MOSS,
) -> None:
  cx, cy, top = center
  rx, ry = radii
  rng = f.rng
  count = int(math.pi * rx * ry * 74)
  for _ in range(count):
    a, rho = rng.uniform(0, TAU), math.sqrt(rng.random())
    k = rho * shoreline(a, phase)
    x, y = cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)
    patch = math.sin(2 * x + math.sin(y)) + 0.7 * math.cos(3 * y - x)
    c = mix(soil, PALE if patch > 0 else PINE, min(0.45, abs(patch) * 0.23))
    r = rng.uniform(0.057, 0.127)
    f.dab(
      (x, y, top + 0.045 * patch + rng.normal(0, 0.027)),
      (r, r * 0.84, r * 0.47),
      f.tone(c, 0.18),
    )
    if rho > 0.68 and rng.random() < 0.12:
      blade = rng.uniform(0.06, 0.16)
      f.beam(
        (x, y, top + 0.035),
        (x + 0.03, y, top + blade),
        0.016,
        f.tone(REED, 0.22),
      )
    if rho > 0.86 and rng.random() < 0.10:
      f.dab((x, y, top + 0.05), (r, r * 0.81, r * 0.6), f.tone(STONE, 0.20))
  n = math.ceil(TAU * max(rx, ry) / 0.105)
  for i in range(n):
    a = (i + 0.1 * rng.random()) * TAU / n
    edge = shoreline(a, phase)
    light = (1 - 0.65 * math.sin(a) + 0.55 * math.cos(a)) / 2
    local_depth = depth * (
      0.85 + 0.15 * math.sin(8 * a) + 0.11 * math.sin(3 * a)
    )
    for t in np.linspace(0, 1, math.ceil(local_depth / 0.115) + 1):
      layer = math.floor((t + 0.035 * math.sin(4 * a)) * 7)
      erosion = (
        0.16 * t**2
        + 0.022 * math.cos(layer * 1.7 + a)
        + rng.uniform(-0.015, 0.015)
      )
      k = edge * (1 - erosion)
      x, y = cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)
      grain = (0.5 + 0.5 * math.sin(5 * layer + 2 * math.sin(a * 4))) * 0.32
      c = mix(ROCK, PALE, min(0.82, grain + 0.4 * (1 - light)))
      if layer in (2, 5):
        c = mix(c, BARK, 0.48)
      if (i + 5 * layer) % 19 in (1, 2):
        c = mix(c, INK, 0.42)
      if t > 0.69:
        c = mix(c, INK, 0.22 + 0.18 * t)
      if t < 0.09 and math.sin(9 * a) > -0.3:
        c = mix(c, soil, 0.68)
      f.dab(
        (x, y, top - t * local_depth),
        (0.12, 0.12, rng.uniform(0.060, 0.103)),
        f.tone(c, 0.29),
      )


def pool(
  f: Field, x: float, y: float, z: float, rx: float, ry: float, phase: float
) -> None:
  rng = f.rng
  with f.moving('water', (x, y, z)):
    for _ in range(int(rx * ry * 180)):
      a, rho = rng.uniform(0, TAU), math.sqrt(rng.random())
      k = rho * shoreline(a, phase)
      px, py = x + rx * k * math.cos(a), y + ry * k * math.sin(a)
      v = math.sin(py * 4 + 0.8 * math.sin(px * 1.8))
      c = mix(WATER, FOAM, 0.26 + 0.16 * v + 0.21 * rho**3)
      s = rng.uniform(0.075, 0.19)
      f.dab(
        (px, py, z + 0.007 * v), (s * 1.4, s * 0.76, 0.017), f.tone(c, 0.055)
      )
  with f.moving('whitecap', (x, y, z)):
    for _ in range(int(rx * ry * 6)):
      a, rho = rng.uniform(0, TAU), math.sqrt(rng.random()) * 0.96
      k = rho * shoreline(a, phase)
      px, py = x + rx * k * math.cos(a), y + ry * k * math.sin(a)
      f.dab(
        (px, py, z + 0.033),
        (rng.uniform(0.08, 0.25), 0.021, 0.012),
        f.tone(FOAM),
      )


def tree(
  f: Field, p: Vec, h: float, spread: float, color: Color = MOSS
) -> None:
  x, y, z = p
  rng = f.rng
  elbow = np.array([x - 0.07 * h, y + 0.035 * h, z + 0.47 * h])
  f.beam(p, elbow, h * 0.027, BARK)
  f.beam(elbow, (x + h * 0.034, y, z + 0.82 * h), 0.021 * h, BARK)
  for i in range(14):
    a = i * 2.4 + rng.uniform(-0.3, 0.3)
    extent = spread * math.sqrt((i + 0.5) / 14)
    bx, by = x + math.cos(a) * extent, y + math.sin(a) * extent
    bz = z + h * (
      1 - 0.30 * (extent / spread) ** 1.7 + rng.uniform(-0.08, 0.045)
    )
    joint = (x + (bx - x) * 0.68, y + (by - y) * 0.68, bz - 0.25 * h)
    f.beam(elbow, joint, 0.013 * h, BARK)
    f.beam(joint, (bx, by, bz), 0.009 * h, BARK)
    crown = spread * rng.uniform(0.28, 0.45)
    with f.moving('foliage', (joint[0], joint[1], joint[2])):
      for _ in range(92):
        angle, rad = rng.uniform(0, TAU), math.sqrt(rng.random())
        px, py = math.cos(angle) * rad, math.sin(angle) * rad
        lift = math.sqrt(1 - rad**2) * rng.uniform(-0.4, 1)
        lit = 0.40 + 0.25 * lift - 0.18 * px - 0.08 * py
        c = mix(mix(color, INK, 0.38), mix(color, SAGE, 0.74), lit)
        s = crown * rng.uniform(0.065, 0.19)
        f.dab(
          (bx + px * crown, by + py * crown, bz + lift * crown * 0.67),
          (s * 1.25, s, s * 0.78),
          f.tone(c, 0.31),
        )


def reeds(f: Field, p: Vec, n: int, height: float) -> None:
  x, y, z = p
  rng = f.rng
  with f.moving('reed', p):
    for _ in range(n):
      dx, dy = rng.normal(0, height * 0.24, 2)
      h = height * rng.uniform(0.45, 1.15)
      tip = (x + dx * 1.75 + 0.12 * h, y + dy * 1.65, z + h)
      c = mix(PINE, SAGE, rng.random())
      f.beam((x + dx, y + dy, z), tip, 0.016 + 0.012 * h, c)
      if rng.random() < 0.3:
        f.dab(tip, (0.024, 0.026, 0.065 * h), f.tone(BARK))


def pennant(f: Field, foot: Vec, h: float, fork: bool = False) -> None:
  x, y, z = foot
  f.beam(foot, (x, y, z + h), 0.032, BARK)
  f.ball((x, y, z + h + 0.035), 0.043, PALE)
  with f.moving('flag', (x, y, z + h)):
    for i in range(24):
      t = i / 24
      # Two square tails have a V-shaped notch; the lock pennant ends in one point.
      for j in range(12):
        v = (j + 0.5) / 12
        if t > (1 - 0.52 * (1 - abs(2 * v - 1)) if fork else 1 - v * 0.8):
          continue
        f.dab(
          (
            x + t * 0.94,
            y + 0.10 * math.sin(t * 8),
            z + h - 0.06 - v * 0.35 - 0.05 * t,
          ),
          (0.036, 0.022, 0.027),
          f.tone(SAGE if fork else SALMON, 0.08),
        )


def skiff(f: Field, p: Vec, size: float) -> None:
  x, y, z = p
  for i in range(41):
    t = -1 + i / 20
    width = 0.31 * (1 - t * t)
    for side in (-1, 1):
      for j in range(3):
        f.dab(
          (
            x + t * size,
            y + side * width * size * (0.66 + 0.17 * j),
            z + size * (0.065 * j + 0.13 * t**4),
          ),
          (0.064 * size, 0.036 * size, 0.044 * size),
          (BARK, TIMBER, PALE)[j],
        )
    f.dab(
      (x + t * size, y, z + 0.022 * size),
      (0.063 * size, max(0.022, width * size * 0.67), 0.042 * size),
      BARK,
    )
  for t in (-0.42, 0.26):
    f.beam(
      (x + t * size, y - 0.23 * size, z + 0.13 * size),
      (x + t * size, y + 0.23 * size, z + 0.13 * size),
      0.04 * size,
      TIMBER,
    )


def keeper(f: Field, p: Vec, coat: Color) -> None:
  x, y, z = p
  f.beam((x - 0.053, y, z), (x - 0.045, y, z + 0.20), 0.026, INK)
  f.beam((x + 0.056, y, z), (x + 0.043, y, z + 0.20), 0.026, INK)
  f.dab((x, y, z + 0.29), (0.085, 0.064, 0.128), coat)
  f.ball((x, y, z + 0.48), 0.063, PALE)
  f.dab((x, y, z + 0.52), (0.09, 0.077, 0.026), BARK)
  f.beam((x - 0.06, y, z + 0.35), (x - 0.12, y - 0.05, z + 0.22), 0.027, coat)

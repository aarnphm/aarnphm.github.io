"""The keeper's light and the boat channel."""

import math
from itertools import pairwise

import numpy as np

from banks import keeper, TAU, bank, pennant, pool, reeds, skiff
from splats import (
  BARK,
  INK,
  PALE,
  PINE,
  ROCK,
  RUST,
  SALMON,
  STONE,
  TIMBER,
  Field,
  mix,
)


def lantern(f: Field) -> None:
  pool(f, 0.43, -0.30, -0.42, 4.30, 2.97, 0.74)
  bank(f, (-0.98, 0.53, 0.27), (2.29, 1.68), 1.06, 1.22, ROCK)
  bank(f, (2.54, 0.69, -0.19), (0.71, 0.51), 0.45, 0.6, ROCK)
  cx, cy = -1.09, 0.60
  profile = [
    (0.29, 0.87, ROCK),
    (0.56, 0.87, ROCK),
    (0.68, 0.71, PALE),
    (2.01, 0.56, PALE),
    (2.04, 0.56, RUST),
    (2.42, 0.52, RUST),
    (2.45, 0.52, PALE),
    (3.20, 0.45, PALE),
  ]
  angles = [TAU * i / 8 + math.pi / 8 for i in range(9)]
  for (z, r, c), (z2, r2, _) in pairwise(profile):
    for j in range(8):
      a, b = angles[j : j + 2]
      light = 0.09 + 0.22 * (0.5 + 0.5 * math.cos((a + b) / 2 + 0.55))
      col = mix(c, INK, light)
      levels = max(2, math.ceil((z2 - z) / 0.088))
      for t in np.linspace(0, 1, levels):
        radius = r + (r2 - r) * t
        for v in np.linspace(0, 1, 9):
          dx = (1 - v) * math.cos(a) + v * math.cos(b)
          dy = (1 - v) * math.sin(a) + v * math.sin(b)
          f.dab(
            (cx + radius * dx, cy + radius * dy, z + t * (z2 - z)),
            (0.063, 0.063, 0.071),
            f.tone(col, 0.095),
          )
  for z, radius, c in [
    (3.18, 0.83, BARK),
    (3.28, 0.86, PALE),
    (3.72, 0.82, INK),
    (4.34, 0.59, INK),
    (4.42, 0.70, BARK),
  ]:
    f.ring((cx, cy, z), (radius, 0, 0), (0, radius, 0), 0.045, c, 8)
  for i, a in enumerate(angles[:-1]):
    ux, uy = math.cos(a), math.sin(a)
    f.beam(
      (cx + 0.83 * ux, cy + 0.83 * uy, 3.23),
      (cx + 0.83 * ux, cy + 0.83 * uy, 3.72),
      0.027,
      BARK,
    )
    f.beam(
      (cx + 0.57 * ux, cy + 0.57 * uy, 3.27),
      (cx + 0.57 * ux, cy + 0.57 * uy, 4.40),
      0.037,
      INK,
    )
    f.beam(
      (cx + 0.44 * ux, cy + 0.44 * uy, 2.90),
      (cx + 0.80 * ux, cy + 0.80 * uy, 3.22),
      0.052,
      TIMBER,
    )
    for t in np.linspace(0, 0.99, 15):
      r = 0.71 * (1 - t) ** 0.85
      for v in np.linspace(0, 1, 11):
        bx = (1 - v) * ux + v * math.cos(angles[i + 1])
        by = (1 - v) * uy + v * math.sin(angles[i + 1])
        f.dab(
          (cx + r * bx, cy + r * by, 4.41 + 0.64 * t),
          (0.059, 0.059, 0.04),
          f.tone(mix(PINE, INK, 0.15 + 0.38 * (1 + ux) / 2)),
        )
  with f.moving('lamp', (cx, cy, 3.88)):
    f.dab((cx, cy, 3.88), (0.23, 0.23, 0.40), SALMON)
  for z in (3.62, 3.82, 4.02, 4.16):
    f.ring((cx, cy, z), (0.22, 0, 0), (0, 0.22, 0), 0.02, PALE)
  f.beam((cx, cy, 4.95), (cx, cy, 5.50), 0.027, INK)
  f.beam((cx - 0.26, cy, 5.29), (cx + 0.26, cy, 5.29), 0.023, BARK)
  f.dab((cx - 0.24, cy, 5.29), (0.10, 0.028, 0.067), RUST)
  for z in (1.18, 2.64):
    f.dab(
      (cx + 0.17, cy - (0.54 if z > 2 else 0.63), z), (0.088, 0.042, 0.18), INK
    )
  f.box((cx - 0.24, cy - 0.72, 0.52), (0.39, 0.11, 0.69), BARK, 0.072)
  for i in range(3):
    f.box(
      (cx - 0.27, cy - 0.83 - i * 0.09, 0.48 - i * 0.085),
      (0.46, 0.12, 0.10),
      STONE,
      0.072,
    )
  for i in range(25):
    x = -0.80 + i * 0.142
    f.box((x, -1.03, 0.13), (0.135, 0.65, 0.092), f.tone(TIMBER, 0.21), 0.11)
  for x in (-0.68, 0.36, 1.48, 2.54):
    for y in (-0.97, -0.45):
      f.beam((x, y, -0.44), (x, y, 0.39), 0.057, BARK)
  with f.moving('boat', (1.68, -1.66, -0.34)):
    skiff(f, (1.68, -1.66, -0.34), 0.98)
  with f.moving('line', (2.54, -0.97, 0.35)):
    for i in range(9):
      t = i / 9
      f.beam(
        (
          2.54 - t * 0.18,
          -0.97 - 0.62 * t,
          0.35 - 0.50 * t - 0.13 * math.sin(t * math.pi),
        ),
        (
          2.54 - (t + 1 / 9) * 0.18,
          -0.97 - 0.62 * (t + 1 / 9),
          0.35 - 0.50 * (t + 1 / 9) - 0.13 * math.sin((t + 1 / 9) * math.pi),
        ),
        0.016,
        TIMBER,
      )
  keeper(f, (0.43, -0.69, 0.22), RUST)
  pennant(f, (1.48, -0.44, 0.23), 1.22)
  # Three terns circle above the leeward side of the wharf.
  for x, y, z, scale, tilt in [
    (1.35, 0.35, 3.14, 0.68, 0.20),
    (2.32, 0.48, 2.91, 0.50, -0.21),
    (1.92, 0.68, 3.44, 0.44, 0.12),
  ]:
    with f.moving('tern', (x, y, z)):
      f.dab((x, y, z), (0.14 * scale, 0.055 * scale, 0.066 * scale), PALE)
      f.ball((x - 0.13 * scale, y, z + 0.047 * scale), 0.05 * scale, INK)
      f.beam(
        (x - 0.14 * scale, y, z + 0.04 * scale),
        (x - 0.23 * scale, y, z + 0.023 * scale),
        0.02 * scale,
        RUST,
      )
      for sign in (-1, 1):
        elbow = (
          x + 0.12 * sign * scale,
          y + 0.26 * sign * scale,
          z + (0.18 + sign * tilt) * scale,
        )
        tip = (
          x + (0.17 + 0.32 * sign) * scale,
          y + 0.45 * sign * scale,
          z + (0.09 + sign * tilt * 1.5) * scale,
        )
        f.beam((x, y, z), elbow, 0.043 * scale, PALE)
        f.beam(elbow, tip, 0.026 * scale, INK)
  for a in np.linspace(0.20, 2.85, 10):
    reeds(
      f, (cx + 1.59 * math.cos(a), cy + 0.85 * math.sin(a), 0.28), 18, 0.68
    )

"""The glazed reed nursery."""

from contextlib import nullcontext

import math

import numpy as np

from banks import keeper, bank, pennant, pool, reeds, tree
from splats import (
  BARK,
  FOAM,
  INK,
  MOSS,
  PALE,
  PAPER,
  PINE,
  REED,
  ROCK,
  RUST,
  SALMON,
  STONE,
  TIMBER,
  Field,
  mix,
)


def glasshouse(f: Field) -> None:
  pool(f, -0.35, -0.85, -0.85, 3.62, 2.36, 0.8)
  bank(f, (0, 0.08, 0.10), (3.89, 2.48), 1.25, 0.45, REED)
  bank(f, (-0.44, 0.86, 0.64), (2.96, 1.50), 0.62, 0.9, MOSS)
  tree(f, (-2.85, 1.14, 0.58), 3.18, 0.77, PINE)
  tree(f, (1.84, 1.65, 0.63), 2.03, 0.66)
  x0, x1, cy, r, z0, spring = -2.04, 1.79, 0.58, 0.91, 0.68, 1.61
  f.box((x0, cy - r, z0), (x1 - x0, 2 * r, 0.21), ROCK, 0.18)
  # Iron barrel vault, clear panes and three lengths of linen nursery shade.
  for i in range(10):
    x = x0 + i * (x1 - x0) / 9
    for s in (-1, 1):
      f.beam((x, cy + s * r, z0 + 0.19), (x, cy + s * r, spring), 0.035, INK)
    for j in range(20):
      a, b = math.pi * j / 20, math.pi * (j + 1) / 20
      f.beam(
        (x, cy + r * math.cos(a), spring + r * math.sin(a)),
        (x, cy + r * math.cos(b), spring + r * math.sin(b)),
        0.032,
        INK,
      )
  for j in range(9):
    a = math.pi * j / 8
    y, z = cy + r * math.cos(a), spring + r * math.sin(a)
    f.beam((x0, y, z), (x1, y, z), 0.034, mix(INK, PALE, 0.25))
  for i in range(9):
    x = x0 + (i + 0.5) * (x1 - x0) / 9
    for j in range(30):
      a = math.pi * (j + 0.5) / 30
      awning = i in (1, 4, 7) and 0.75 < a < 2.28
      color = mix(SALMON, PALE, 0.42) if awning else mix(FOAM, PAPER, 0.55)
      with f.moving('linen', (x, cy, spring)) if awning else nullcontext():
        for xx in np.linspace(x - 0.15, x + 0.15, 4):
          f.dab(
            (xx, cy + r * math.cos(a), spring + r * math.sin(a)),
            (0.066, 0.056, 0.056),
            color,
            opacity=0.95 if awning else 0.105,
          )
  for y in (cy - r, cy + r):
    f.beam((x0, y, 1.15), (x1, y, 1.15), 0.026, BARK)
  # The open gable has a central doorway and a radial fanlight.
  for x in (x0, x1):
    for y in (cy - 0.31, cy + 0.31):
      f.beam((x, y, z0), (x, y, spring + 0.26), 0.033, INK)
    for a in np.linspace(0.16, math.pi - 0.16, 7):
      f.beam(
        (x, cy, spring),
        (x, cy + r * math.cos(a), spring + r * math.sin(a)),
        0.019,
        INK,
      )
    f.beam((x, cy - r, spring), (x, cy + r, spring), 0.031, INK)
    f.beam((x, cy, spring + r), (x, cy, spring + r + 0.22), 0.021, BARK)
  for x in np.arange(-1.86, 1.7, 0.32):
    for y in (0.02, 0.91):
      reeds(f, (x, y, 0.89), 12, f.rng.uniform(0.40, 0.70))
  # Outside, the three raised beds follow the glazing bays.
  for cx in (-1.68, -0.35, 0.98):
    y, z = -1.15, 0.19
    f.box((cx - 0.48, y - 0.39, z), (0.96, 0.79, 0.16), BARK, 0.13)
    for s in (-1, 1):
      f.beam(
        (cx - 0.48, y + s * 0.39, z + 0.17),
        (cx + 0.48, y + s * 0.39, z + 0.17),
        0.043,
        TIMBER,
      )
    for xx in np.linspace(cx - 0.34, cx + 0.34, 4):
      for yy in (y - 0.21, y + 0.18):
        reeds(f, (xx, yy, z + 0.17), 10, 0.36)
        with f.moving('reed', (xx, yy, z + 0.17)):
          for _ in range(3):
            f.ball(
              (
                xx + f.rng.normal(0, 0.045),
                yy + f.rng.normal(0, 0.05),
                z + 0.50,
              ),
              0.041,
              mix(SALMON, PALE, f.rng.random()),
            )
  for i in range(5):
    f.box(
      (1.86 + i * 0.18, 0.16, 0.57 - i * 0.105),
      (0.20, 0.78, 0.15),
      STONE,
      0.12,
    )
  for i, (x, y) in enumerate([(2.35, 1.15), (2.67, 1.03), (2.55, 1.39)]):
    z = 0.13
    for j in range(5):
      r = 0.09 + 0.012 * j
      f.ring((x, y, z + j * 0.049), (r, 0, 0), (0, r, 0), 0.031, RUST, 12)
    reeds(f, (x, y, z + 0.16), 8, 0.38 + 0.06 * i)
  pennant(f, (2.50, -0.13, 0.15), 1.66, True)
  keeper(f, (1.79, -0.96, 0.19), PINE)
  for p in [(-3.1, -0.47, 0.11), (2.48, -1.03, 0.13), (-2.18, -1.45, 0.12)]:
    reeds(f, p, 19, 0.46)

  # Painted cabbage whites loop back through the cut-flower beds.
  for x, y, z in [(-1.32, -1.28, 1.12), (0.63, -1.04, 1.39)]:
    with f.moving('butterfly', (x, y, z)):
      f.dab((x, y, z), (0.094, 0.027, 0.026), BARK)
      for side in (-1, 1):
        for j in range(8):
          t = (j + 0.5) / 8
          f.dab(
            (x + 0.055 * t, y + side * 0.22 * t, z + 0.07 * t),
            (0.087 * (1 - 0.42 * t), 0.031, 0.024),
            RUST if j == 7 else PALE,
          )

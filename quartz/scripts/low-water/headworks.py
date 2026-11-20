"""The mill and its twin sluices."""

import math

import numpy as np

from banks import keeper, TAU, bank, pennant, pool, reeds, tree
from splats import (
  BARK,
  FOAM,
  INK,
  PALE,
  ROCK,
  RUST,
  SALMON,
  STONE,
  TIMBER,
  WATER,
  Field,
  Vec,
  mix,
)


def cottage(f: Field, p: Vec) -> None:
  x, y, z = p
  w, d, wall, rise = 1.77, 1.43, 1.18, 0.83
  f.box(p, (w, d, wall), STONE)
  for side in (0, 1):
    roof_y = y - 0.16 + side * (d + 0.32)
    run = (0.5 - side) * (d + 0.32)
    for i in range(11):
      for j in range(6):
        t = j / 6
        xx = x - 0.17 + i * (w + 0.34) / 11
        yy = roof_y + run * t
        zz = z + wall + rise * t
        color = mix(RUST, SALMON, 0.2 + 0.43 * f.rng.random())
        f.panel(
          (xx, yy, zz),
          ((w + 0.34) / 11, 0, 0),
          (0, run / 6, rise / 6),
          color,
          0.1,
        )
  for i in range(13):
    f.beam(
      (x - 0.18 + i * 0.165, y + d / 2, z + wall + rise),
      (x - 0.01 + i * 0.165, y + d / 2, z + wall + rise),
      0.054,
      f.tone(RUST, 0.24),
    )
  for side in (0, 1):
    for j in range(1, 6):
      t = j / 6
      yy = y - 0.16 + side * (d + 0.32) + (0.5 - side) * (d + 0.32) * t
      zz = z + wall + rise * t
      f.beam((x - 0.16, yy, zz), (x + w + 0.16, yy, zz), 0.018, RUST)
  for end in (x, x + w):
    for j in range(12):
      t = (j + 0.5) / 12
      f.beam(
        (end, y + d * t, z + wall),
        (end, y + d * t, z + wall + rise * (1 - abs(t * 2 - 1))),
        0.055,
        f.tone(TIMBER),
      )
  f.box((x + 0.65, y - 0.042, z), (0.48, 0.05, 0.85), BARK, 0.105)
  for xx in (x + 0.25, x + 1.41):
    f.box((xx, y - 0.04, z + 0.48), (0.25, 0.046, 0.4), INK, 0.085)
    f.beam(
      (xx + 0.12, y - 0.07, z + 0.48),
      (xx + 0.12, y - 0.07, z + 0.88),
      0.02,
      PALE,
    )
  f.box((x + 0.14, y + 0.89, z + 1.29), (0.26, 0.32, 1.06), ROCK, 0.12)
  f.box((x + 0.11, y + 0.86, z + 2.31), (0.32, 0.38, 0.12), RUST, 0.09)


def half_gate(f: Field) -> None:
  pool(f, 0, -0.30, -0.83, 4.2, 3.25, 0.3)
  bank(f, (-2.40, 0.65, 0.32), (1.69, 1.52), 1.35, 1.7)
  bank(f, (2.19, 0.82, 0.23), (1.48, 1.53), 1.24, 0.1)
  tree(f, (-3.46, 1.14, 0.34), 3.32, 0.96)
  cottage(f, (-3.31, -0.56, 0.34))
  for x in (-1.51, 0.16, 1.83):
    for j in range(6):
      f.box(
        (x - 0.21, -0.42, -0.77 + j * 0.227),
        (0.43, 0.78, 0.222),
        mix(ROCK, STONE, 0.62 * f.rng.random()),
        0.136,
      )
  for cx in (-0.675, 0.995):
    r, spring = 0.64, 0.54
    for i in range(15):
      t = math.pi * (i + 0.5) / 15
      for rr in np.linspace(r, r + 0.23, 4):
        x, z = cx + rr * math.cos(t), spring + rr * math.sin(t)
        c = mix(STONE, PALE, 0.53 * ((i * 7) % 13) / 13)
        f.beam((x, -0.45, z), (x, 0.35, z), 0.068, c)
    for x in np.arange(cx - 0.833, cx + 0.833, 0.105):
      start = spring + math.sqrt(max(0, (r + 0.17) ** 2 - (x - cx) ** 2))
      f.panel(
        (x, -0.40, start), (0.112, 0, 0), (0, 0, 1.56 - start), STONE, 0.105
      )
    # The gates hang at different heights; water spills under their boards.
    for j in range(5):
      z = 0.48 + j * 0.135 - (0.27 if cx < 0 else 0)
      f.box((cx - 0.56, 0.11, z), (1.12, 0.12, 0.13), TIMBER, 0.11)
    f.beam((cx, 0.13, 0.95), (cx, 0.13, 2.13), 0.039, INK)
    with f.moving('fall', (cx, -0.55, -0.03)):
      for i in range(36):
        x = cx + f.rng.uniform(-0.55, 0.55)
        y = -0.55 + f.rng.uniform(-0.09, 0.05)
        f.beam(
          (x, y, -0.03),
          (x + 0.037, y - 0.18, -0.80),
          0.028,
          mix(WATER, FOAM, f.rng.uniform(0.25, 0.95)),
        )
  f.box((-1.89, -0.51, 1.52), (4.16, 1.02, 0.17), PALE, 0.16)
  for y in (-0.45, 0.45):
    for x in np.linspace(-1.84, 2.22, 8):
      f.beam((x, y, 1.69), (x, y, 2.12), 0.036, BARK)
    f.beam((-1.84, y, 2.1), (2.22, y, 2.1), 0.038, TIMBER)
  # Open wheel, two iron tires, twelve oak paddles and crossed spokes.
  x, z, r = -2.15, 0.32, 1.05
  with f.moving('wheel', (x, -1.31, z)):
    for y in (-1.53, -1.09):
      f.ring((x, y, z), (r, 0, 0), (0, 0, r), 0.045, INK, 48)
      f.ring((x, y, z), (r * 0.85, 0, 0), (0, 0, r * 0.85), 0.039, TIMBER)
      for i in range(10):
        a = i * TAU / 10
        f.beam(
          (x, y, z),
          (x + r * math.cos(a), y, z + r * math.sin(a)),
          0.033,
          TIMBER,
        )
    for i in range(16):
      a = i * TAU / 16
      xx, zz = x + r * math.cos(a), z + r * math.sin(a)
      f.panel(
        (xx, -1.56, zz),
        (0, 0.48, 0),
        (-0.18 * math.sin(a), 0, 0.18 * math.cos(a)),
        RUST,
        0.082,
      )
  f.beam((x, -1.67, z), (x, -0.35, z), 0.11, BARK)
  for i in range(8):
    f.box(
      (1.85, -0.5 - i * 0.19, 1.46 - i * 0.19), (0.74, 0.22, 0.17), STONE, 0.12
    )
  f.box((1.62, -2.22, -0.005), (1.10, 0.48, 0.14), TIMBER, 0.115)
  for x in (1.72, 2.62):
    f.beam((x, -2.10, -0.83), (x, -2.10, 0.24), 0.055, BARK)
  for x, y, radius in [
    (-0.48, -1.29, 0.39),
    (0.81, -1.46, 0.52),
    (0.15, -2.05, 0.30),
  ]:
    with f.moving('wake', (x, y, -0.785)):
      for a in np.linspace(math.pi * 1.08, math.pi * 1.94, 15):
        f.dab(
          (x + radius * math.cos(a), y + 0.41 * radius * math.sin(a), -0.785),
          (0.068, 0.018, 0.014),
          FOAM,
        )
  pennant(f, (1.98, 0.43, 1.7), 1.28)
  keeper(f, (0.42, -0.15, 1.70), RUST)
  for p in [(-3.45, 0.02, 0.32), (2.9, 0.1, 0.25), (2.75, -0.30, 0.24)]:
    reeds(f, p, 28, 0.48)

  for cx in (-0.675, 0.995):
    with f.moving('spray', (cx, -0.82, -0.80)):
      for _ in range(46):
        dx, dy = f.rng.uniform(-0.45, 0.45), f.rng.uniform(-0.18, 0.10)
        f.dab(
          (cx + dx, -0.82 + dy, -0.79 + f.rng.uniform(0, 0.16)),
          (0.023, 0.023, 0.038),
          FOAM,
        )

"""Brushes for Low Water. Author in metres on an XY ground plane, with Z up."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

Vec = tuple[float, float, float]
Color = tuple[int, int, int]
INK = (49, 54, 45)
BARK = (90, 78, 59)
TIMBER = (148, 123, 85)
PALE = (236, 224, 191)
STONE = (171, 164, 142)
ROCK = (119, 122, 106)
MOSS = (137, 148, 98)
SAGE = (205, 213, 151)
PINE = (86, 106, 78)
REED = (171, 179, 115)
SALMON = (253, 178, 162)
RUST = (168, 106, 85)
WATER = (124, 157, 146)
FOAM = (221, 229, 207)
PAPER = (255, 252, 240)


def mix(a: Color, b: Color, t: float) -> Color:
  return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


def unit(v: Sequence[float]) -> NDArray:
  a = np.array(v, dtype=float)
  return a / np.linalg.norm(a)


class MotionGroup(TypedDict):
  kind: str
  start: int
  stop: int
  pivot: Vec


class Field:
  def __init__(self, seed: int):
    self.rng = np.random.default_rng(seed)
    self.rows: list[tuple] = []
    self.groups: list[MotionGroup] = []

  @contextmanager
  def moving(self, kind: str, pivot: Vec) -> Iterator[None]:
    """Bind strokes emitted by this brush to their pivot in exported Y-up space."""
    start = len(self.rows)
    yield
    x, y, z = pivot
    origin = (round(float(x), 4), round(float(z), 4), round(float(-y), 4))
    if (
      self.groups
      and self.groups[-1]['stop'] == start
      and self.groups[-1]['kind'] == kind
      and self.groups[-1]['pivot'] == origin
    ):
      self.groups[-1]['stop'] = len(self.rows)
    else:
      self.groups.append(
        MotionGroup(kind=kind, start=start, stop=len(self.rows), pivot=origin)
      )

  def dab(
    self,
    p: Sequence[float],
    scales: Vec,
    color: Color,
    quat: Sequence[float] = (0, 0, 0, 1),
    opacity: float = 0.96,
  ) -> None:
    self.rows.append((*p, *scales, *color, opacity, *quat))

  def ball(self, p: Sequence[float], radius: float, color: Color) -> None:
    self.dab(p, (radius,) * 3, color)

  def tone(self, color: Color, variation: float = 0.06) -> Color:
    noise = self.rng.uniform(-variation, variation)
    return mix(color, INK if noise < 0 else PAPER, abs(noise))

  def beam(
    self, a: Sequence[float], b: Sequence[float], r: float, color: Color
  ) -> None:
    # Short overlapping ellipsoids keep the ends of a long timber from tapering.
    start = np.asarray(a)
    delta = np.asarray(b) - start
    length = np.linalg.norm(delta)
    if length < 1e-6:
      return
    v = delta / length
    # Quaternion rotating local z onto v, including the antiparallel pole.
    q = unit((-v[1], v[0], 0, 1 + v[2])) if v[2] > -0.99999 else (1, 0, 0, 0)
    n = max(1, math.ceil(length / (r * 5)))
    for i in range(n):
      self.dab(
        start + delta * ((i + 0.5) / n),
        (r, r, length / n * 0.63),
        self.tone(color, 0.038),
        q,
      )

  def panel(
    self,
    a: Sequence[float],
    u: Sequence[float],
    v: Sequence[float],
    color: Color,
    step: float = 0.15,
    opacity: float = 0.97,
  ) -> None:
    a, u, v = (np.asarray(item, dtype=float) for item in (a, u, v))
    nu, nv = (
      max(1, math.ceil(np.linalg.norm(edge) / step)) for edge in (u, v)
    )
    normal = unit(np.cross(u, v))
    quat = Rotation.from_matrix(
      np.column_stack((unit(u), np.cross(normal, unit(u)), normal))
    ).as_quat()
    scales = (
      np.linalg.norm(u) / nu * 0.67,
      np.linalg.norm(v) / nv * 0.67,
      step * 0.12,
    )
    for i in range(nu):
      for j in range(nv):
        jitter = self.rng.uniform(-0.13, 0.13, 2)
        p = (
          a
          + u * ((i + 0.5 + jitter[0]) / nu)
          + v * ((j + 0.5 + jitter[1]) / nv)
        )
        self.dab(p, scales, self.tone(color), quat, opacity)

  def box(self, p: Vec, size: Vec, color: Color, step: float = 0.23) -> None:
    x, y, z = p
    w, d, h = size
    self.panel(p, (w, 0, 0), (0, 0, h), mix(color, INK, 0.10), step)
    self.panel(p, (0, d, 0), (0, 0, h), color, step)
    self.panel(
      (x + w, y, z), (0, d, 0), (0, 0, h), mix(color, INK, 0.27), step
    )
    self.panel(
      (x, y + d, z), (w, 0, 0), (0, 0, h), mix(color, INK, 0.20), step
    )
    self.panel(
      (x, y, z + h), (w, 0, 0), (0, d, 0), mix(color, PAPER, 0.16), step
    )

  def ring(
    self, center: Vec, u: Vec, v: Vec, r: float, color: Color, n: int = 36
  ) -> None:
    position = np.array(center)
    points = [
      position
      + np.array(u) * math.cos(i * math.tau / n)
      + np.array(v) * math.sin(i * math.tau / n)
      for i in range(n)
    ]
    for i in range(n):
      self.beam(points[i - 1], points[i], r, color)

  def save(self, path: Path) -> None:
    # Interleaved 32-byte .splat records: Y-up positions, linear scales, RGBA, wxyz.
    a = np.asarray(self.rows)
    world = Rotation.from_euler('x', -90, degrees=True)
    q = (world * Rotation.from_quat(a[:, 10:14])).as_quat()[:, [3, 0, 1, 2]]
    dtype = [
      ('xyz', '<f4', 3),
      ('scale', '<f4', 3),
      ('rgba', 'u1', 4),
      ('quat', 'u1', 4),
    ]
    records = np.empty(len(a), dtype=dtype)
    records['xyz'] = world.apply(a[:, :3])
    records['scale'] = a[:, 3:6]
    records['rgba'][:, :3] = a[:, 6:9]
    records['rgba'][:, 3] = np.rint(a[:, 9] * 255)
    records['quat'] = np.clip(np.rint(q * 128 + 128), 0, 255)
    path.write_bytes(records.tobytes())

"""Bake the three models, then paint each plate from its serialized Gaussian records."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image
from scipy.ndimage import maximum_filter
from scipy.spatial.transform import Rotation

from splats import INK, PAPER, Field, unit
from estuary import lantern
from headworks import half_gate
from nursery import glasshouse

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'quartz/static/low-water'
SCENES = [
  ('half-gate', half_gate, 47, 23, 19),
  ('third-house', glasshouse, 81, 32, 22),
  ('sixth-light', lantern, 290, 24, 18),
]


def shade(f: Field) -> None:
  a = np.asarray(f.rows)
  light = unit((-0.55, -0.65, 1))
  right = unit(np.cross(light, (0, 0, 1)))
  up = np.cross(right, light)
  uv = np.column_stack((a[:, :3] @ right, a[:, :3] @ up))
  depth = a[:, :3] @ light
  xy = np.rint((uv - uv.min(axis=0)) * 15).astype(int) + 3
  shadow = np.full(tuple(xy.max(axis=0) + 4), -100.0)
  # Air and fabric transmit sunlight. Broad opaque strokes share a small shadow map.
  opaque = a[:, 9] > 0.6
  np.maximum.at(shadow, tuple(xy[opaque].T), depth[opaque])
  blocker = maximum_filter(shadow, size=5)[tuple(xy.T)] - depth
  factor = np.clip((blocker - 0.23) * 1.45, 0, 1) * 0.34
  a[:, 6:9] += (INK - a[:, 6:9]) * factor[:, None]
  f.rows = list(map(tuple, a))


def read_model(path: Path):
  raw = path.read_bytes()
  floats = np.frombuffer(raw, dtype='<f4').reshape(-1, 8)
  packed = np.frombuffer(raw, dtype='u1').reshape(-1, 32)
  quat = (packed[:, [29, 30, 31, 28]].astype(float) - 128) / 128
  basis = Rotation.from_quat(quat).as_matrix() * floats[:, None, 3:6]
  return floats[:, :3].astype(float), basis, packed[:, 24:28].astype(float)


@njit(cache=True)
def paint(image, centers, ellipse, rgba, order):
  height, width = image.shape[:2]
  for k in order:
    x, y = centers[k]
    xx, xy, yy = ellipse[k]
    det = xx * yy - xy * xy
    rx, ry = 2.8 * math.sqrt(xx), 2.8 * math.sqrt(yy)
    for iy in range(
      max(0, math.floor(y - ry)), min(height, math.ceil(y + ry) + 1)
    ):
      dy = iy + 0.5 - y
      for ix in range(
        max(0, math.floor(x - rx)), min(width, math.ceil(x + rx) + 1)
      ):
        dx = ix + 0.5 - x
        v = (yy * dx * dx - 2 * xy * dx * dy + xx * dy * dy) / det
        if v > 7.84:
          continue
        # Ink Studio's reference has cut-paper silhouettes. Clip the faint skirts
        # of each Gaussian for the plate while retaining its elliptical kernel.
        brush = min(1.0, max(0.0, (math.exp(-0.5 * v) - 0.28) / 0.46))
        alpha = brush * rgba[k, 3] / 255
        for channel in range(3):
          image[iy, ix, channel] += alpha * (
            rgba[k, channel] - image[iy, ix, channel]
          )
  return image


def project(model, yaw: float, pitch: float, size: tuple[int, int]):
  p, axes, rgba = model
  a, b = np.radians((yaw, pitch))
  eye = np.array((
    math.sin(a) * math.cos(b),
    math.sin(b),
    math.cos(a) * math.cos(b),
  ))
  right = unit(np.cross((0, 1, 0), eye))
  up = np.cross(eye, right)
  basis = np.stack((right, -up))
  xy = p @ basis.T
  lo, hi = xy.min(axis=0), xy.max(axis=0)
  center = (hi + lo) * 0.5
  target = basis.T @ center + eye * np.median(p @ eye)
  width, height = size
  span = max((hi[0] - lo[0]) / (width / height), hi[1] - lo[1]) * 1.16
  zoom = height / span
  uv = (xy - center) * zoom + np.array(size) * 0.5
  projected = (basis @ axes) * zoom
  cov = projected @ projected.transpose(0, 2, 1)
  ellipse = np.column_stack((
    cov[:, 0, 0] + 0.15,
    cov[:, 0, 1],
    cov[:, 1, 1] + 0.15,
  ))
  canvas = np.zeros((height, width, 3), dtype=np.float32) + np.asarray(
    PAPER, dtype=np.float32
  )
  picture = paint(canvas, uv, ellipse, rgba, np.argsort(p @ eye))
  return Image.fromarray(np.rint(picture).astype('u1')), dict(
    target=target.round(5).tolist(), span=round(span, 5)
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--plates-only', action='store_true')
  args = parser.parse_args()
  OUT.mkdir(exist_ok=True, parents=True)
  cameras = {}
  for name, draw, seed, yaw, pitch in SCENES:
    path = OUT / (name + '.splat')
    if not args.plates_only:
      field = Field(seed)
      draw(field)
      shade(field)
      field.save(path)
      (OUT / (name + '.motion.json')).write_text(
        json.dumps(
          {'count': len(field.rows), 'groups': field.groups},
          separators=(',', ':'),
        )
        + '\n'
      )
    model = read_model(path)
    plate, camera = project(model, yaw, pitch, (540, 405))
    plate.resize((1080, 810), Image.Resampling.NEAREST).save(
      OUT / (name + '.webp'), lossless=True, method=6
    )
    cameras[name] = dict(yaw=yaw, pitch=pitch, **camera)
    print(name, len(model[0]), cameras[name], flush=True)
  (OUT / 'cameras.json').write_text(json.dumps(cameras, indent=2) + '\n')


if __name__ == '__main__':
  main()

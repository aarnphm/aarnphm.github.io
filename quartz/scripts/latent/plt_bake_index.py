"""plt_bake.py's row format and the index it builds over the rows: rows/<row>.bin (write_row,
read_row), then index/, gloss/ and pooled.bin (build_index). The layouts are in plt_bake.py's
docstring."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b'PLTB'
VERSION = 1
POOL = 32
GLOSS = 3


def log(*args: object) -> None:
  print('[bake]', *args, flush=True)


def write_row(path: Path, spans, ids, acts_, src, w) -> None:
  T, L, K = ids.shape
  A, KA = src.shape[1], src.shape[2]
  with path.open('wb') as f:
    f.write(MAGIC + struct.pack('<6I', VERSION, T, L, K, A, KA))
    f.write(spans.astype('<u4').tobytes())
    f.write(ids.astype('<u2').tobytes())
    f.write(acts_.astype('<f2').tobytes())
    f.write(src.astype('<u2').tobytes())
    f.write(w.astype('<f2').tobytes())


def read_row(path: Path):
  raw = path.read_bytes()
  assert raw[:4] == MAGIC, path
  _, T, L, K, A, KA = struct.unpack('<6I', raw[4:28])
  o = 28
  out = {}
  for name, dt, shape in (
    ('spans', '<u4', (T, 2)),
    ('ids', '<u2', (T, L, K)),
    ('acts', '<f2', (T, L, K)),
    ('src', '<u2', (T, A, KA)),
    ('w', '<f2', (T, A, KA)),
  ):
    n = int(np.prod(shape)) * np.dtype(dt).itemsize
    out[name] = np.frombuffer(raw[o : o + n], dt).reshape(shape)
    o += n
  return out


def gloss_of(text16: bytes, spans: np.ndarray, rows, poss, acts_) -> str:
  """The distinct tokens a feature fires on hardest, as text: a label for features no one named."""
  seen: list[str] = []
  for r, p in zip(rows, poss):
    s, e = spans[r][p]
    raw = text16[r][2 * s : 2 * e].decode('utf-16-le', 'replace')
    t = raw.strip() or ('↵' if '\n' in raw else '␣')
    if t and t.lower() not in (x.lower() for x in seen):
      seen.append(t if len(t) <= 24 else f'{t[:23]}…')
    if len(seen) == GLOSS:
      break
  return ' · '.join(seen)


def build_index(
  out: Path,
  n_layers: int,
  M: int,
  keep: int,
  texts: dict[int, str] | None = None,
  group: int = 7,
) -> None:
  """index/L<ll>.bin, gloss/L<ll>.json and pooled.bin from rows/, in passes of `group` layers
  to bound memory. A gloss is a feature's strongest distinct tokens, from the row texts."""
  rows = sorted(out.glob('rows/*.bin'), key=lambda p: int(p.stem))
  log(f'index over {len(rows)} rows')
  if (
    len(rows) > 10000
  ):  # with the pdfs (~60k rows) seven layers at once is ~7 GB of entries
    group = 2
  (out / 'index').mkdir(exist_ok=True)
  (out / 'gloss').mkdir(exist_ok=True)
  text16 = {r: t.encode('utf-16-le') for r, t in (texts or {}).items()}
  spans: dict[int, np.ndarray] = {}
  pooled = {}
  for g0 in range(0, n_layers, group):
    layers = range(g0, min(g0 + group, n_layers))
    per = {l: [] for l in layers}
    for p in rows:
      r = int(p.stem)
      d = read_row(p)
      if g0 == 0:
        spans[r] = d['spans'].copy()
      T, _, K = d['ids'].shape
      pos = np.repeat(np.arange(T, dtype=np.uint16), K)
      for l in layers:
        f = d['ids'][:, l].ravel()
        a = d['acts'][:, l].ravel().astype(np.float32)
        live = a > 0
        f, a, ps = f[live], a[live], pos[live]
        per[l].append((f, np.full(len(f), r, np.uint32), ps, a))
        o = np.argsort(-a, kind='stable')
        uf, first = np.unique(f[o], return_index=True)
        best = np.argsort(-a[o][first], kind='stable')[:POOL]
        pooled.setdefault(r, {})[l] = (uf[best], a[o][first][best])
    for l in layers:
      f, r, pos, a = (np.concatenate(c) for c in zip(*per.pop(l)))
      o = np.lexsort((-a, f))
      f, r, pos, a = f[o], r[o], pos[o], a[o]
      starts = np.searchsorted(f, np.arange(M))
      k = (np.arange(len(f)) - starts[f]) < keep
      counts = np.bincount(f[k], minlength=M).astype('<u4')
      with (out / 'index' / f'L{l:02d}.bin').open('wb') as fh:
        fh.write(counts.tobytes())
        fh.write(r[k].astype('<u4').tobytes())
        fh.write(pos[k].astype('<u2').tobytes())
        fh.write(a[k].astype('<f2').tobytes())
      if text16:
        fk, rk, pk, ak = f[k], r[k], pos[k], a[k]
        bounds = np.searchsorted(fk, np.arange(M + 1))
        gloss = {}
        for fi in np.flatnonzero(counts):
          lo, hi = bounds[fi], bounds[fi + 1]
          rows_ = [int(x) for x in rk[lo:hi] if int(x) in text16]
          if rows_:
            sel = [i for i in range(lo, hi) if int(rk[i]) in text16]
            gloss[int(fi)] = gloss_of(text16, spans, rk[sel], pk[sel], ak[sel])
        (out / 'gloss' / f'L{l:02d}.json').write_text(
          json.dumps(gloss, ensure_ascii=False)
        )
    log(f'index layers {layers.start}-{layers.stop - 1}')
  with (out / 'pooled.bin').open('wb') as fh:
    order = sorted(pooled)
    fh.write(struct.pack('<3I', len(order), n_layers, POOL))
    for r in order:
      fh.write(struct.pack('<I', r))
      for l in range(n_layers):
        ids, acts_ = pooled[r][l]
        pad = POOL - len(ids)
        fh.write(np.pad(ids, (0, pad)).astype('<u2').tobytes())
        fh.write(np.pad(acts_, (0, pad)).astype('<f2').tobytes())
  log('index written')

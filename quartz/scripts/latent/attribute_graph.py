"""attribute.py's per-prompt attribution matrix (Graph) and path-sum node influence (influence)."""

from __future__ import annotations

import numpy as np

from attribute_frozen import bias_of, linear, record


class Graph:
  """Sources and rows of one prompt's attribution graph."""

  def __init__(self, lm, tcs, ids: list[int]):
    import mlx.core as mx

    self.lm, self.tcs, self.ids = lm, tcs, ids
    self.frozen, self.S, self.hf = record(lm, tcs, ids)
    self.L, self.P = len(tcs), len(ids)
    self.writes = [
      ((s['z'] @ tc['W_dec']) + bias_of(tc)) * tc['sy'] + s['err']
      for s, tc in zip(self.S, tcs)
    ]
    mx.eval(self.writes)
    # active features: (layer, pos, feature, act)
    act, bos = [], []
    for l, s in enumerate(self.S):
      z = np.array(s['z'])
      for p, f in zip(*np.nonzero(z)):
        # bos features are an attention sink, constant across prompts: they fold into the bos
        # node (embedding position 0) instead of entering the graph one by one
        (bos if p == 0 else act).append((l, int(p), int(f), float(z[p, f])))
    self.active = act
    self.bos = bos
    self.index = {(l, p, f): j for j, (l, p, f, _) in enumerate(act)}
    # per layer: (columns in the active set, positions, features, activations), built once
    # rather than rescanning ~90k actives for every layer of every batch of rows
    self.by_layer = {}
    cols: dict[int, list[int]] = {}
    for j, (l, *_) in enumerate(act):
      cols.setdefault(l, []).append(j)
    for l, js in cols.items():
      self.by_layer[l] = (
        js,
        mx.array([act[j][1] for j in js]),
        mx.array([act[j][2] for j in js]),
        mx.array([act[j][3] for j in js]),
      )

  def rows(self, kind: str, items: list, batch: int = 32):
    """Rows over sources for targets. kind 'logit': items are unembedding directions (d,);
    kind 'feature': items are (layer, pos, feature). Returns (feature contributions (T, n),
    error (T, L, P), bias (T, L), embedding (T, P), target values (T,))."""
    import mlx.core as mx

    lm, tcs, L, P = self.lm, self.tcs, self.L, self.P
    n = len(self.active)
    groups: list[tuple[int | None, list[int]]] = []
    if kind == 'logit':
      groups = [
        (None, list(range(a, min(len(items), a + batch))))
        for a in range(0, len(items), batch)
      ]
    else:
      by: dict[int, list[int]] = {}
      for j, (l, _, _) in enumerate(items):
        by.setdefault(l, []).append(j)
      groups = [
        (l, js[a : a + batch])
        for l, js in sorted(by.items())
        for a in range(0, len(js), batch)
      ]
    res = [None] * len(items)
    for stop, js in groups:
      B = len(js)
      h0 = mx.broadcast_to(self.frozen['h0'], (B, P, lm.args.hidden_size))
      ws = [mx.broadcast_to(w[None], (B, P, w.shape[-1])) for w in self.writes]
      if kind == 'logit':
        dirs = mx.stack([items[j] for j in js])  # (B, d)
        pos = mx.array([P - 1] * B)

        def tgt(h0, *ws):
          out = linear(lm, tcs, self.frozen, h0, list(ws))
          return mx.sum(out[mx.arange(B), pos] * dirs)

      else:
        tc = tcs[stop]
        ps = mx.array([items[j][1] for j in js])
        enc = mx.stack([tc['W_enc'][:, items[j][2]] for j in js])  # (B, d)

        def tgt(h0, *ws):
          x = linear(lm, tcs, self.frozen, h0, list(ws), stop=stop)
          return mx.sum((x[mx.arange(B), ps] / tc['sx']) * enc)

      val, grads = mx.value_and_grad(tgt, argnums=list(range(L + 1)))(h0, *ws)
      g0, gw = grads[0], grads[1:]
      emb = mx.sum(g0 * self.frozen['h0'], axis=-1)  # (B, P)
      err = mx.stack(
        [mx.sum(g * s['err'], axis=-1) for g, s in zip(gw, self.S)], 1
      )
      bias = mx.stack(
        [
          mx.sum(g * (bias_of(tc) * tc['sy']), axis=(-1, -2))
          for g, tc in zip(gw, tcs)
        ],
        1,
      )
      # features: a * sy * <W_dec_f, g[l, p]>, gathered for the active set
      feat = np.zeros((B, n), np.float32)
      for l in range(L if stop is None else stop):
        if l not in self.by_layer:
          continue
        rows_l, pp, ff, aa = self.by_layer[l]
        dec = tcs[l]['W_dec'][ff] * tcs[l]['sy']  # (r, d)
        gl = gw[l][:, pp, :]  # (B, r, d)
        feat[:, rows_l] = np.array(mx.sum(gl * dec[None], axis=-1) * aa[None])
      for l in range(L if stop is None else stop):
        here = [b for b in self.bos if b[0] == l]
        if here:
          ff = mx.array([b[2] for b in here])
          aa = mx.array([b[3] for b in here])
          dec = (tcs[l]['W_dec'][ff] * tcs[l]['sy'] * aa[:, None]).sum(0)
          emb = emb + mx.concatenate(
            [mx.sum(gw[l][:, :1, :] * dec, axis=-1), mx.zeros((B, P - 1))],
            axis=1,
          )
      mx.eval(emb, err, bias)
      tv = self.target_values(kind, [items[j] for j in js], stop)
      for b, j in enumerate(js):
        res[j] = (
          feat[b],
          np.array(err[b]),
          np.array(bias[b]),
          np.array(emb[b]),
          tv[b],
        )
      _ = val
    F = np.stack([r[0] for r in res])
    E = np.stack([r[1] for r in res])
    Bs = np.stack([r[2] for r in res])
    Em = np.stack([r[3] for r in res])
    T = np.array([r[4] for r in res])
    return F, E, Bs, Em, T

  def target_values(self, kind, items, stop):
    if kind == 'logit':
      hf = np.array(self.hf[0, -1])
      return [float(hf @ np.array(d)) for d in items]
    tc = self.tcs[stop]
    out = []
    for l, p, f in items:
      x = np.array(self.S[l]['x'][p]) / tc['sx']
      out.append(float(x @ np.array(tc['W_enc'][:, f])))
    return out


def begin(
  model, lm, tcs, ids: list[int], *, logits: int, logit_mass: float, mean=None
):
  """(Graph, kept token ids, their probabilities, logit directions, {forward, replacement}):
  the library forward picks the target logits; the checks compare the written-out forward with
  it and the frozen replacement with the written-out forward."""
  import mlx.core as mx

  from attribute_frozen import unembed_mean, unembed_rows

  G = Graph(lm, tcs, ids)
  ref = model(mx.array([ids], dtype=mx.int32)).astype(mx.float32)[0, -1]
  probs = mx.softmax(ref, axis=-1)
  order = np.argsort(-np.array(probs))
  keep, pk, mass = [], [], 0.0
  for tid in order[:logits]:
    keep.append(int(tid))
    pk.append(float(probs[int(tid)].item()))
    mass += pk[-1]
    if mass >= logit_mass:
      break
  E = unembed_rows(lm, keep)
  c = lm.final_logit_softcapping or 0
  mine = G.hf[0, -1] @ E.T
  mine = mx.tanh(mine / c) * c if c else mine
  r = ref[mx.array(keep)]
  rec_err = float(mx.max(mx.abs(mine - r)).item()) / max(
    1e-6, float(mx.max(mx.abs(r)).item())
  )
  rep = linear(lm, tcs, G.frozen, G.frozen['h0'], [w[None] for w in G.writes])
  exact = float(mx.max(mx.abs(rep - G.hf)).item()) / max(
    1e-6, float(mx.max(mx.abs(G.hf)).item())
  )
  if mean is None:
    mean = unembed_mean(lm)
  dirs = [E[i] - mean for i in range(len(keep))]
  return G, keep, pk, dirs, dict(forward=rec_err, replacement=exact)


def influence(A: np.ndarray, w: np.ndarray) -> np.ndarray:
  """Logit-weighted influence of every node over paths: w^T (I - Â)^{-1}, with Â the
  |row-normalised| adjacency (rows = targets, cols = sources, square on the node set)."""
  Ah = np.abs(A)
  Ah = Ah / np.maximum(Ah.sum(1, keepdims=True), 1e-12)
  n = len(A)
  return np.linalg.solve((np.eye(n) - Ah).T, w)

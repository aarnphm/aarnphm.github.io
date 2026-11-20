"""attribute_graph.Graph on torch, and begin(): the library forward and the exactness checks that
attribute.build starts from. Same rows, same order of sources, as the mlx Graph.

The mlx Graph runs one backward per (target layer, 32 targets); here one batch of feature
targets at any layers shares a backward: linear collects every layer's MLP input, and a target
at layer l gets an exactly zero gradient from the writes at l and above (no path reaches it).

Batch takes that across prompts: rows of several graphs go through one linear pass, each row
reading its own prompt's frozen tensors (right-padded with zeros: a padded key has probability
0 and a padded query attends to nothing, so padding carries no signal). build_many runs B
attribute.steps generators in lockstep, one backward per round for all of them."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as Fn

from attribute_torch import (
  bias_of,
  linear,
  padded,
  record_many,
  unembed_mean,
  unembed_rows,
)


class Graph:
  """Sources and rows of one prompt's attribution graph."""

  def __init__(self, model, tcs, ids: list[int], rec=None):
    self.model, self.tcs, self.ids = model, tcs, ids
    rec = rec or record_many(model, tcs, [ids])[0]
    self.frozen, self.S, self.hf = rec
    self.L, self.P = len(tcs), len(ids)
    self.writes = [
      (s['z'] @ tc['W_dec'] + bias_of(tc)) * tc['sy'] + s['err']
      for s, tc in zip(self.S, tcs)
    ]
    self.err = torch.stack([s['err'] for s in self.S])  # (L, P, d)
    self.bias = torch.stack([bias_of(tc) * tc['sy'] for tc in tcs])  # (L, d)
    # active features (layer, pos, feature, act) in np.nonzero order; bos features fold into
    # the bos node, as in the mlx Graph
    act, bos = [], []
    self.by_layer = []
    for l, s in enumerate(self.S):
      nz = s['z'].nonzero()
      vals = s['z'][nz[:, 0], nz[:, 1]]
      is_bos = nz[:, 0] == 0
      cols = torch.full_like(nz[:, 0], -1)
      cols[~is_bos] = torch.arange(
        int((~is_bos).sum()), device=nz.device
      ) + len(act)
      for p, f, a in zip(nz[:, 0].tolist(), nz[:, 1].tolist(), vals.tolist()):
        (bos if p == 0 else act).append((l, p, f, a))
      # a * sy * W_dec[f]: a feature's contribution is <this row, gradient at (l, p)>. The rows
      # sit in a (P, K, d) block per position, so contrib multiplies each position's gradient
      # once instead of gathering an (r, n, d) copy of it (a quarter of the GPU time).
      dec = tcs[l]['W_dec'][nz[:, 1]] * (tcs[l]['sy'] * vals)[:, None]
      pos = nz[:, 0]
      n_p = torch.bincount(pos, minlength=self.P)
      K = max(int(n_p.max()), 1) if len(pos) else 1
      k = (
        torch.arange(len(pos), device=pos.device) - (n_p.cumsum(0) - n_p)[pos]
      )
      blk = dec.new_zeros(self.P, K, dec.shape[1])
      blk[pos, k] = dec
      self.by_layer.append((pos * K + k, blk, ~is_bos, cols[~is_bos], is_bos))
    self.active, self.bos = act, bos

  def rows(self, kind: str, items: list, batch: int = 32):
    """attribute_graph.Graph.rows: kind 'logit' items are unembedding directions (d,), kind
    'feature' items (layer, pos, feature). Returns numpy (feature contributions (T, n), error
    (T, L, P), bias (T, L), embedding (T, P), target values (T,))."""
    B = Batch([self])
    parts = [
      B.rows([(0, kind, items[a : a + batch])])[0]
      for a in range(0, len(items), batch)
    ]
    return tuple(np.concatenate(x) for x in zip(*parts))

  @torch.no_grad()
  def contrib(self, g0, gw, top: int):
    """Row pieces from the gradients at h0 (r, P, d) and at writes[:top] (top, r, P, d)."""
    L, P, r = self.L, self.P, g0.shape[0]
    emb = (g0 * self.frozen['h0']).sum(-1)  # (r, P)
    err = torch.zeros(r, L, P, device=emb.device)
    bias = torch.zeros(r, L, device=emb.device)
    feat = torch.zeros(r, len(self.active), device=emb.device)
    if top:
      err[:, :top] = torch.einsum('lbpd,lpd->blp', gw, self.err[:top])
      bias[:, :top] = torch.einsum('lbpd,ld->bl', gw, self.bias[:top])
      for l in range(top):
        flat, blk, is_act, cols, is_bos = self.by_layer[l]
        c = torch.bmm(gw[l].transpose(0, 1), blk.transpose(1, 2))  # (P, r, K)
        c = c.transpose(0, 1).reshape(r, -1)[:, flat]
        feat[:, cols] = c[:, is_act]
        emb[:, 0] += c[:, is_bos].sum(-1)
    return [t.cpu().numpy() for t in (feat, err, bias, emb)]

  @torch.no_grad()
  def target_values(self, kind, items):
    if kind == 'logit':
      hf = self.hf[0, -1]
      return [float(hf @ d) for d in items]
    out = []
    for l, p, f in items:
      tc = self.tcs[l]
      out.append(float((self.S[l]['x'][p] / tc['sx']) @ tc['W_enc'][:, f]))
    return out


def _pad(t, P: int, dims: int):
  """Zero-pad the last `dims` position axes of t to P (probs: 2, the rest: 1)."""
  n = t.shape[-1] if dims == 2 else t.shape[1]
  if n == P:
    return t
  if dims == 2:
    return Fn.pad(t, (0, P - n, 0, P - n))
  return Fn.pad(t, [0, 0] * (t.dim() - 2) + [0, P - n])


class Batch:
  """Graphs of one prompt batch, their frozen tensors stacked (one row per prompt, padded)."""

  def __init__(self, graphs: list[Graph]):
    self.graphs = graphs
    g0 = graphs[0]
    self.model, self.tcs, self.L = g0.model, g0.tcs, g0.L
    if len(graphs) == 1:
      self.P, self.frozen = g0.P, g0.frozen
      self.h0, self.writes = g0.frozen['h0'], [w[None] for w in g0.writes]
      return
    P = self.P = max(g.P for g in graphs)

    def stack(get, dims=1):
      return torch.cat([_pad(get(g), P, dims) for g in graphs])

    layers = []
    for i, f in enumerate(g0.frozen['layers']):
      lay = dict(kv_src=f['kv_src'], scalar=f['scalar'], s_v=None)
      for k in ('s_in', 's_pa', 's_pf', 's_v'):
        if f[k] is not None:
          lay[k] = stack(lambda g, k=k, i=i: g.frozen['layers'][i][k])
      lay['probs'] = stack(lambda g, i=i: g.frozen['layers'][i]['probs'], 2)
      layers.append(lay)
    self.frozen = dict(
      layers=layers, s_fin=stack(lambda g: g.frozen['s_fin']), h0=None
    )
    self.h0 = stack(lambda g: g.frozen['h0'])
    self.writes = [
      stack(lambda g, l=l: g.writes[l][None]) for l in range(self.L)
    ]

  def index(self, gi):
    return (
      None
      if len(self.graphs) == 1
      else torch.tensor(gi, device=self.h0.device)
    )

  @torch.no_grad()
  def replay(self):
    """The frozen replacement with every write: final normed residual, one row per graph."""
    gi = list(range(len(self.graphs)))
    rep = linear(
      self.model,
      self.tcs,
      self.frozen,
      self.h0,
      self.writes,
      idx=self.index(gi),
    )
    return [rep[b : b + 1, : g.P] for b, g in enumerate(self.graphs)]

  def rows(self, reqs: list[tuple[int, str, list]]):
    """reqs [(graph index, kind, items)] -> per request Graph.rows' tuple, from one backward."""
    gi, logit, feat = [], [], []
    for g, kind, items in reqs:
      for it in items:
        (logit if kind == 'logit' else feat).append((len(gi), it))
        gi.append(g)
    idx = self.index(gi)
    R, P, d = len(gi), self.P, self.h0.shape[-1]

    def leaf(t):
      return (
        (t.expand(R, P, d) if idx is None else t[idx]).clone().requires_grad_()
      )

    h0 = leaf(self.h0)
    ws = [leaf(w) for w in self.writes]
    top = self.L if logit else max(it[1][0] for it in feat)
    with torch.enable_grad():
      xs = []
      res = linear(
        self.model,
        self.tcs,
        self.frozen,
        h0,
        ws,
        stop=None if logit else top,
        xs=xs,
        idx=idx,
      )
      val = h0.new_zeros(())
      if logit:
        rr = torch.tensor([b for b, _ in logit], device=h0.device)
        last = torch.tensor(
          [self.graphs[gi[b]].P - 1 for b, _ in logit], device=h0.device
        )
        val = val + (res[rr, last] * torch.stack([v for _, v in logit])).sum()
      for l in sorted({it[0] for _, it in feat}):
        sel = [(b, it) for b, it in feat if it[0] == l]
        rr = torch.tensor([b for b, _ in sel], device=h0.device)
        pp = torch.tensor([it[1] for _, it in sel], device=h0.device)
        tc = self.tcs[l]
        enc = tc['W_enc'][:, [it[2] for _, it in sel]].T / tc['sx']
        val = val + (xs[l][rr, pp] * enc).sum()
      grads = torch.autograd.grad(val, [h0, *ws[:top]])
    out, a = [], 0
    for g, kind, items in reqs:
      G, b = self.graphs[g], a + len(items)
      gw = torch.stack([w[a:b, : G.P] for w in grads[1:]]) if top else None
      F, E, Bs, Em = G.contrib(grads[0][a:b, : G.P], gw, top)
      out.append((F, E, Bs, Em, np.array(G.target_values(kind, items))))
      a = b
    return out


@torch.no_grad()
def begin_many(
  model, lm, tcs, seqs, *, logits: int, logit_mass: float, mean=None
):
  """begin() for B prompts: one record forward, one library forward, one replay."""
  recs = record_many(model, tcs, seqs)
  graphs = [Graph(model, tcs, q, r) for q, r in zip(seqs, recs)]
  ref_all = model(
    input_ids=padded(model, seqs), use_cache=False
  ).logits.float()
  reps = Batch(graphs).replay()
  if mean is None:
    mean = unembed_mean(model)
  c = model.config.final_logit_softcapping or 0
  out = []
  for b, G in enumerate(graphs):
    ref = ref_all[b, G.P - 1]
    probs = torch.softmax(ref, -1)
    keep, pk, mass = [], [], 0.0
    for tid in torch.argsort(probs, descending=True)[:logits].tolist():
      keep.append(tid)
      pk.append(float(probs[tid]))
      mass += pk[-1]
      if mass >= logit_mass:
        break
    E = unembed_rows(model, keep)
    mine = G.hf[0, -1] @ E.T
    mine = torch.tanh(mine / c) * c if c else mine
    r = ref[keep]
    rec_err = float((mine - r).abs().max()) / max(1e-6, float(r.abs().max()))
    exact = float((reps[b] - G.hf).abs().max()) / max(
      1e-6, float(G.hf.abs().max())
    )
    dirs = [E[i] - mean for i in range(len(keep))]
    out.append((G, keep, pk, dirs, dict(forward=rec_err, replacement=exact)))
  return out


def begin(
  model, lm, tcs, ids: list[int], *, logits: int, logit_mass: float, mean=None
):
  """(Graph, kept token ids, their probabilities, logit directions, {forward, replacement}):
  the library forward picks the target logits; the checks compare the written-out forward with
  it and the frozen replacement with the written-out forward."""
  return begin_many(
    model, lm, tcs, [ids], logits=logits, logit_mass=logit_mass, mean=mean
  )[0]


def build_many(
  model, tcs, t, seqs, *, prompts, mean, max_rows: int = 512, **kw
) -> list[dict]:
  """attribute.build for B prompts: graphs identical to one build each, up to fp32 reduction
  order, with one record forward and one backward per selection round of up to max_rows
  target rows (the backward's memory grows with rows x positions x layers)."""
  from attribute import steps

  t0 = time.time()
  begun = begin_many(
    model,
    model,
    tcs,
    seqs,
    logits=kw.pop('logits', 8),
    logit_mass=kw.pop('logit_mass', 0.95),
    mean=mean,
  )
  t_fwd = time.time() - t0
  B = Batch([b[0] for b in begun])
  gens = [
    steps(t, tcs, ids, *b, t0=t0, t_fwd=t_fwd, prompt=p, backend='torch', **kw)
    for ids, b, p in zip(seqs, begun, prompts)
  ]
  reqs = {i: next(g) for i, g in enumerate(gens)}
  out: list[dict | None] = [None] * len(gens)
  while reqs:
    got, part, n = [], [], 0
    for i, r in reqs.items():
      if part and n + len(r[1]) > max_rows:
        got += B.rows(part)
        part, n = [], 0
      part.append((i, *r))
      n += len(r[1])
    got += B.rows(part)
    nxt = {}
    for (i, _), res in zip(reqs.items(), got):
      try:
        nxt[i] = gens[i].send(res)
      except StopIteration as e:
        out[i] = e.value
    reqs = nxt
  return out

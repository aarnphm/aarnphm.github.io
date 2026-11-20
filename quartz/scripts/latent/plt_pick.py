"""Which token of a passage plt_graphs traces: the library forward's best-predicted content word
that the --ctx window alone still predicts (pick), and the same choice for many passages with
the forwards batched (pick_many)."""

from __future__ import annotations

import numpy as np


# function words (en, fr): Gemma predicts them confidently everywhere, and their circuits are
# grammar, not the passage. They rank after every content word.
STOP = set(
  'the and for that with this from are was were has have had not but you your our their they'
  ' them its his her she him who whom which what when where why how all any can could would'
  ' should will may might must one two than then there here into onto over under about also'
  ' been being does did done just more most much many some such only very each other these'
  ' those les des une est que qui pour dans par sur pas avec sont nous vous elle elles ils'
  ' mais ses son sa leur aux cette ces être avoir fait'.split()
)


def wordlike(s: str, initial: bool) -> bool:
  w = s.strip()
  return (not initial or s[:1] == ' ') and len(w) >= 3 and w.isalpha()


def mlx_probs(model):
  """seq -> (p of each next token (P-1,), top-1 (P-1,)) from the library forward."""
  import mlx.core as mx

  def probs(seq):
    logits = model(mx.array([seq], dtype=mx.int32))[0].astype(mx.float32)
    nxt = mx.array(seq[1:], dtype=mx.int32)
    lp = logits[:-1]
    p = mx.exp(
      mx.take_along_axis(lp, nxt[:, None], axis=-1)[:, 0]
      - mx.logsumexp(lp, axis=-1)
    )
    top = mx.argmax(lp, axis=-1)
    mx.eval(p, top)
    return np.array(p), np.array(top)

  return probs


def pick(probs, t, ids: list[int], ctx: int, min_p: float):
  """(position of the traced token in ids, its probability in the window) or None, with probs
  from mlx_probs or attribute_torch.next_probs. Candidates come from the whole passage; the
  first that the --ctx window alone still predicts top-1 wins, since the graph only sees it."""
  return pick_many(lambda qs: [probs(q) for q in qs], t, [ids], ctx, min_p)[0]


def pick_many(probs_many, t, idss: list[list[int]], ctx: int, min_p: float):
  """pick for many passages, the library forwards batched: the passages at once, then the
  k-th candidate window of every passage still open, k = 0..5."""
  cands = [
    candidates(p, top, t, ids, ctx, min_p)
    for (p, top), ids in zip(probs_many(idss), idss)
  ]
  hits = [None] * len(idss)
  for k in range(6):
    open_ = [i for i, c in enumerate(cands) if hits[i] is None and len(c) > k]
    if not open_:
      break
    wins = []
    for i in open_:
      pos, ids = cands[i][k], idss[i]
      wins.append([ids[0], *ids[max(1, pos - ctx) : pos + 1]])
    for i, (pw, tw) in zip(open_, probs_many(wins)):
      if tw[-1] == idss[i][cands[i][k]] and pw[-1] >= min_p:
        hits[i] = (cands[i][k], float(pw[-1]))
  return hits


def candidates(p, top, t, ids: list[int], ctx: int, min_p: float) -> list[int]:
  """Positions worth tracing, best first (at most 6)."""
  cands = []
  for pos in range(
    17, len(ids)
  ):  # ids[pos] is predicted at pos-1; >= 16 tokens of context
    q = float(p[pos - 1])
    if top[pos - 1] != ids[pos] or q < min_p:
      continue
    if ids[pos] in ids[max(1, pos - ctx) : pos]:
      continue
    s = t.decode([ids[pos]])
    if wordlike(s, False):
      cands.append((s.strip().lower() in STOP, not wordlike(s, True), -q, pos))
  return [pos for *_, pos in sorted(cands)[:6]]

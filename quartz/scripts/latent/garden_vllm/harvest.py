"""The CLT harvest on vLLM: hf.stream's batches from prefill-only requests and the `tap` op.

    eng = engine(garden_cfg(dict_path=None, readout=[], steer_slots=0, taps=['mlp.in', 'mlp.out']),
                 prefix_cache=False, n_max=16384)     # modal_interp_engine.harvest_engine
    for batch in stream(eng, tok, rows, ctx=1024, batch_tokens=16384, keep=0.25, seed=1):
        ...   # {(layer, 'in' | 'out'): (n, d) bf16 on the GPU}: clt.train's Batch

The plan is hf.groups, so the kept (row, pos) and the batch order are hf.stream's for the same
seed. Each row is one unpadded request with max_tokens=1 and `tap` at its kept positions; vLLM
packs rows from several batches into one step, and its chunked prefill may split a row over
steps. The Planner sends each step's tap rows to the memory sink, so the engine must run in
this process (VLLM_ENABLE_V1_MULTIPROCESSING=0) with prefix caching off (a cached block is
never recomputed, so it is never tapped).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator

import numpy as np
import torch

from .hf import Group, groups
from .state import sink_for

PARTS = {'mlp.in': 'in', 'mlp.out': 'out'}


class _Pending:
  def __init__(self, grp: Group):
    self.grp = grp
    self.open: set[str] = set()
    self.parts: dict[int, list] = {}  # grid row -> [(pos, (S, n, d))]
    self.keys: list[tuple[int, str]] | None = None


def _site(key: str) -> tuple[int, str] | None:
  """'L07.mlp.in' -> (7, 'in'); other sites and fields -> None."""
  if not key.startswith('L') or '.' not in key:
    return None
  l, site = key[1:].split('.', 1)
  return (int(l), PARTS[site]) if site in PARTS else None


def _assemble(p: _Pending, meta: bool):
  grp, keys = p.grp, p.keys
  chunks, toks, rws, poss = [], [], [], []
  for b in sorted(p.parts):
    if not p.parts[b]:
      raise RuntimeError(f'harvest: row {grp.rows[b]} finished with no taps')
    # chunked prefill runs a row's steps in order, so its chunks arrive sorted
    pos = np.concatenate([c[0] for c in p.parts[b]])
    want = np.flatnonzero(grp.pick[b])
    if not np.array_equal(pos, want):
      raise RuntimeError(
        f'harvest: row {grp.rows[b]} tapped {len(pos)} positions, planned {len(want)}'
      )
    chunks += [c[1] for c in p.parts[b]]
    toks.append(np.asarray(grp.ids[b], np.uint32)[pos])
    rws.append(np.full(len(pos), grp.rows[b], np.uint32))
    poss.append(pos.astype(np.uint16))
  x = torch.cat(chunks, dim=1)
  batch = {k: x[i] for i, k in enumerate(keys)}
  if not meta:
    return batch
  return batch, dict(
    tok=np.concatenate(toks),
    row=np.concatenate(rws),
    pos=np.concatenate(poss),
    done=grp.done,
  )


def stream(
  eng,
  tok,
  rows: list[tuple[int, str]],
  *,
  ctx: int,
  batch_tokens: int,
  keep: float,
  seed: int,
  start: int = 0,
  meta: bool = False,
  ahead: int = 4,
) -> Iterator:
  """hf.stream on a vLLM engine whose garden config taps mlp.in and mlp.out: the same batches in
  the same order (a batch with nothing kept is skipped), assembled on the GPU. `ahead` batches
  of requests stay queued, so a step packs rows across batch boundaries."""
  from vllm import SamplingParams

  sink = sink_for('memory')
  plan = groups(
    tok,
    rows,
    ctx=ctx,
    batch_tokens=batch_tokens,
    keep=keep,
    seed=seed,
    start=start,
  )
  pending: deque[_Pending] = deque()
  owner: dict[str, tuple[_Pending, int]] = {}
  queues = {}
  seq, exhausted = 0, False

  def submit(grp: Group) -> None:
    nonlocal seq
    p = _Pending(grp)
    for b, ids in enumerate(grp.ids):
      want = np.flatnonzero(grp.pick[b])
      if not len(want):
        continue
      tag = f'h{seq}.{b}'
      queues[tag] = sink.open(tag)
      owner[tag] = (p, b)
      p.open.add(tag)
      p.parts[b] = []
      sp = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        detokenize=False,
        extra_args={'garden': {'tag': tag, 'tap': want.tolist()}},
      )
      eng.add_request(tag, {'prompt_token_ids': ids}, sp)
    seq += 1
    pending.append(p)

  try:
    while True:
      while not exhausted and len(pending) < ahead:
        grp = next(plan, None)
        if grp is None:
          exhausted = True
        else:
          submit(grp)
      if not pending:
        return
      if not eng.has_unfinished_requests() and pending[0].open:
        raise RuntimeError(
          f'harvest: engine idle, {len(owner)} rows unfinished'
        )
      outs = eng.step()
      for tag, q in queues.items():
        while not q.empty():
          item = q.get()
          p, b = owner[tag]
          keys = sorted(k for k in item if _site(k))
          if p.keys is None:
            p.keys = [_site(k) for k in keys]
          x = torch.stack([item[k] for k in keys])
          p.parts[b].append((np.asarray(item['pos'], np.int64), x))
      for o in outs:
        if o.finished and o.request_id in owner:
          p, _ = owner.pop(o.request_id)
          p.open.discard(o.request_id)
          queues.pop(o.request_id)
          sink.close(o.request_id)
      while pending and not pending[0].open:
        p = pending.popleft()
        if p.parts:
          yield _assemble(p, meta)
  finally:
    for tag in list(queues):
      eng.abort_request([tag])
      sink.close(tag)

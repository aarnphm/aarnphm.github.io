# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "mlx-lm"]
# ///
"""Bake one attribution graph per note passage for /embeddings' circuit tab.

    uv run quartz/scripts/latent/plt_graphs.py --plt quartz/.quartz-cache/latent-plt/full-w8192-k64 \\
      [--limit 200] [--nodes 200] [--ctx 32] [--row 3664 --row 120]

Per passage (the same [bos] + chunk tokens plt_bake.py reads), one library forward finds the
token Gemma predicts best that is worth tracing: its top-1 guess is right, it starts a word of
three or more letters, it is not a copy of a token already in the context, and p >= --min-p;
the most confident such token wins (then any right top-1 word piece, else the row is skipped),
provided the --ctx window alone still predicts it. Its graph is attribute.build over the --ctx tokens before it, in-process, so the model and the
transcoders load once.

Output, next to the bake: quartz/.quartz-cache/latent-bake/<sidecar[:8]>/graphs/<row>.json,
attribute.py's graph plus passage = {row, start, end, target, spans, token, p}: offsets in UTF-16
units of the chunk text (the context, the traced token, and each graph position's token from 1,
for the reader's highlight), and
graphs/summary.jsonl, one line per passage (target, p, influence by kind, seconds).
Resumable: rows with a graph are skipped. --backend torch traces on CUDA over the bf16 dequant
(attribute_torch.py); the default mlx is the Mac's path.

Between passages it answers the reader's live requests (plt_serve.py POST /graph), so the model
and transcoders sit in memory once: live/req-<id>.json in, live/<id>.json out (live_graph).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from plt_pick import mlx_probs, pick, pick_many


def log(*args: object) -> None:
  print('[graphs]', *args, flush=True)


def live_graph(
  model,
  lm,
  t,
  tok,
  tcs,
  mean,
  req: dict,
  *,
  plt,
  ctx: int,
  nodes: int,
  backend: str = 'mlx',
) -> dict:
  """The graph of the token after a reader selection: req = {row, text, end}, `text` the chunk's
  raw markdown and `end` the selection's end in UTF-16 units of it. The window is the --ctx tokens
  ending at the selection's last token, tokenised as the bake does."""
  from attribute import build
  from plt_bake import tokenize

  ids, spans, _ = tokenize(tok, req['text'], 1024)
  end = int(req['end'])
  # spans index tokens after bos: ids[i] is spans[i - 1]; i = the last token starting before end
  i = max((k + 1 for k, (a, _) in enumerate(spans) if a < end), default=0)
  if i < 1:
    raise ValueError('no token before the selection end')
  start = max(1, i - ctx + 1)
  g = build(
    model,
    lm,
    t,
    tcs,
    [ids[0], *ids[start : i + 1]],
    prompt=t.decode(ids[start : i + 1]),
    plt=plt,
    logits=1,
    nodes_=nodes,
    mean=mean,
    backend=backend,
  )
  observed = ids[i + 1] if i + 1 < len(ids) else None
  # A prediction only has a source-text span when its token ID matches the note.
  target = spans[i] if observed == g['logits'][0]['id'] else None
  g['passage'] = dict(
    row=int(req['row']),
    start=int(spans[start - 1][0]),
    end=int(spans[i - 1][1]),
    target=[int(target[0]), int(target[1])] if target is not None else None,
    spans=[[int(a), int(b)] for a, b in spans[start - 1 : i]],
    token=t.decode([observed]) if observed is not None else '',
    live=True,
  )
  return g


def drain(live: Path, **kw) -> int:
  """Answer every pending live request; an error goes back as {error}."""
  n = 0
  for req_path in sorted(live.glob('req-*.json')):
    rid = req_path.stem[4:]
    try:
      body = live_graph(**kw, req=json.loads(req_path.read_text()))
    except Exception as e:
      body = dict(error=f'{type(e).__name__}: {e}')
    tmp = live / f'.{rid}.json'
    tmp.write_text(json.dumps(body, ensure_ascii=False))
    tmp.rename(live / f'{rid}.json')
    req_path.unlink(missing_ok=True)
    n += 1
    log(
      f'live graph {rid}',
      'error' if 'error' in body else f'→ {body["logits"][0]["token"]!r}',
    )
  return n


def spread_key(content: Path, directory: str):
  """Sort key over (row, text) that walks every document breadth-first: a passage whose rank in
  its document has more trailing zero bits comes first (0, then 64, 32, 96, ...), documents
  interleaved. 54k pdf passages in 243 pdfs would take ~180 h; this way the first few hundred
  graphs already give every pdf one circuit."""
  from features import load_side

  root = content / directory / 'latent'
  digest = json.loads((root / 'index.json').read_text())['hash']
  _, _, _, doc_of, _ = load_side(root / digest)
  doc_of = np.asarray(doc_of)
  first = {}
  for r, d in enumerate(doc_of.tolist()):
    first.setdefault(d, r)

  def key(item):
    r = item[0]
    d = int(doc_of[r])
    k = r - first[d]
    tz = 64 if k == 0 else (k & -k).bit_length() - 1
    return (-tz, d, k)

  return key


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--plt', type=Path, required=True)
  ap.add_argument('--content', type=Path, default=Path('content'))
  ap.add_argument('--directory', default='embeddings')
  ap.add_argument('--kinds', default='note')
  ap.add_argument('--out', type=Path, default=None, help='the bake folder')
  ap.add_argument(
    '--ctx', type=int, default=32, help='tokens of context before the target'
  )
  ap.add_argument(
    '--passage', type=int, default=256, help='tokens of the chunk searched'
  )
  ap.add_argument('--nodes', type=int, default=200)
  ap.add_argument('--min-p', type=float, default=0.3)
  ap.add_argument('--limit', type=int, default=0)
  ap.add_argument('--row', type=int, action='append', default=[])
  ap.add_argument(
    '--spread',
    action='store_true',
    help='cover every document before going deeper: passage 0 of each, then the middles, ...',
  )
  ap.add_argument(
    '--shard',
    default='',
    help='i/n: trace every n-th remaining row from i, so n workers split one queue',
  )
  ap.add_argument(
    '--backend',
    choices=('mlx', 'torch'),
    default='mlx',
    help='torch: attribute_torch.py on CUDA (the bf16 dequant)',
  )
  ap.add_argument(
    '--batch',
    type=int,
    default=1,
    help='torch: passages per forward and per backward round (build_many)',
  )
  ap.add_argument(
    '--max-rows', type=int, default=512, help='target rows per backward'
  )
  a = ap.parse_args()
  if a.batch > 1 and a.backend != 'torch':
    ap.error('--batch needs --backend torch')

  t_start = time.time()
  import acts
  from attribute import build
  from plt_bake import tokenize

  digest, rows = acts.corpus(
    a.content.resolve(), a.directory, 0, a.kinds.split(',')
  )
  out = (
    a.out or Path('quartz/.quartz-cache/latent-bake') / digest[:8]
  ) / 'graphs'
  out.mkdir(parents=True, exist_ok=True)
  if a.row:
    want = set(a.row)
    rows = [(r, x) for r, x in rows if r in want]
  todo = [(r, x) for r, x in rows if not (out / f'{r}.json').exists()]
  if a.spread:
    todo.sort(key=spread_key(a.content.resolve(), a.directory))
  if a.shard:  # after the sort, so every worker walks breadth-first too
    i, n = map(int, a.shard.split('/'))
    todo = todo[i::n]
  if a.limit:
    todo = todo[: a.limit]
  log(
    f'{len(rows)} {a.kinds} rows in sidecar {digest[:8]}, {len(todo)} to trace'
  )

  if a.backend == 'torch':
    import torch

    from attribute_torch import load as load_torch
    from attribute_torch import next_probs, next_probs_many, unembed_mean
    from attribute_torch_graph import build_many

    model, tok, tcs = load_torch(a.plt)
    lm = model
    probs = partial(next_probs, model)
    probs_many = partial(next_probs_many, model)
    clear = torch.cuda.empty_cache
  else:
    import mlx.core as mx
    from mlx_lm import load

    from attribute import load_plt, unembed_mean
    from label import MODEL, REVISION, resolve

    mx.set_cache_limit(2 << 30)
    model, tok = load(resolve(MODEL, REVISION))
    lm = acts.text_model(model)
    tcs = load_plt(a.plt, len(lm.model.layers))
    probs = mlx_probs(model)
    clear = mx.clear_cache
  t = getattr(tok, '_tokenizer', tok)
  mean = unembed_mean(lm)
  log(
    f'model and transcoders loaded, {time.time() - t_start:.0f}s after start'
  )
  summary = (out / 'summary.jsonl').open('a')
  t0, done = time.time(), 0
  live = out.parent / 'live'
  live.mkdir(exist_ok=True)
  served = dict(
    model=model,
    lm=lm,
    t=t,
    tok=tok,
    tcs=tcs,
    mean=mean,
    plt=a.plt,
    ctx=a.ctx,
    nodes=a.nodes,
    backend=a.backend,
  )

  def emit(r, ids, spans, pos, q, g):
    nonlocal done
    start = max(1, pos - a.ctx)
    # spans index tokens after bos: ids[i] is spans[i - 1]
    g['passage'] = dict(
      row=r,
      start=int(spans[start - 1][0]),
      end=int(spans[pos - 2][1]),
      target=[int(spans[pos - 1][0]), int(spans[pos - 1][1])],
      spans=[
        [int(a), int(b)] for a, b in spans[start - 1 : pos - 1]
      ],  # graph pos 1, 2, ...
      token=t.decode([ids[pos]]),
      p=round(q, 4),
    )
    (out / f'{r}.json').write_text(json.dumps(g, ensure_ascii=False) + '\n')
    kinds: dict[str, float] = {}
    for n in g['nodes']:
      if n['kind'] != 'logit':
        kinds[n['kind']] = kinds.get(n['kind'], 0.0) + n.get('influence', 0.0)
    summary.write(
      json.dumps(
        dict(
          row=r,
          token=g['passage']['token'],
          p=g['passage']['p'],
          top=g['logits'][0]['token'],
          **{k: round(v, 3) for k, v in kinds.items()},
          check=g['check'],
          seconds=g['seconds'],
        ),
        ensure_ascii=False,
      )
      + '\n'
    )
    summary.flush()
    done += 1
    log(
      f'{done}/{len(todo)} row {r} → {t.decode([ids[pos]])!r} p {q:.2f},'
      f' {(time.time() - t0) / done:.1f}s a graph, {time.time() - t_start:.0f}s in'
    )

  def skip(r):
    summary.write(
      json.dumps(dict(row=r, skipped='no confident target')) + '\n'
    )
    summary.flush()

  def window(ids, pos):
    start = max(1, pos - a.ctx)
    return [ids[0], *ids[start:pos]], t.decode(ids[start:pos])

  for c in range(0, len(todo), a.batch):
    if drain(live, **served):
      clear()
    chunk = [
      (r, *tokenize(tok, text, a.passage)[:2])
      for r, text in todo[c : c + a.batch]
    ]
    if a.batch == 1:
      hits = [pick(probs, t, chunk[0][1], a.ctx, a.min_p)]
    else:
      hits = pick_many(
        probs_many, t, [ids for _, ids, _ in chunk], a.ctx, a.min_p
      )
    for (r, *_), h in zip(chunk, hits):
      if h is None:
        skip(r)
    traced = [(x, h) for x, h in zip(chunk, hits) if h is not None]
    if not traced:
      continue
    wins = [window(ids, h[0]) for (_, ids, _), h in traced]
    common = dict(plt=a.plt, logits=1, nodes_=a.nodes, mean=mean)
    if a.batch == 1:
      ((seq, prompt),) = wins
      gs = [
        build(
          model, lm, t, tcs, seq, prompt=prompt, backend=a.backend, **common
        )
      ]
    else:
      gs = build_many(
        model,
        tcs,
        t,
        [w for w, _ in wins],
        prompts=[p for _, p in wins],
        max_rows=a.max_rows,
        **common,
      )
    for ((r, ids, spans), (pos, q)), g in zip(traced, gs):
      emit(r, ids, spans, pos, q, g)
    del gs
    clear()
  log('done', out)


if __name__ == '__main__':
  main()

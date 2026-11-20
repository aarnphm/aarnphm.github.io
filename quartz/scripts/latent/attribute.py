# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "mlx-lm"]
# ///
"""Attribution graphs for Gemma 4 E4B over its garden transcoders (step 3).

    uv run quartz/scripts/latent/attribute.py --plt quartz/.quartz-cache/latent-plt/<dir> \\
      --prompt "The author of Gödel, Escher, Bach is" [--nodes 400] [--backend torch]

--backend torch runs the same method on CUDA over the bf16 dequant of the same checkpoint
(attribute_torch.py, attribute_torch_graph.py); mlx stays the default for the Mac.

The method is Ameisen et al. 2025 ("Circuit tracing", transformer-circuits.pub) with per-layer
transcoders: replace every layer's MLP (and here its PLE gate) by its transcoder plus an error
term that makes the replacement exact on this prompt, then freeze everything else that is not
linear on this prompt: attention patterns, the 1/rms of every RMSNorm (the four sandwich norms,
q/k/v norms, the final norm). What is left is linear in the sources, so every target splits
exactly into contributions:

  sources  token embeddings (one per position), active transcoder features (layer, position,
           feature: activation a times its decoder row), error nodes (layer, position), and the
           transcoder biases (b_dec less b_pre W_skip, one per layer)
  targets  the top logits at the last position (logit minus the mean logit, before the softcap)
           and the pre-activations of the features kept in the graph

A target's row comes from one backward pass through the frozen model (batched: one copy of the
prompt per target), and the edge from source s is <gradient at s's write, s's write>. The skip
path of each transcoder (W_skip, linear) stays in the frozen model, so it carries gradient
instead of being a node. Completeness, the sum of a row = its target, is checked on every run.

Features enter the graph greedily by influence on the logits (circuit-tracer's scheme): rows for
the logits first, then batches of the features with the largest influence so far, until --nodes.
Influence is the logit-weighted sum over paths of |normalised edges|, (I - A)^-1 on the kept
set. Pruning then keeps the nodes holding --node-share of influence and the edges holding
--edge-share.

Output: quartz/.quartz-cache/latent-graphs/<slug>.json
  {prompt, tokens, model, plt, nodes: [{id, kind, layer, pos, feature, act, influence}],
   links: [{source, target, weight}], logits: [{token, prob}], check: {...}}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from attribute_frozen import load_plt, unembed_mean  # ruff: ignore[unused-import]  plt_graphs, plt_serve import them
from attribute_graph import influence

OUT = Path('quartz/.quartz-cache/latent-graphs')


def log(*args: object) -> None:
  print('[graph]', *args, flush=True)


def build(
  model,
  lm,
  t,
  tcs,
  ids: list[int],
  *,
  prompt: str = '',
  plt: str | Path = '',
  logits: int = 8,
  logit_mass: float = 0.95,
  nodes_: int = 400,
  batch: int = 32,
  node_share: float = 0.8,
  edge_share: float = 0.98,
  mean=None,
  backend: str = 'mlx',
) -> dict:
  """One attribution graph over token ids (bos first): the dict main() writes. `mean` is the
  mean unembedding row (unembed_mean), passed in when building many graphs. backend 'torch'
  takes attribute_torch.load's model and transcoders (model and lm both the HF model)."""
  if backend == 'torch':
    from attribute_torch_graph import begin
  else:
    from attribute_graph import begin

  t0 = time.time()
  # exactness: the written-out forward is the library's, and the frozen replacement with its
  # error nodes is the written-out forward
  begun = begin(
    model, lm, tcs, ids, logits=logits, logit_mass=logit_mass, mean=mean
  )
  G = begun[0]
  gen = steps(
    t,
    tcs,
    ids,
    *begun,
    t0=t0,
    t_fwd=time.time() - t0,
    prompt=prompt,
    plt=plt,
    nodes_=nodes_,
    batch=batch,
    node_share=node_share,
    edge_share=edge_share,
    backend=backend,
  )
  try:
    req = next(gen)
    while True:
      req = gen.send(G.rows(*req, batch))
  except StopIteration as done:
    return done.value


def steps(
  t,
  tcs,
  ids,
  G,
  keep,
  pk,
  dirs,
  chk,
  *,
  t0,
  t_fwd,
  prompt='',
  plt='',
  nodes_=400,
  batch=32,
  node_share=0.8,
  edge_share=0.98,
  backend='mlx',
):
  """build after begin, as a generator: it yields (kind, items) whenever it needs rows and
  takes Graph.rows' tuple back, so a driver can answer the requests of many prompts with one
  backward (attribute_torch_graph.build_many). Returns the graph."""
  from label import MODEL, REVISION

  P = len(ids)
  log(
    f'{P} tokens, {len(G.active)} active features; written-out vs library logits'
    f' {chk["forward"]:.2e}, replacement vs written-out residual {chk["replacement"]:.2e};'
    f' forward {t_fwd:.1f}s'
  )

  n = len(G.active)
  lw = np.array(pk)
  lw = lw / lw.sum()
  t_rows = time.time()
  LF, LE, LB, LEm, LT = yield ('logit', dirs)
  t_logit = time.time() - t_rows
  t_feat, n_feat_rows = 0.0, 0
  done_rows: dict[int, tuple] = {}
  score = (
    np.abs(LF).T @ lw
  )  # first-order influence of each feature on the logits
  order_f: list[int] = []
  while len(order_f) < min(nodes_, n):
    cand = [j for j in np.argsort(-score) if j not in done_rows][:batch]
    if not cand or score[cand[0]] <= 0:
      break
    items = [G.active[j][:3] for j in cand]
    t_b = time.time()
    F, E, Bs, Em, T = yield ('feature', items)
    t_feat += time.time() - t_b
    n_feat_rows += len(items)
    for b, j in enumerate(cand):
      done_rows[j] = (F[b], E[b], Bs[b], Em[b], T[b])
      order_f.append(j)
    # second-order: propagate through the rows computed so far
    S = np.array(order_f)
    A = np.stack([done_rows[j][0][S] for j in S])
    inf_nodes = np.abs(LF[:, S]).T @ lw
    infl = influence(A, inf_nodes)
    score = np.abs(LF).T @ lw
    for j_i, j in enumerate(S):
      score += (
        infl[j_i]
        * np.abs(done_rows[j][0])
        / max(1e-12, np.abs(done_rows[j][0]).sum())
      )
    log(f'{len(order_f)} feature rows, {time.time() - t0:.0f}s')

  # completeness: every row sums to its target
  def total(F, E, Bs, Em):
    return F.sum(1) + E.reshape(len(E), -1).sum(1) + Bs.sum(1) + Em.sum(1)

  comp_logit = np.max(
    np.abs(total(LF, LE, LB, LEm) - LT) / np.maximum(np.abs(LT), 1e-6)
  )
  S = np.array(order_f)
  FR = np.stack([done_rows[j][0] for j in S]) if len(S) else np.zeros((0, n))
  ER = (
    np.stack([done_rows[j][1] for j in S]) if len(S) else np.zeros((0, G.L, P))
  )
  BR = np.stack([done_rows[j][2] for j in S]) if len(S) else np.zeros((0, G.L))
  EmR = np.stack([done_rows[j][3] for j in S]) if len(S) else np.zeros((0, P))
  TR = np.array([done_rows[j][4] for j in S])
  comp_feat = (
    float(
      np.max(
        np.abs(total(FR, ER, BR, EmR) - TR) / np.maximum(np.abs(TR), 1e-3)
      )
    )
    if len(S)
    else 0.0
  )
  log(f'completeness: logits {comp_logit:.2e}, features {comp_feat:.2e}')
  log(
    f'time: forward {t_fwd:.1f}s, logit rows {t_logit:.1f}s, {n_feat_rows} feature rows'
    f' {t_feat:.1f}s, selection {time.time() - t_rows - t_logit - t_feat:.1f}s'
  )

  # node set: logits, kept features, errors (layer, pos), embeddings (pos); bias folded out
  targets = [
    dict(id=tid, token=t.decode([tid]), prob=round(p, 4))
    for tid, p in zip(keep, pk)
  ]
  nodes = [
    dict(
      id=f'logit:{target["id"]}',
      kind='logit',
      layer=G.L,
      pos=P - 1,
      token=target['token'],
      prob=target['prob'],
    )
    for target in targets
  ]
  for j in S:
    l, p, f, a = G.active[j]
    nodes.append(
      dict(
        id=f'{l}.{p}.{f}',
        kind='feature',
        layer=l,
        pos=p,
        feature=f,
        act=round(a, 4),
      )
    )
  err_ids = [(l, p) for l in range(G.L) for p in range(P)]
  nodes.extend(
    dict(id=f'err:{l}.{p}', kind='error', layer=l, pos=p) for l, p in err_ids
  )
  nodes.extend(
    dict(
      id='bos' if p == 0 else f'emb:{p}',
      kind='embedding',
      layer=-1,
      pos=p,
      token=t.decode([ids[p]]),
    )
    for p in range(P)
  )
  K, nf = len(keep), len(S)
  N = len(nodes)
  A = np.zeros((N, N), np.float32)
  A[:K, K : K + nf] = LF[:, S]
  A[:K, K + nf : K + nf + len(err_ids)] = LE.reshape(K, -1)
  A[:K, K + nf + len(err_ids) :] = LEm
  if nf:
    A[K : K + nf, K : K + nf] = FR[:, S]
    A[K : K + nf, K + nf : K + nf + len(err_ids)] = ER.reshape(nf, -1)
    A[K : K + nf, K + nf + len(err_ids) :] = EmR
  w = np.zeros(N)
  w[:K] = lw
  infl = influence(A, w)
  # prune nodes: keep sources holding node-share of the influence (logits always stay)
  src = np.arange(K, N)
  ordr = src[np.argsort(-infl[src])]
  cum = np.cumsum(infl[ordr]) / max(1e-12, infl[src].sum())
  kept_src = set(ordr[: int(np.searchsorted(cum, node_share)) + 1].tolist())
  alive = [i for i in range(N) if i < K or i in kept_src]
  # prune edges by |weight| x target influence, keep edge-share
  sub = A[np.ix_(alive, alive)]
  ti = np.array([infl[i] if i >= K else w[i] for i in alive])
  sc = np.abs(sub) * ti[:, None]
  flat = np.sort(sc.ravel())[::-1]
  cut = (
    flat[
      min(
        len(flat) - 1,
        int(
          np.searchsorted(np.cumsum(flat) / max(1e-12, flat.sum()), edge_share)
        ),
      )
    ]
    if flat.size
    else 0
  )
  # np.nonzero walks row-major: the order of a loop over targets, then sources
  ta, sb = np.nonzero((sub != 0) & (sc >= cut))
  links = [
    dict(
      source=nodes[alive[b_i]]['id'],
      target=nodes[alive[a_i]]['id'],
      weight=round(float(sub[a_i, b_i]), 5),
    )
    for a_i, b_i in zip(ta.tolist(), sb.tolist())
  ]
  for i in alive:
    nodes[i]['influence'] = round(float(infl[i] if i >= K else w[i]), 5)
  graph = dict(
    prompt=prompt,
    tokens=[t.decode([x]) for x in ids],
    model=MODEL if backend == 'mlx' else f'{MODEL} (bf16 dequant, fp32 torch)',
    revision=REVISION,
    plt=str(plt),
    fvu={l: tc['fvu'] for l, tc in enumerate(tcs)},
    logits=targets,
    nodes=[nodes[i] for i in alive],
    links=links,
    check=dict(
      forward=chk['forward'],
      replacement=chk['replacement'],
      completeness_logits=float(comp_logit),
      completeness_features=comp_feat,
    ),
    seconds=round(time.time() - t0, 1),
  )
  return graph


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument(
    '--plt', required=True, help='a transcoders.py output folder (all layers)'
  )
  ap.add_argument('--prompt', required=True)
  ap.add_argument(
    '--chat', action='store_true', help='wrap the prompt in the chat template'
  )
  ap.add_argument(
    '--logits', type=int, default=8, help='at most this many target logits'
  )
  ap.add_argument('--logit-mass', type=float, default=0.95)
  ap.add_argument(
    '--nodes', type=int, default=400, help='feature nodes to expand'
  )
  ap.add_argument('--batch', type=int, default=32)
  ap.add_argument('--node-share', type=float, default=0.8)
  ap.add_argument('--edge-share', type=float, default=0.98)
  ap.add_argument('--quantised', action='store_true')
  ap.add_argument(
    '--backend',
    choices=('mlx', 'torch'),
    default='mlx',
    help='torch: the bf16 dequant on CUDA (attribute_torch.py)',
  )
  ap.add_argument('--out', default='')
  args = ap.parse_args()

  import acts

  if args.backend == 'torch':
    from attribute_torch import load as load_torch

    model, tok, tcs = load_torch(Path(args.plt))
    lm = model
  else:
    from label import MODEL, REVISION, resolve
    from mlx_lm import load

    model, tok = load(resolve(MODEL, REVISION))
    lm = acts.text_model(model)
    if not args.quantised:
      acts.densify(lm)
    tcs = load_plt(Path(args.plt), len(lm.model.layers))
  t = getattr(tok, '_tokenizer', tok)
  if args.chat:
    ids = list(
      t.apply_chat_template(
        [{'role': 'user', 'content': args.prompt}],
        add_generation_prompt=True,
        enable_thinking=False,
      )
    )
  else:
    ids = acts.encode(tok, args.prompt, 512)
  graph = build(
    model,
    lm,
    t,
    tcs,
    ids,
    prompt=args.prompt,
    plt=args.plt,
    logits=args.logits,
    logit_mass=args.logit_mass,
    nodes_=args.nodes,
    batch=args.batch,
    node_share=args.node_share,
    edge_share=args.edge_share,
    backend=args.backend,
  )
  slug = (
    re.sub(r'[^a-z0-9]+', '-', args.prompt.lower()).strip('-')[:60] or 'graph'
  )
  out = Path(args.out) if args.out else OUT / f'{slug}.json'
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(graph, ensure_ascii=False) + '\n')
  nf = sum(1 for n in graph['nodes'] if n['kind'] == 'feature')
  log(
    f'{len(graph["nodes"])} nodes ({nf} features), {len(graph["links"])} links -> {out} in {graph["seconds"]}s'
  )


if __name__ == '__main__':
  main()

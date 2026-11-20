"""harvest_check (an interp_jobs.py job): the vLLM CLT harvest (garden_vllm/harvest.py) against
the torch engine's (garden_vllm/hf.py stream) on the same bf16 weights, rows and seed.

    python interp_jobs.py harvest_check [--rows 300 --rate_rows 2000 --keep 0.25 --seed 1]

1. the kept (row, pos) of both engines, in batch order;
2. per layer and site (mlp.in, mlp.out), each token's relative L2 error and cosine, vLLM vs
   torch, and the same for vLLM vs itself with another step packing (`ahead` 1 vs 4): the
   batch-shape floor of bf16 on one engine;
3. plt/v1 FVU per layer on both harvests (clt.score, the `score` job's metric);
4. harvest throughput, prompt and kept tokens/s, batches on the host as clt.shuffled takes them.

Writes the report to <out or VOL/harvest-check>/<time>.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

CTX, BATCH_TOKENS = 1024, 16384


def _timed(it, sync) -> tuple[list, float]:
  t0 = time.perf_counter()
  got = list(it)
  sync()
  return got, time.perf_counter() - t0


def _rate(name: str, got: list, dt: float, prompt: int, padded: int) -> dict:
  kept = sum(int(m['pos'].size) for _, m in got)
  r = dict(
    engine=name,
    seconds=round(dt, 2),
    prompt_tok=prompt,
    kept_tok=kept,
    prompt_tok_s=round(prompt / dt),
    kept_tok_s=round(kept / dt),
  )
  if padded:
    r['grid_tok'] = padded
  print(f'[harvest_check] {json.dumps(r)}', flush=True)
  return r


def _cat(got: list):
  import numpy as np
  import torch

  keys = np.concatenate([
    m['row'].astype(np.int64) << 16 | m['pos'] for _, m in got
  ])
  sites = sorted(got[0][0])
  return keys, {s: torch.cat([b[s] for b, _ in got]) for s in sites}


def _agree(ref: dict, got: dict) -> dict:
  """Per (layer, site): quantiles of each token's relative L2 error and cosine, and the pooled
  relative error ||A - B||_F / ||A||_F."""
  import torch

  q = torch.tensor([0.5, 0.9, 0.99, 1.0], device='cuda')
  out = {}
  for (l, part), a in ref.items():
    a = a.cuda().float()
    b = got[l, part].cuda().float()
    e = (a - b).norm(dim=1)
    rel = e / a.norm(dim=1).clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
    out[f'L{l:02d}.{part}'] = dict(
      rel_pooled=round(float(e.square().sum().sqrt() / a.norm()), 5),
      rel_q50_q90_q99_max=[round(float(v), 5) for v in torch.quantile(rel, q)],
      cos_min_q01_q50=[
        round(float(cos.min()), 5),
        round(float(torch.quantile(cos, 0.01)), 5),
        round(float(cos.median()), 5),
      ],
    )
  return out


def harvest_check(
  rows: int = 300,
  rate_rows: int = 2000,
  keep: float = 0.25,
  seed: int = 1,
  sidecar: str = '',
  eager: bool = False,
  mem: float = 0.40,
  out: str = '',
) -> dict:
  import clt
  import numpy as np
  import torch
  from garden_vllm import harvest, hf
  from modal_interp_engine import VOL, _rows, _torch_engine, harvest_engine

  name, rs = _rows(sidecar or None)
  cmp_rows, rate_rs = rs[:rows], rs[rows : rows + rate_rows]
  kw = dict(ctx=CTX, batch_tokens=BATCH_TOKENS, keep=keep, seed=seed)
  report: dict = dict(rows=name, n_rows=rows, rate_rows=len(rate_rs), **kw)

  model, tok, g = _torch_engine()

  def sizes(rr):
    plan = list(hf.groups(tok, rr, **kw))
    return (
      sum(len(i) for p in plan for i in p.ids),
      sum(p.pick.size for p in plan),
    )

  def torch_pass(rr):
    for b, m in hf.stream(model, tok, g, rr, meta=True, **kw):
      yield {k: v.cpu() for k, v in b.items()}, m  # the trainer's copy

  sync = torch.cuda.synchronize
  t_ref, dt = _timed(torch_pass(cmp_rows), sync)
  rates = [_rate('torch', t_ref, dt, *sizes(cmp_rows))]
  if rate_rs:
    t_rate, dt = _timed(torch_pass(rate_rs), sync)
    rates.append(_rate('torch', t_rate, dt, *sizes(rate_rs)))
    del t_rate
  model = g = None  # free the GPU for vLLM
  torch.cuda.empty_cache()

  t0 = time.perf_counter()
  eng = harvest_engine(n_max=BATCH_TOKENS, mem=mem, eager=eager)
  report['vllm_boot_s'] = round(time.perf_counter() - t0, 1)

  def vstream(rr, ahead):
    for b, m in harvest.stream(eng, tok, rr, meta=True, ahead=ahead, **kw):
      yield {k: v.cpu() for k, v in b.items()}, m

  v_ref, dt = _timed(vstream(cmp_rows, 4), sync)
  rates.append(_rate('vllm', v_ref, dt, sizes(cmp_rows)[0], 0))
  v_one, dt = _timed(vstream(cmp_rows, 1), sync)
  rates.append(_rate('vllm ahead=1', v_one, dt, sizes(cmp_rows)[0], 0))
  if rate_rs:
    v_rate, dt = _timed(vstream(rate_rs, 4), sync)
    rates.append(_rate('vllm', v_rate, dt, sizes(rate_rs)[0], 0))
    del v_rate
  report['throughput'] = rates
  report['gpu_free_gb_with_engine'] = round(
    torch.cuda.mem_get_info()[0] / 2**30, 1
  )
  eng = None

  kt, t_acts = _cat(t_ref)
  kv, v_acts = _cat(v_ref)
  k1, v1_acts = _cat(v_one)
  report['same_rows'] = dict(
    torch=int(kt.size),
    vllm=int(kv.size),
    same_order=bool(np.array_equal(kt, kv)),
    same_set=bool(np.array_equal(np.sort(kt), np.sort(kv))),
    batches=[len(t_ref), len(v_ref)],
    ahead1_same_order=bool(np.array_equal(kv, k1)),
  )
  if not report['same_rows']['same_order']:
    raise SystemExit(json.dumps(report))
  report['vllm_vs_torch'] = _agree(t_acts, v_acts)
  report['vllm_vs_vllm_ahead1'] = _agree(v_acts, v1_acts)

  m = clt.from_plt(VOL / 'plt').cuda()
  big = 1 << 40
  f_t = clt.score(m, (b for b, _ in t_ref), big)
  f_v = clt.score(m, (b for b, _ in v_ref), big)
  report['plt_v1_fvu'] = dict(
    torch=f_t, vllm=f_v, drift=[round(b - a, 4) for a, b in zip(f_t, f_v)]
  )
  dest = Path(out) if out else VOL / 'harvest-check'
  dest.mkdir(parents=True, exist_ok=True)
  f = dest / f'{time.strftime("%Y%m%dT%H%M%S")}.json'
  f.write_text(json.dumps(report, indent=1))
  summary = {
    k: v
    for k, v in report.items()
    if k not in ('vllm_vs_torch', 'vllm_vs_vllm_ahead1')
  }
  print(json.dumps(summary), flush=True)
  print(f'[harvest_check] report -> {f}', flush=True)
  return report

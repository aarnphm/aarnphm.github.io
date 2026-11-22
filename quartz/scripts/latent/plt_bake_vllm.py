"""plt_bake.py's selection bake on vLLM: the same meta.json and rows/<row>.bin, from the bf16
dequant (interp_jobs.py convert) through the garden_vllm plugin, so /embeddings reads it as is.

    python plt_bake_vllm.py --plt quartz/.quartz-cache/latent-plt/full-w8192-k64 [--limit N | --only rows.txt]
    python plt_bake_vllm.py --plt ... --index            # index/, gloss/, pooled.bin over rows/

Runs in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0, the sink is a queue) on the classic runner
(VLLM_USE_V2_MODEL_RUNNER=0). Every row is one prefill-only request (max_tokens 1): readout at
all 42 layers (garden::readout, the top --top codes of x/sx - b_pre, as plt_bake encodes them)
and attention at the global layers (garden_vllm/attend.py: softmax over the row with bos,
heads averaged, bos dropped, top --attn-top). vLLM's scheduler packs rows up to --batch-tokens
a step. Chunked prefill is off, so a row's whole prompt is in one step, as attend.py needs.

Numerics differ from the mlx bake by the model: bf16 dequant here, 4-bit there. Output defaults
to GARDEN_VOL/bake-vllm/<sidecar[:8]>, never the mlx bake's directory. Resumable like plt_bake.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modal_interp_engine import BF16, VOL
from plt_bake import all_texts, tokenize
from plt_bake_index import build_index, log, write_row


def bake_engine(cfg: dict, a):
  from vllm import EngineArgs
  from vllm.v1.engine.llm_engine import LLMEngine

  args = EngineArgs(
    model=str(BF16),
    dtype='bfloat16',
    max_model_len=max(2048, a.ctx + 16),
    max_num_seqs=a.seqs,
    max_num_batched_tokens=a.batch_tokens,
    gpu_memory_utilization=0.85,
    enforce_eager=a.eager,
    async_scheduling=False,  # runner.py reads a step's buffers before the next step writes them
    kv_sharing_fast_prefill=False,  # YOCO skips layers 24..41 on prompt rows
    enable_prefix_caching=False,  # a cached block gets no readout
    enable_chunked_prefill=False,  # attend.py: a row's keys all in its step
    hf_overrides={'architectures': ['GardenGemma4ForCausalLM'], 'garden': cfg},
    # attend.py recomputes its top-k from q and k, so any backend works; pinning one keeps rows
    # made on different GPUs on the same kernels
    attention_backend=a.attention_backend,
  )
  return LLMEngine.from_engine_args(args)


def to_row(rec: dict, T: int):
  """A sink record of one whole-prompt request -> plt_bake's (ids, acts, src, w) over tokens
  after bos: codes (T, L, K) strongest first, sources in plt_bake's t space (position - 1)."""
  ids = rec['ro_ids'].transpose(1, 0, 2)
  acts_ = rec['ro_vals'].transpose(1, 0, 2)
  src = rec['at_src'].transpose(1, 0, 2).astype(np.int64) - 1
  w = rec['at_w'].transpose(1, 0, 2)
  if rec['ro_from'] != 1 or ids.shape[0] != T or src.shape[0] != T:
    raise RuntimeError(
      f'garden record covers {ids.shape[0]} / {src.shape[0]} of {T} tokens'
    )
  o = np.argsort(-acts_, axis=-1, kind='stable')
  ids, acts_ = np.take_along_axis(ids, o, -1), np.take_along_axis(acts_, o, -1)
  o = np.argsort(-w, axis=-1, kind='stable')
  src, w = np.take_along_axis(src, o, -1), np.take_along_axis(w, o, -1)
  live = (w > 0) & (src >= 0) & (src <= np.arange(T)[:, None, None])
  return ids, acts_, np.where(live, src, 0), np.where(live, w, 0)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--plt', type=Path, required=True)
  ap.add_argument('--content', type=Path, default=Path('content'))
  ap.add_argument('--directory', default='embeddings')
  ap.add_argument('--kinds', default='note')
  ap.add_argument('--out', type=Path, default=None)
  ap.add_argument('--ctx', type=int, default=1024)
  ap.add_argument('--top', type=int, default=4)
  ap.add_argument('--attn-top', type=int, default=4)
  ap.add_argument('--batch-tokens', type=int, default=16384)
  ap.add_argument('--seqs', type=int, default=256)
  ap.add_argument('--readout-dtype', default='bfloat16')
  ap.add_argument('--eager', action='store_true')
  ap.add_argument(
    '--attention-backend',
    default=None,
    help='vLLM attention backend (default: its choice)',
  )
  ap.add_argument('--index-top', type=int, default=32)
  ap.add_argument('--limit', type=int, default=0)
  ap.add_argument(
    '--only', type=Path, default=None, help='file of row ids to bake'
  )
  ap.add_argument('--index', action='store_true')
  a = ap.parse_args()

  import acts

  digest, rows = acts.corpus(
    a.content.resolve(), a.directory, 0, a.kinds.split(',')
  )
  out = a.out or VOL / 'bake-vllm' / digest[:8]
  (out / 'rows').mkdir(parents=True, exist_ok=True)
  meta_path = out / 'meta.json'
  meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
  if a.index:
    build_index(out, meta['layers'], meta['width'], a.index_top, all_texts(a))
    return

  from garden_vllm import sink_for
  from garden_vllm.dicts import Dictionary
  from interp_jobs import MODEL, REVISION
  from modal_interp_engine import garden_cfg
  from transformers import AutoTokenizer
  from vllm import SamplingParams

  conf = json.loads((BF16 / 'config.json').read_text())
  conf = conf.get('text_config', conf)
  n = int(conf['num_hidden_layers'])
  glob = [
    i for i, t in enumerate(conf['layer_types']) if t == 'full_attention'
  ]
  M = Dictionary(a.plt).M
  meta.update(
    model=MODEL,
    revision=REVISION,
    sidecar=digest,
    plt=str(a.plt),
    layers=n,
    width=M,
    top=a.top,
    attnLayers=glob,
    attnTop=a.attn_top,
    ctx=a.ctx,
    spans='utf16',
    engine=f'vllm/bf16-dequant, readout {a.readout_dtype}',
  )
  meta.setdefault('rows', {})
  todo = [(r, t) for r, t in rows if not (out / 'rows' / f'{r}.bin').exists()]
  if a.only:
    want = {int(x) for x in a.only.read_text().split()}
    todo = [(r, t) for r, t in todo if r in want]
  if a.limit:
    todo = todo[: a.limit]
  tok = types.SimpleNamespace(
    _tokenizer=AutoTokenizer.from_pretrained(str(BF16))
  )
  enc = {f'b{r}': (r, *tokenize(tok, t, a.ctx)) for r, t in todo}
  log(
    f'{len(rows)} {a.kinds} rows in sidecar {digest[:8]}, {len(todo)} to bake, attention at {glob}'
  )

  cfg = garden_cfg(
    dict_path=str(a.plt),
    readout=list(range(n)),
    top=a.top,
    readout_dtype=a.readout_dtype,
    steer_slots=0,
    attn=glob,
    attn_top=a.attn_top,
    attn_window=a.ctx,
  )
  t0 = time.time()
  eng = bake_engine(cfg, a)
  boot = time.time() - t0
  log(f'engine up in {boot:.0f} s')
  sink = sink_for('memory')
  qs = {tag: sink.open(tag) for tag in enc}
  spec = dict(readout='all', attn=True, arrays=True)
  for tag, (r, ids, _, _) in enc.items():
    sp = SamplingParams(
      temperature=0.0, max_tokens=1, extra_args={'garden': dict(spec, tag=tag)}
    )
    eng.add_request(tag, {'prompt_token_ids': ids}, sp)

  t0, done_tok, done, last, steps = time.time(), 0, 0, 0.0, 0
  while eng.has_unfinished_requests():
    outs = eng.step()
    steps += 1
    for o in outs:
      if not o.finished:
        continue
      if o.request_id not in enc:
        raise RuntimeError(f'unknown request id {o.request_id}')
      r, ids, spans, cut = enc.pop(o.request_id)
      q = qs.pop(o.request_id)
      recs = []
      while not q.empty():
        recs.append(q.get())
      sink.close(o.request_id)
      if len(recs) != 1:
        raise RuntimeError(
          f'row {r}: {len(recs)} garden records, want 1 (chunked?)'
        )
      write_row(
        out / 'rows' / f'{r}.bin', spans, *to_row(recs[0], len(ids) - 1)
      )
      meta['rows'][str(r)] = [len(ids) - 1, bool(cut)]
      done_tok += len(ids) - 1
      done += 1
    if time.time() - last > 30 or not eng.has_unfinished_requests():
      last = time.time()
      meta_path.write_text(json.dumps(meta) + '\n')
      dt = max(time.time() - t0, 1e-9)
      log(
        f'{done}/{len(todo)} rows, {done_tok} tokens, {done_tok / dt:.0f} tok/s, {done / dt:.1f} rows/s, {steps} steps'
      )
  dt = time.time() - t0
  meta_path.write_text(json.dumps(meta) + '\n')
  summary = dict(
    rows=done,
    tokens=done_tok,
    bake_s=round(dt, 1),
    boot_s=round(boot, 1),
    steps=steps,
    tok_s=round(done_tok / max(dt, 1e-9)),
    rows_s=round(done / max(dt, 1e-9), 2),
    batch_tokens=a.batch_tokens,
    eager=a.eager,
    readout_dtype=a.readout_dtype,
  )
  log('summary', json.dumps(summary))
  if not a.limit and not a.only:
    build_index(out, n, M, a.index_top, all_texts(a))
  log('done', out)


if __name__ == '__main__':
  main()

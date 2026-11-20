"""The Gemma 4 E4B interp jobs, independent of where they run. Each reads and writes GARDEN_VOL
(modal_interp_engine.VOL): /vol on Modal (modal_interp.py, modal_gemma.py), any directory
elsewhere. `commit` persists a Modal volume; elsewhere it is a no-op.

    python interp_jobs.py fetch | convert | check | rows | score | train_clt | harvest_check [--name value ...]

Design and the go/no-go: docs/latent-interp-vllm.md, docs/latent-modal.md.
"""

from __future__ import annotations

import inspect
import itertools
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from modal_interp_engine import BF16, READOUT, VOL

MODEL = 'mlx-community/gemma-4-e4b-it-4bit'
REVISION = '475b9088d29754a3379866cf5aeb6b41acd313c2'  # label.REVISION: what the transcoders read
PLT = 'https://aarnphm.xyz/models/latent-plt/v1'  # published 2026-11-08, bf16, 42 x ~97 MB


def _noop() -> None:
  pass


def fetch(commit: Callable[[], None] = _noop) -> None:
  """The pinned mlx snapshot from the Hub, and the published transcoders and labels from R2."""
  import urllib.error
  import urllib.request

  from huggingface_hub import snapshot_download

  snapshot_download(
    MODEL,
    revision=REVISION,
    local_dir=VOL / 'gemma',
    allow_patterns=['*.json', '*.safetensors', '*.jinja'],
  )
  plt = VOL / 'plt'
  plt.mkdir(parents=True, exist_ok=True)

  def get(name: str) -> bytes:
    req = urllib.request.Request(
      f'{PLT}/{name}', headers={'User-Agent': 'garden-gemma-fetch/1'}
    )
    try:
      return urllib.request.urlopen(req, timeout=300).read()
    except (
      urllib.error.HTTPError
    ) as e:  # HTTPError does not pickle back to the client
      raise RuntimeError(f'{name}: HTTP {e.code}') from None

  def pull(name: str) -> None:
    """Stream to a dot file, resuming with Range after a cut connection."""
    part, done = plt / f'.{name}', plt / name
    for attempt in range(8):
      have = part.stat().st_size if part.exists() else 0
      headers = {'User-Agent': 'garden-gemma-fetch/1'}
      if have:
        headers['Range'] = f'bytes={have}-'
      try:
        with urllib.request.urlopen(
          urllib.request.Request(f'{PLT}/{name}', headers=headers), timeout=300
        ) as r:
          if have and r.status != 206:
            have = 0  # the server ignored Range: start over
          with part.open('ab' if have else 'wb') as f:
            while chunk := r.read(1 << 22):
              f.write(chunk)
        part.rename(done)
        return
      except urllib.error.HTTPError as e:
        raise RuntimeError(f'{name}: HTTP {e.code}') from None
      except Exception as e:  # IncompleteRead, resets
        print(
          f'[fetch] {name}: {type(e).__name__}, retry {attempt + 1}',
          flush=True,
        )
    raise RuntimeError(f'{name}: gave up after 8 tries')

  manifest = json.loads(get('manifest.json'))
  (plt / 'manifest.json').write_text(json.dumps(manifest))
  for name in [f'L{l:02d}.safetensors' for l in range(42)] + ['labels.json']:
    if not (plt / name).exists():
      pull(name)
      commit()  # a later run resumes from here
      print(f'[fetch] {name}', flush=True)
  commit()


def convert(commit: Callable[[], None] = _noop) -> None:
  """The mlx 4-bit snapshot dequantised (gemma_torch.mlx_state) and saved as a plain HF bf16
  checkpoint, so vLLM and torch both load safetensors straight to the GPU instead of unpacking
  for 52 s. Same weights as the transcoders' model; sha256 per shard in convert.json."""
  import hashlib
  import shutil

  import gemma_torch as g
  import torch

  src = VOL / 'gemma'
  t0 = time.perf_counter()
  model, tok = g.load_model(src, dtype=torch.bfloat16, device='cpu')
  BF16.mkdir(exist_ok=True)
  model.save_pretrained(str(BF16), max_shard_size='4GB')
  tok.save_pretrained(str(BF16))
  for name in ('generation_config.json', 'chat_template.jinja'):
    if (src / name).exists():
      shutil.copy(src / name, BF16 / name)
  sha = {}
  for f in sorted(BF16.glob('*.safetensors')):
    h = hashlib.sha256()
    with f.open('rb') as fh:
      for block in iter(lambda: fh.read(1 << 24), b''):
        h.update(block)
    sha[f.name] = h.hexdigest()
  (BF16 / 'convert.json').write_text(
    json.dumps(
      dict(
        source=MODEL,
        revision=REVISION,
        recipe='gemma_torch.mlx_state: fp32 dequant, cast bf16',
        files=sha,
      ),
      indent=1,
    )
  )
  commit()
  print(f'[convert] {time.perf_counter() - t0:.0f} s, {len(sha)} shards')


SAMPLE = [
  'attention is a soft dictionary lookup over keys and values, so a head is a learned retrieval.',
  'the high park loop is 5.6 km with one climb, and the descent on the west side is the fast part.',
  "Qu'est-ce que tu écris à la fin, quand le carnet est plein et que la lumière baisse ?",
  'a transcoder replaces an mlp with a sparse dictionary that reads its input and writes its output.',
]


def check(eager_too: bool = True) -> dict:
  """The spike that decides the serving path (docs/latent-interp-vllm.md, go/no-go):

  1. the plugin's CPU tests, on this environment's torch;
  2. teacher-forced readout codes, vLLM vs the torch engine on the same bf16 weights: top-4
     Jaccard per readout layer over every position (bar: >= 0.9, the torch-vs-mlx level);
  3. a steer changes greedy output, and an unsteered request in the same batch does not move;
  4. decode tok/s with CUDA graphs and with enforce_eager, and the cold-start parts."""
  import subprocess

  import torch
  from modal_interp_engine import engine, garden_cfg, run

  import garden_vllm

  tests = Path(garden_vllm.__file__).with_name('test_garden_vllm.py')
  subprocess.run(
    [sys.executable, '-m', 'pytest', '-q', str(tests)],
    check=True,
    cwd=tests.parent.parent,
  )
  from transformers import AutoTokenizer

  tok = AutoTokenizer.from_pretrained(str(BF16))
  rows = SAMPLE
  rf = VOL / 'rows'
  if rf.exists():
    files = sorted(rf.glob('*.jsonl'))
    if files:
      rows = [
        json.loads(x)['text'] for x in files[-1].read_text().splitlines()[:64]
      ]
  ids = [
    [tok.bos_token_id, *tok.encode(t, add_special_tokens=False)[:511]]
    for t in rows
  ]

  # torch engine reference: codes at every position, then free the GPU
  from garden_vllm import hf
  from garden_vllm.state import GardenConfig
  from transformers import Gemma4ForCausalLM

  t0 = time.perf_counter()
  ref_model = (
    Gemma4ForCausalLM
    .from_pretrained(
      str(BF16), dtype=torch.bfloat16, attn_implementation='eager'
    )
    .cuda()
    .eval()
  )
  print(f'[load] torch from bf16 safetensors {time.perf_counter() - t0:.1f} s')
  g = hf.install(
    ref_model, GardenConfig(**{**garden_cfg(steer_slots=0)}), n_max=4096
  )
  ref = []
  with torch.inference_mode():
    for p in ids:
      ref_model(input_ids=torch.tensor([p], device='cuda'), use_cache=False)
      ids_, vals_ = (
        g.ro_ids[:, : len(p)].cpu(),
        g.ro_vals[:, : len(p)].float().cpu(),
      )
      ref.append([
        [set(ids_[j, q][vals_[j, q] > 0].tolist()) for q in range(len(p))]
        for j in range(len(READOUT))
      ])
  del ref_model, g
  torch.cuda.empty_cache()

  report = {}
  for eager in [False, True] if eager_too else [False]:
    t0 = time.perf_counter()
    eng = engine(garden_cfg(), eager=eager, prefix_cache=False)
    boot = time.perf_counter() - t0
    got = run(
      eng,
      ids,
      [dict(readout='all')] * len(ids),
      1,
      [f'r{i}' for i in range(len(ids))],
    )
    jac = {l: [] for l in READOUT}
    for i, p in enumerate(ids):
      feats = got[f'r{i}']['readout']
      for pos in range(1, len(p)):
        for j, l in enumerate(READOUT):
          a = {f for ll, f, _ in feats.get(pos, []) if ll == l}
          b = ref[i][j][pos]
          jac[l].append(len(a & b) / max(1, len(a | b)))
    chat = tok.apply_chat_template(
      [{'role': 'user', 'content': 'say one sentence about gardens.'}],
      tokenize=True,
      add_generation_prompt=True,
      enable_thinking=False,
      return_dict=False,
    )
    t1 = time.perf_counter()
    plain = run(eng, [chat], [dict(readout='decode')], 96, ['plain'])['plain']
    dt = time.perf_counter() - t1
    both = run(
      eng,
      [chat, chat],
      [
        dict(readout='decode'),
        dict(readout='decode', steer=[dict(layer=21, id=0, s=4.0)]),
      ],
      96,
      ['same', 'steered'],
    )
    # control: the same two-row batch with no steer. If it also drifts from the solo run, the
    # difference is bf16 batch-shape numerics; a leak shows as `same` != `ctrl` instead
    ctrl = run(
      eng,
      [chat, chat],
      [dict(readout='decode'), dict(readout='decode')],
      96,
      ['ctrl', 'ctrl2'],
    )['ctrl']

    def first_diff(a, b):
      return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
        min(len(a), len(b)),
      )

    report['eager' if eager else 'graphs'] = dict(
      boot_s=round(boot, 1),
      code_jaccard={
        f'L{l}': round(sum(v) / len(v), 4) for l, v in jac.items()
      },
      decode_tps=round(len(plain['ids']) / dt, 1),
      unsteered_unchanged=both['same']['ids'] == ctrl['ids'],
      batch_drift_from_solo=first_diff(ctrl['ids'], plain['ids']),
      same_vs_ctrl_first_diff=first_diff(both['same']['ids'], ctrl['ids']),
      steer_changes_output=both['steered']['ids'] != plain['ids'],
      readout_every_token=all(
        pos in plain['readout']
        for pos in range(
          plain['prompt'] - 1, plain['prompt'] - 1 + len(plain['ids'])
        )
      ),
      text=tok.decode(plain['ids']),
    )
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    del eng
    torch.cuda.empty_cache()
  return report


def rows(
  content: str = 'content',
  directory: str = 'embeddings',
  seed: int = 0,
  out: str = '',
) -> Path:
  """The sidecar's canonical note and pdf rows (protected, private and draft notes are already
  out of the store) as jsonl, for the harvest. Uses acts.corpus, so the rows and their shuffle
  are the mlx cache's. Writes <out or VOL/rows>/<sidecar8>.jsonl."""
  import acts

  digest, rs = acts.corpus(Path(content), directory, seed)
  dest = (Path(out) if out else VOL / 'rows') / f'{digest[:8]}.jsonl'
  dest.parent.mkdir(parents=True, exist_ok=True)
  with dest.open('w') as f:
    for r, t in rs:
      f.write(json.dumps(dict(row=r, text=t), ensure_ascii=False) + '\n')
  print(f'[rows] {len(rs)} rows of sidecar {digest[:8]} -> {dest}')
  return dest


ENGINE = (
  'vllm-0.33/bf16-dequant'  # what the harvest runs on: the serving engine
)


def _harvest(mem: float):
  """vLLM with taps (modal_interp_engine.harvest_engine) and its tokenizer, for harvest.stream."""
  from modal_interp_engine import harvest_engine
  from transformers import AutoTokenizer

  return harvest_engine(mem=mem), AutoTokenizer.from_pretrained(str(BF16))


def score(tokens: int = 200_000, sidecar: str = '') -> list[int]:
  """Contract §6.1: each plt/v1 layer's fvu on bf16-dequant activations harvested by vLLM, against
  the fvu in its manifest (mlx). Any layer worse by more than 0.03 means plt/v2 on bf16 before
  vLLM serves v1 readouts."""
  import clt
  from garden_vllm import harvest
  from modal_interp_engine import _rows

  eng, tok = _harvest(0.5)
  name, rs = _rows(sidecar or None)
  batches = harvest.stream(
    eng, tok, rs, ctx=1024, batch_tokens=16384, keep=0.25, seed=1
  )
  m = clt.from_plt(VOL / 'plt').cuda()
  got = clt.score(m, batches, tokens)
  man = json.loads((VOL / 'plt' / 'manifest.json').read_text())
  want = [float(x['fvu']) for x in man.get('layers', [])] or [None] * len(got)
  worse = [
    l
    for l, (a, b) in enumerate(zip(got, want))
    if b is not None and a - b > 0.03
  ]
  print(
    json.dumps(
      dict(
        rows=name, engine=ENGINE, fvu=got, fvu_mlx=want, worse_than_003=worse
      )
    )
  )
  return worse


def train_clt(
  M: int = 4096,
  k: int = 32,
  span: int = 4,
  steps: int = 4500,
  keep: float = 0.25,
  sidecar: str = '',
  init_plt: bool = False,
  mem: float = 0.40,
  out: str = '',
  commit: Callable[[], None] = _noop,
) -> None:
  """The CLT pilot of the contract §6.3: harvest on vLLM in this process (no shard on disk: 18M
  tokens x 84 sites is 7.7 TB), shuffle, train, write <out or VOL/clt/<rows>-w<M>-k<k>-s<span>>.
  vLLM takes `mem` of the GPU, clt.train the rest. An epoch at keep 0.25 is ~5.8M tokens, so
  4,500 steps at batch 4096 take ~3.2 epochs. A rerun
  resumes from state.pt."""
  import clt
  import torch
  from garden_vllm import harvest
  from modal_interp_engine import _rows

  eng, tok = _harvest(mem)
  name, rs = _rows(sidecar or None)
  conf = json.loads((BF16 / 'config.json').read_text())
  conf = conf.get('text_config', conf)
  L, d = conf['num_hidden_layers'], conf['hidden_size']

  def passes():  # epochs reshuffle with a new seed until clt.train reaches `steps`
    for epoch in itertools.count():
      yield from harvest.stream(
        eng,
        tok,
        rs,
        ctx=1024,
        batch_tokens=16384,
        keep=keep,
        seed=7919 * epoch,
      )

  out = Path(out) if out else VOL / 'clt' / f'{name}-w{M}-k{k}-s{span}'
  m = clt.CLT(L, d, M, k, span)
  data = clt.shuffled(passes(), capacity=100_000, size=4096)
  if (out / 'state.pt').exists():
    m.load_state_dict(
      torch.load(out / 'state.pt', map_location='cpu')
    )  # a restart resumes
    m.cuda()
  elif init_plt:  # contract §2: reuse plt/v1's sx, sy, b_pre, W_skip (fitted on mlx activations)
    clt.load_plt(m, VOL / 'plt')
    m.cuda()
    clt.seed_dictionary(m, [next(data) for _ in range(max(1, M // 4096))])
  else:  # default: fit the moments on this engine's own activations (train() does it, then seeds)
    m.cuda()
  clt.train(
    m,
    data,
    out,
    steps=steps,
    info=dict(engine=ENGINE, model=MODEL, revision=REVISION, sidecar=name),
  )
  free, total = torch.cuda.mem_get_info()
  print(
    f'[train_clt] peak torch alloc {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB,'
    f' GPU in use {(total - free) / 2**30:.1f} of {total / 2**30:.0f} GiB',
    flush=True,
  )
  commit()


JOBS = dict(
  fetch=fetch,
  convert=convert,
  check=check,
  rows=rows,
  score=score,
  train_clt=train_clt,
  harvest_check='clt_harvest',  # imported on use: Modal images without it still load this file
)


def main(argv: list[str]) -> None:
  """`<job> --name value ...`, each value cast to the type of that parameter's default."""
  if not argv or argv[0] not in JOBS:
    raise SystemExit(
      f'usage: interp_jobs.py {{{"|".join(JOBS)}}} [--name value ...]'
    )
  job, rest = JOBS[argv[0]], argv[1:]
  if isinstance(job, str):
    job = getattr(__import__(job), argv[0])
  params = inspect.signature(job).parameters
  kw: dict[str, object] = {}
  for flag, value in zip(rest[::2], rest[1::2]):
    name = flag.removeprefix('--')
    if name not in params or name == 'commit':
      raise SystemExit(f'{argv[0]}: unknown option {flag}')
    default = params[name].default
    kw[name] = (
      value.lower() in ('1', 'true', 'yes')
      if isinstance(default, bool)
      else type(default)(value)
    )
  t0 = time.perf_counter()
  job(**kw)
  print(f'[{argv[0]}] done in {time.perf_counter() - t0:.0f} s', flush=True)


if __name__ == '__main__':
  main(sys.argv[1:])

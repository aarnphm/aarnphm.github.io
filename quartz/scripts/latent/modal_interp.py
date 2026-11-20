"""Gemma 4 E4B interp on Modal through vLLM + the garden_vllm plugin, and the CLT harvest.

Not deployed, and nothing here has run: deploying and GPU runs wait on aarnphm's go ($30/month
total for Modal, scale to zero, never warm). Design, costs and the go/no-go: docs/latent-interp-vllm.md.

    uvx modal run quartz/scripts/latent/modal_gemma.py::fetch       # once: mlx snapshot + plt/v1 into the volume
    uvx modal run quartz/scripts/latent/modal_interp.py::convert    # once: bf16 HF checkpoint for vLLM and torch (~$0.05, CPU)
    uvx modal run quartz/scripts/latent/modal_interp.py::check      # the spike: vLLM vs torch codes, compile vs eager, tok/s
    uvx modal run quartz/scripts/latent/modal_interp.py::rows       # on the Mac: the sidecar's public rows into the volume
    uvx modal run quartz/scripts/latent/modal_interp.py::score      # contract §6.1: plt/v1 fvu on vLLM-harvested activations
    uvx modal run quartz/scripts/latent/modal_interp.py::train_clt  # the CLT pilot, harvest on vLLM (H100, ~$3)
    uvx modal deploy quartz/scripts/latent/modal_interp.py          # /generate and /readout behind proxy auth

The job bodies live in interp_jobs.py, so any GPU host can run them without Modal.

The reader (/read with cites and masks, and /graph) stays on modal_gemma.py: cites need attention
weights and masks need an additive bias, which vLLM's attention kernels do not expose, and graphs
need a backward pass.
"""

from __future__ import annotations

import json
import time

import modal

import interp_jobs
from interp_jobs import MODEL, REVISION
from modal_interp_engine import (
  BF16,
  READOUT,
  VOL,
  engine,
  garden_cfg,
  run,
  steps,
)
from modal_interp_images import torch_image, vllm_image


app = modal.App('garden-interp')
volume = modal.Volume.from_name(
  'garden-gemma', create_if_missing=True
)  # shared with modal_gemma.py


@app.function(
  image=torch_image,
  volumes={VOL: volume},
  cpu=4,
  memory=40 * 1024,
  timeout=1800,
)
def convert():
  """interp_jobs.convert: the bf16 HF checkpoint vLLM and torch load (~$0.05, CPU)."""
  interp_jobs.convert(commit=volume.commit)


@app.function(
  image=vllm_image,
  volumes={VOL: volume},
  gpu='L40S',
  memory=48 * 1024,
  timeout=1800,
)
def check(eager_too: bool = True):
  """interp_jobs.check: the serving spike (vLLM vs torch codes, steer isolation, tok/s)."""
  return interp_jobs.check(eager_too)


@app.local_entrypoint()
def rows(
  content: str = 'content', directory: str = 'embeddings', seed: int = 0
):
  """On the Mac, from ~/workspace/garden: interp_jobs.rows into the volume, for the harvest."""
  import tempfile

  with tempfile.TemporaryDirectory() as tmp:
    f = interp_jobs.rows(content, directory, seed, out=tmp)
    with volume.batch_upload(force=True) as up:
      up.put_file(str(f), f'/rows/{f.name}')
  print(f'[rows] -> volume rows/{f.name}')


@app.function(
  image=vllm_image, volumes={VOL: volume}, gpu='L40S', timeout=3600
)
def score(tokens: int = 200_000, sidecar: str | None = None):
  """interp_jobs.score: contract §6.1, plt/v1 fvu on vLLM-harvested activations."""
  return interp_jobs.score(tokens, sidecar or '')


@app.function(
  image=vllm_image,
  volumes={VOL: volume},
  gpu='H100',
  # clt.shuffled holds 100k tokens x 84 sites (43 GB) on the host
  memory=128 * 1024,
  timeout=6 * 3600,
)
def train_clt(
  M: int = 4096,
  k: int = 32,
  span: int = 4,
  steps: int = 4500,
  keep: float = 0.25,
  sidecar: str | None = None,
  init_plt: bool = False,
):
  """interp_jobs.train_clt: the CLT pilot (H100, ~$3). Waits on aarnphm's go, like every Modal run."""
  interp_jobs.train_clt(
    M, k, span, steps, keep, sidecar or '', init_plt, commit=volume.commit
  )


@app.cls(
  image=vllm_image,
  gpu='L40S',
  volumes={VOL: volume},
  cpu=2,
  memory=24 * 1024,
  scaledown_window=60,  # $30/mo: cold starts are fine, idle GPU time is the bill
  max_containers=1,
  timeout=600,
)
class Interp:
  @modal.enter()
  def boot(self):
    import threading

    from transformers import AutoTokenizer

    self.tok = AutoTokenizer.from_pretrained(str(BF16))
    self.eng = engine(
      garden_cfg(), prefix_cache=False
    )  # cached rows would get no readout
    self.lock = threading.Lock()

  @modal.asgi_app(requires_proxy_auth=True)
  def web(self):
    import asyncio
    import uuid

    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def spec_of(req: dict) -> dict:
      steer = [
        dict(
          layer=int(s['layer']),
          id=int(s['id']),
          s=max(-8.0, min(8.0, float(s['s']))),
        )
        for s in (req.get('steer') or [])[:8]
      ]
      return dict(
        readout='decode' if req.get('readout', True) else False,
        steer=steer,
        steer_from=req.get('steer_from', 'all'),
      )

    @api.post('/generate')
    async def generate(request: Request):
      """{messages | prompt, max_tokens <= 256, readout, steer, steer_from} -> ndjson:
      {t, i, feat: [[layer, id, z]]} per token, then {done, tokens, decode_tps}."""
      req = await request.json()
      msgs = req.get('messages') or [
        {'role': 'user', 'content': str(req.get('prompt') or '')[:4000]}
      ]
      ids = self.tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
      )
      n = min(int(req.get('max_tokens') or 128), 256)
      tag = uuid.uuid4().hex
      spec = spec_of(req)

      def go():
        with self.lock:  # one engine loop; requests queue
          t = time.perf_counter()
          r = run(self.eng, [ids], [spec], n, [tag])[tag]
          return r, time.perf_counter() - t

      import queue
      import threading

      out: queue.SimpleQueue = queue.SimpleQueue()

      def loop():
        P, i = len(ids), 0
        try:
          with self.lock:  # one engine loop; requests queue behind it
            t = time.perf_counter()
            for _, new, feat, done in steps(self.eng, [ids], [spec], n, [tag]):
              for tid in new:
                out.put(
                  dict(
                    t=self.tok.decode([tid]), i=i, feat=feat.get(P - 1 + i, [])
                  )
                )
                i += 1
            dt = time.perf_counter() - t
          out.put(
            dict(
              done=True,
              tokens=dict(prompt=P, out=i),
              decode_tps=round(i / dt, 1) if dt else None,
            )
          )
        except Exception as e:  # the client sees why its stream ended
          out.put(dict(done=True, error=f'{type(e).__name__}: {e}'))

      threading.Thread(target=loop, daemon=True).start()

      async def stream():
        while True:
          ev = await asyncio.to_thread(out.get)
          yield json.dumps(ev, ensure_ascii=False) + '\n'
          if ev.get('done'):
            return

      return StreamingResponse(stream(), media_type='application/x-ndjson')

    @api.post('/readout')
    async def readout(request: Request):
      """{texts: [<= 64 strings]} -> [{tokens, feat: {pos: [[layer, id, z]]}}]: the bake's codes
      for every position, teacher-forced (prefix cache would skip rows, so texts are distinct)."""
      req = await request.json()
      texts = [str(t)[:8000] for t in (req.get('texts') or [])[:64]]
      if not texts:
        return JSONResponse(
          {'error': 'expected a list of texts'}, status_code=400
        )
      ids = [
        [
          self.tok.bos_token_id,
          *self.tok.encode(t, add_special_tokens=False)[:2047],
        ]
        for t in texts
      ]
      tags = [uuid.uuid4().hex for _ in ids]

      def go():
        with self.lock:
          return run(self.eng, ids, [dict(readout='all')] * len(ids), 1, tags)

      got = await asyncio.to_thread(go)
      return [
        dict(tokens=p, feat=got[t]['readout']) for p, t in zip(ids, tags)
      ]

    @api.get('/health')
    async def health():
      return {
        'model': MODEL,
        'revision': REVISION,
        'readout': list(READOUT),
        'engine': 'vllm-0.33/bf16-dequant',
      }

    return api

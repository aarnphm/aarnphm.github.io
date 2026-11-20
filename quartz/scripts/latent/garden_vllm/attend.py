"""Attention readout: per query token, the prompt positions it reads most at chosen layers.

vLLM's attention backends never materialise probabilities, so the model wraps each chosen
layer's `Attention` module and hands this its post-norm, post-rope q and k before the kernel
runs. The op recomputes the softmax for those rows only, in fp32, as plt_bake.bake_batch does on
mlx: probabilities over every causal source of the same request (bos included, the sink),
averaged over heads, then bos dropped and the top r kept.

Fixed shapes, so it records into a CUDA graph like the other ops: `seg` (n_max,) holds, per flat
row, the row of its request's first token (bos), and the planner rewrites it each step. A
request is read in one step only (prefill, whole prompt, no chunking), so all of its keys are
in the step's batch; padded and unarmed rows point at themselves.

KV-shared layers (Gemma 4 E4B: 24..41) get no k: they read the cache of an earlier layer of
the same type, so that layer's k is stashed in a buffer when it runs.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


@torch.library.custom_op('garden::attn_top', mutates_args=('ids', 'w'))
def attn_top(
  q: Tensor,
  k: Tensor,
  seg: Tensor,
  scale: float,
  heads: int,
  kv_heads: int,
  window: int,
  ids: Tensor,
  w: Tensor,
) -> None:
  """ids[:n], w[:n] = the top r sources of each row (as positions in its request, bos = 0) and
  their head-averaged probability. q (n, heads*hd), k (>= n, kv_heads*hd), seg (n_max,) int64.
  Sources of row i are rows seg[i] .. i, which lie within `window` rows before it."""
  n, r = q.shape[0], ids.shape[-1]
  hd = q.shape[1] // heads
  rep = heads // kv_heads
  qh = q.reshape(n, kv_heads, rep, hd).permute(1, 2, 0, 3).float()
  kh = k[:n].reshape(n, kv_heads, hd).permute(1, 0, 2).float()[:, None]
  sg = seg[:n]
  dev = q.device
  C = 512
  for c0 in range(0, n, C):
    c1 = min(n, c0 + C)
    s0 = max(0, c0 - window + 1)
    s = torch.matmul(qh[:, :, c0:c1], kh[..., s0:c1, :].transpose(-1, -2))
    qi = torch.arange(c0, c1, device=dev)[:, None]
    sj = torch.arange(s0, c1, device=dev)[None, :]
    first = sg[c0:c1, None]
    ok = (sj <= qi) & (sj >= first)
    p = (s * scale).masked_fill(~ok, float('-inf')).softmax(-1).mean((0, 1))
    # bos out, after the softmax that counted it
    p = p.masked_fill(sj == first, 0.0)
    kk = min(r, c1 - s0)
    v, i = p.topk(kk, dim=-1)
    if kk < r:
      ids[c0:c1].zero_()
      w[c0:c1].zero_()
    ids[c0:c1, :kk].copy_((i + s0 - first).to(ids.dtype))
    w[c0:c1, :kk].copy_(v.to(w.dtype))


@attn_top.register_fake
def _(q, k, seg, scale, heads, kv_heads, window, ids, w) -> None:
  return None


@torch.library.custom_op('garden::stash', mutates_args=('out',))
def stash(x: Tensor, out: Tensor) -> None:
  """out[:n] = x: a KV-source layer's k, for the shared layers after it."""
  out[: x.shape[0]].copy_(x.to(out.dtype))


@stash.register_fake
def _(x, out) -> None:
  return None


class Attend(torch.nn.Module):
  """Buffers and per-layer geometry for `attn_top`. `bind` is called once per wrapped layer at
  load; `run` inside the forward; `plan` / `take` on the host around it."""

  def __init__(self, layers, top: int, window: int, n_max: int, device=None):
    super().__init__()
    self.layers, self.top, self.window = tuple(layers), top, window
    self.index = {l: i for i, l in enumerate(self.layers)}
    A = len(self.layers)
    self.register_buffer(
      'seg', torch.arange(n_max, device=device), persistent=False
    )
    self.register_buffer(
      'ids',
      torch.zeros(A, n_max, top, dtype=torch.int32, device=device),
      False,
    )
    self.register_buffer(
      'w',
      torch.zeros(A, n_max, top, dtype=torch.float32, device=device),
      False,
    )
    self.geom: dict[int, tuple] = {}
    self.kept: set[int] = set()
    self._seg = np.arange(n_max, dtype=np.int64)
    self._base = np.arange(n_max, dtype=np.int64)

  def bind(
    self,
    l: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float,
    kv_from: int | None = None,
  ):
    """Layer l reads probabilities with this geometry; kv_from = the layer whose cache it reads
    (KV sharing), whose k is then kept."""
    self.geom[l] = (heads, kv_heads, head_dim, float(scale), kv_from)
    if kv_from is not None and kv_from not in self.kept:
      self.kept.add(kv_from)
      self.register_buffer(
        f'keys_L{kv_from:02d}',
        torch.zeros(
          self.seg.shape[0],
          kv_heads * head_dim,
          dtype=torch.bfloat16,
          device=self.seg.device,
        ),
        persistent=False,
      )

  def run(self, l: int, q: Tensor, k: Tensor | None) -> None:
    if k is not None and l in self.kept:
      stash(k, getattr(self, f'keys_L{l:02d}'))
    i = self.index.get(l)
    if i is None:
      return
    heads, kv_heads, _, scale, src = self.geom[l]
    if k is None:
      k = getattr(self, f'keys_L{src:02d}')
    attn_top(
      q,
      k,
      self.seg,
      scale,
      heads,
      kv_heads,
      self.window,
      self.ids[i],
      self.w[i],
    )

  def plan(self, spans) -> None:
    """spans: (flat offset, state.Req, armed) per request in batch order. An armed request
    must be its whole prompt from position 0, within the window. Every row of a request points
    at its first row; padding points at itself."""
    self._seg[:] = self._base
    for off, r, armed in spans:
      if armed and (r.start != 0 or r.n != r.prompt or r.n > self.window):
        raise RuntimeError(
          f'garden: attn wants a whole prompt of <= {self.window} tokens in one step'
          f' (got {r.start}+{r.n} of {r.prompt}): enable_chunked_prefill off, prefill only'
        )
      self._seg[off : off + r.n] = off
    with (
      torch.no_grad()
    ):  # pageable source: the copy is done when this returns
      self.seg.copy_(torch.from_numpy(self._seg))

  def take(self, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(src (A, n, r) int32 positions, w (A, n, r) fp32) of the step's rows."""
    return self.ids[:, :n].cpu().numpy(), self.w[:, :n].cpu().numpy()

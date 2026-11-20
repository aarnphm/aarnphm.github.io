"""attribute_frozen.py on torch (CUDA): the frozen replacement model over an HF Gemma4ForCausalLM.

The weights are the bf16 dequant of the 4-bit checkpoint (modal_interp_engine.BF16), held and
computed in fp32: bf16 -> fp32 is exact, and the mlx path computes record and linear in fp32
too, so completeness holds to fp32 rounding. The embedding scale is set to its bf16 value
(sqrt(2560) -> 50.5), as mlx-lm, vLLM and HF in bf16 apply it.

    model, tok, tcs = load(plt)     # tok wraps the HF tokenizer as mlx-lm's TokenizerWrapper does
    frozen, S, hf = record(model, tcs, ids)
    out = linear(model, tcs, frozen, h0, writes)

Batches pad on the right: under the causal mask a real position never reads a later one, and
every other op is per position, so a prompt's record does not depend on its batch mates.
GARDEN_BF16 overrides the checkpoint directory and GARDEN_TC the transcoder directory (node-local
copies, say); graphs keep naming the --plt they were asked for.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch


def load(plt: Path, model_dir: str | Path | None = None, device: str = 'cuda'):
  """(model, tok, transcoders). `tok._tokenizer` is the HF tokenizer, so acts.encode and
  plt_bake.tokenize read it as they read mlx-lm's wrapper."""
  from transformers import AutoTokenizer, Gemma4ForCausalLM
  from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextRotaryEmbedding,
  )

  from modal_interp_engine import BF16

  src = str(model_dir or os.environ.get('GARDEN_BF16') or BF16)
  # no TF32: completeness is checked to fp32 rounding
  torch.set_float32_matmul_precision('highest')
  model = (
    Gemma4ForCausalLM
    .from_pretrained(src, dtype=torch.float32, attn_implementation='eager')
    .to(device)
    .eval()
  )
  model.requires_grad_(False)
  m = model.model
  m.rotary_emb = Gemma4TextRotaryEmbedding(model.config).to(device)
  for e in (m.embed_tokens, getattr(m, 'embed_tokens_per_layer', None)):
    if e is not None:
      s = torch.tensor(e.scalar_embed_scale, dtype=torch.bfloat16)
      e.embed_scale = s.float().to(device)
  tok = AutoTokenizer.from_pretrained(src)
  return (
    model,
    SimpleNamespace(_tokenizer=tok),
    load_plt(Path(os.environ.get('GARDEN_TC') or plt), len(m.layers), device),
  )


def load_plt(path: Path, n_layers: int, device: str = 'cuda'):
  from safetensors.torch import load_file

  tcs = []
  for l in range(n_layers):
    f = path / f'L{l:02d}.safetensors'
    if not f.exists():
      raise SystemExit(
        f'{path} has no transcoder for layer {l}: train all layers first'
      )
    w = {k: v.to(device, torch.float32) for k, v in load_file(str(f)).items()}
    meta = json.loads(f.with_suffix('.json').read_text())
    tcs.append(
      dict(
        W_enc=w['W_enc'],
        b_enc=w['b_enc'],
        W_dec=w['W_dec'],
        W_skip=w['W_skip'],
        b_dec=w['b_dec'],
        b_pre=w.get('b_pre', torch.zeros_like(w['b_dec'])),
        sx=float(w['sx'].reshape(-1)[0]),
        sy=float(w['sy'].reshape(-1)[0]),
        k=int(meta['k']),
        fvu=meta.get('fvu'),
      )
    )
  return tcs


def inv_rms(x: torch.Tensor, eps: float) -> torch.Tensor:
  return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def bias_of(tc):
  """attribute_frozen.bias_of: b_dec less the skip map of the input mean."""
  return tc['b_dec'] - tc['b_pre'] @ tc['W_skip']


def encode_tc(tc, x: torch.Tensor):
  """Transcoder code of x (P, d) in model units: (pre-activation, z)."""
  xc = x / tc['sx'] - tc['b_pre']
  pre = xc @ tc['W_enc'] + tc['b_enc']
  thr = pre.topk(tc['k'], dim=-1).values.min(-1, keepdim=True).values
  return pre, torch.where(pre >= thr, pre.clamp_min(0), torch.zeros_like(pre))


def masks(cfg, P: int, device):
  i = torch.arange(P, device=device)[:, None]
  j = torch.arange(P, device=device)[None, :]
  causal = j <= i
  neg = torch.tensor(-1e30, device=device)
  zero = torch.tensor(0.0, device=device)
  return {
    'full_attention': torch.where(causal, zero, neg),
    'sliding_attention': torch.where(
      causal & (i - j < cfg.sliding_window), zero, neg
    ),
  }


def record(model, tcs, ids: list[int]):
  """attribute_frozen.record: the true forward on one prompt with attention written out.
  Returns (frozen, sources, final normed residual (1, P, d))."""
  return record_many(model, tcs, [ids])[0]


def padded(model, seqs: list[list[int]]) -> torch.Tensor:
  P = max(map(len, seqs))
  x = torch.zeros(len(seqs), P, dtype=torch.long)
  for b, q in enumerate(seqs):
    x[b, : len(q)] = torch.tensor(q)
  return x.to(model.model.embed_tokens.weight.device)


@torch.no_grad()
def record_many(model, tcs, seqs: list[list[int]]):
  """record for B prompts in one forward, right-padded: [(frozen, sources, hf)] per prompt,
  each cut to its own length (views into the batch)."""
  from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

  m, cfg = model.model, model.config
  eps = cfg.rms_norm_eps
  dev = m.embed_tokens.weight.device
  x_ids = padded(model, seqs)
  B, P = x_ids.shape
  h = m.embed_tokens(x_ids)  # scaled
  h0 = h
  ple = m.project_per_layer_inputs(h, m.get_per_layer_inputs(x_ids, h))
  pos = torch.arange(P, device=dev)[None]
  rope = {t: m.rotary_emb(h, pos, t) for t in set(cfg.layer_types)}
  mk = masks(cfg, P, dev)
  kvs, store = {}, {}
  F, S = [], []
  H = cfg.num_attention_heads
  for i, layer in enumerate(m.layers):
    att = layer.self_attn
    hd = att.head_dim
    cos, sin = rope[att.layer_type]
    s_in = inv_rms(h, eps)
    hn = h * s_in * layer.input_layernorm.weight
    q = att.q_norm(att.q_proj(hn).view(B, P, H, hd))
    q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2).transpose(1, 2)
    s_v = None
    if att.is_kv_shared_layer:
      src = store[att.layer_type]
      k, v = kvs[src]
    else:
      if att.v_proj is None:
        raise NotImplementedError('attention_k_eq_v layers are not covered')
      k = att.k_norm(att.k_proj(hn).view(B, P, -1, hd))
      k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2).transpose(1, 2)
      vraw = att.v_proj(hn).view(B, P, -1, hd)
      s_v = inv_rms(vraw, eps)
      v = (vraw * s_v).transpose(1, 2)
      src = i
      kvs[i] = (k, v)
      if att.store_full_length_kv:
        store[att.layer_type] = i
    rep = H // k.shape[1]
    kk = k.repeat_interleave(rep, 1)
    vv = v.repeat_interleave(rep, 1)
    scores = (q @ kk.transpose(-1, -2)) * att.scaling
    probs = torch.softmax(scores + mk[att.layer_type], dim=-1)
    a = att.o_proj((probs @ vv).transpose(1, 2).reshape(B, P, -1))
    s_pa = inv_rms(a, eps)
    mid = h + a * s_pa * layer.post_attention_layernorm.weight
    s_pf = inv_rms(mid, eps)
    x = mid * s_pf * layer.pre_feedforward_layernorm.weight
    y = layer.post_feedforward_layernorm(layer.mlp(x))
    h1 = mid + y
    if layer.hidden_size_per_layer_input:
      g = layer.act_fn(layer.per_layer_input_gate(h1)) * ple[:, :, i, :]
      g = layer.post_per_layer_input_norm(layer.per_layer_projection(g))
      y = y + g
      h1 = h1 + g
    h = h1 * layer.layer_scalar
    tc = tcs[i]
    pre, z = encode_tc(tc, x)
    skip = (x / tc['sx'] - tc['b_pre']) @ tc['W_skip'] * tc['sy']
    yhat = (z @ tc['W_dec'] + tc['b_dec']) * tc['sy'] + skip
    F.append(
      dict(
        s_in=s_in,
        s_v=s_v,
        kv_src=src,
        probs=probs,
        s_pa=s_pa,
        s_pf=s_pf,
        scalar=layer.layer_scalar,
      )
    )
    S.append(dict(z=z, pre=pre, err=y - yhat, x=x))
  s_fin = inv_rms(h, eps)
  hf = h * s_fin * m.norm.weight
  out = []
  for b, q in enumerate(seqs):
    n, r = len(q), slice(b, b + 1)
    layers = []
    for f in F:
      g = dict(f, probs=f['probs'][r, :, :n, :n])
      for k in ('s_in', 's_pa', 's_pf', 's_v'):
        if g[k] is not None:
          g[k] = g[k][r, :n]
      layers.append(g)
    src = [{k: v[b, :n] for k, v in s.items()} for s in S]
    fr = dict(layers=layers, s_fin=s_fin[r, :n], h0=h0[r, :n])
    out.append((fr, src, hf[r, :n]))
  return out


def linear(
  model, tcs, frozen, h0, writes, stop: int | None = None, xs=None, idx=None
):
  """attribute_frozen.linear: h0 (B, P, d), writes[l] (B, P, d). Returns the final normed
  residual, or with stop=l the MLP input of layer l. `xs`, a list, collects every layer's MLP
  input on the way, so one pass serves targets at different layers. The frozen tensors carry
  one row per prompt; idx (B,) names each row's prompt (None: every row is prompt 0)."""
  m = model.model
  H = model.config.num_attention_heads
  h = h0

  def at(t):
    return t if idx is None else t[idx]

  vs = {}
  for i, layer in enumerate(m.layers):
    f = frozen['layers'][i]
    att = layer.self_attn
    B, P, _ = h.shape
    if not att.is_kv_shared_layer:
      hn = h * at(f['s_in']) * layer.input_layernorm.weight
      v = att.v_proj(hn).view(B, P, -1, att.head_dim) * at(f['s_v'])
      vs[i] = v.transpose(1, 2)
    v = vs[f['kv_src']]
    vv = v.repeat_interleave(H // v.shape[1], 1)
    a = att.o_proj((at(f['probs']) @ vv).transpose(1, 2).reshape(B, P, -1))
    mid = h + a * at(f['s_pa']) * layer.post_attention_layernorm.weight
    x = mid * at(f['s_pf']) * layer.pre_feedforward_layernorm.weight
    if xs is not None:
      xs.append(x)
    if stop == i:
      return x
    tc = tcs[i]
    h = (mid + writes[i] + (x / tc['sx']) @ tc['W_skip'] * tc['sy']) * f[
      'scalar'
    ]
  return h * at(frozen['s_fin']) * m.norm.weight


def unembed_rows(model, ids: list[int]) -> torch.Tensor:
  w = model.model.embed_tokens.weight  # tied to lm_head
  return w[torch.tensor(ids, device=w.device)]


def unembed_mean(model) -> torch.Tensor:
  return model.model.embed_tokens.weight.mean(0)


@torch.no_grad()
def next_probs(model, seq: list[int]):
  """plt_graphs.pick's library forward: (p of each next token (P-1,), top-1 (P-1,)) as numpy."""
  return next_probs_many(model, [seq])[0]


@torch.no_grad()
def next_probs_many(model, seqs: list[list[int]], chunk: int = 8):
  """next_probs of each sequence, right-padded `chunk` at a time (a 256-token passage holds
  256 x 262k fp32 logits, 0.27 GB)."""
  out = []
  for a in range(0, len(seqs), chunk):
    part = seqs[a : a + chunk]
    x = padded(model, part)
    logits = model(input_ids=x, use_cache=False).logits.float()
    for b, q in enumerate(part):
      n = len(q)
      lp = logits[b, : n - 1]
      p = (lp.gather(-1, x[b, 1:n, None])[:, 0] - lp.logsumexp(-1)).exp()
      out.append((p.cpu().numpy(), lp.argmax(-1).cpu().numpy()))
  return out

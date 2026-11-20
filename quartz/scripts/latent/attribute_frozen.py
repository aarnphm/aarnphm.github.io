"""attribute.py's frozen replacement model and transcoder helpers: load_plt, encode_tc, record,
linear, unembed_rows and unembed_mean."""

from __future__ import annotations

import json
from pathlib import Path


def inv_rms(x, eps: float):
  import mlx.core as mx

  x = x.astype(mx.float32)
  return mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)


def weight(norm):
  return norm.weight if 'weight' in norm else None


def nrm(x, s, w):
  """RMSNorm with its 1/rms frozen to s."""
  return x * s if w is None else x * s * w


def load_plt(path: Path, n_layers: int):
  import mlx.core as mx

  tcs = []
  for l in range(n_layers):
    f = path / f'L{l:02d}.safetensors'
    if not f.exists():
      raise SystemExit(
        f'{path} has no transcoder for layer {l}: train all layers first'
      )
    w = mx.load(str(f))
    meta = json.loads(f.with_suffix('.json').read_text())
    tcs.append(
      dict(
        W_enc=w['W_enc'].astype(mx.float32),
        b_enc=w['b_enc'].astype(mx.float32),
        W_dec=w['W_dec'].astype(mx.float32),
        W_skip=w['W_skip'].astype(mx.float32),
        b_dec=w['b_dec'].astype(mx.float32),
        b_pre=(
          w['b_pre'] if 'b_pre' in w else mx.zeros_like(w['b_dec'])
        ).astype(mx.float32),
        sx=float(w['sx'][0]),
        sy=float(w['sy'][0]),
        k=int(meta['k']),
        fvu=meta.get('fvu'),
      )
    )
  return tcs


def bias_of(tc):
  """The constant part of a layer's write: b_dec, less the skip map of the input mean (the frozen
  model keeps the skip path linear, x' W_skip, and its offset joins the bias node)."""
  return tc['b_dec'] - tc['b_pre'] @ tc['W_skip']


def encode_tc(tc, x):
  """Transcoder code of x (P, d) in model units: (pre-activation, z)."""
  import mlx.core as mx

  xc = x.astype(mx.float32) / tc['sx'] - tc['b_pre']
  pre = xc @ tc['W_enc'] + tc['b_enc']
  thr = mx.topk(pre, tc['k'], axis=-1).min(axis=-1, keepdims=True)
  return pre, mx.where(pre >= thr, mx.maximum(pre, 0), 0)


def masks(lm, P: int):
  import mlx.core as mx

  i = mx.arange(P)[:, None]
  j = mx.arange(P)[None, :]
  causal = j <= i
  w = lm.model.window_size
  neg = mx.array(-1e30, mx.float32)
  return {
    'full_attention': mx.where(causal, 0.0, neg),
    'sliding_attention': mx.where(causal & (i - j < w), 0.0, neg),
  }


def record(lm, tcs, ids: list[int]):
  """The true forward on one prompt, attention written out so its pattern can be kept, with
  every quantity the frozen model needs. Returns (frozen, sources, logits)."""
  import mlx.core as mx
  import mlx.nn as nn

  m = lm.model
  eps = lm.args.rms_norm_eps
  x_ids = mx.array([ids], dtype=mx.int32)
  P = len(ids)
  emb = m.embed_tokens(x_ids)
  h = (emb * m.embed_scale).astype(mx.float32)
  h0 = h
  ple = m._project_per_layer_inputs(
    emb * m.embed_scale, m._get_per_layer_inputs(x_ids, emb)
  ).astype(mx.float32)
  mk = masks(lm, P)
  kvs = {}
  F = []  # per layer: frozen factors and pattern
  S = []  # per layer: transcoder sources
  for i, layer in enumerate(m.layers):
    att = layer.self_attn
    H, hd = att.n_heads, att.head_dim
    s_in = inv_rms(h, eps)
    hn = nrm(h, s_in, weight(layer.input_layernorm))
    q = att.q_norm(att.q_proj(hn).reshape(1, P, H, hd)).transpose(0, 2, 1, 3)
    q = att.rope(q, offset=0)
    if att.has_kv:
      KV = att.n_kv_heads
      k = att.k_norm(att.k_proj(hn).reshape(1, P, KV, hd)).transpose(
        0, 2, 1, 3
      )
      k = att.rope(k, offset=0)
      vraw = att.v_proj(hn).reshape(1, P, KV, hd).astype(mx.float32)
      s_v = inv_rms(vraw, eps)
      v = (vraw * s_v).transpose(0, 2, 1, 3)
      kvs[i] = (k, v, i, s_v)
      src = i
    else:
      src = m.previous_kvs[i]
      k, v, _, s_v = kvs[src]
    rep = H // k.shape[1]
    kk = mx.repeat(k, rep, axis=1).astype(mx.float32)
    vv = mx.repeat(v, rep, axis=1)
    scores = (q.astype(mx.float32) @ kk.transpose(0, 1, 3, 2)) * att.scale
    probs = mx.softmax(scores + mk[layer.layer_type], axis=-1)
    a = (probs @ vv).transpose(0, 2, 1, 3).reshape(1, P, -1)
    a = att.o_proj(a)
    s_pa = inv_rms(a, eps)
    mid = h + nrm(a, s_pa, weight(layer.post_attention_layernorm))
    s_pf = inv_rms(mid, eps)
    x = nrm(mid, s_pf, weight(layer.pre_feedforward_layernorm))
    mo = layer.mlp(x)
    s_po = inv_rms(mo, eps)
    y = nrm(mo, s_po, weight(layer.post_feedforward_layernorm))
    h1 = mid + y
    if layer.per_layer_input_gate is not None:
      g = nn.gelu_approx(layer.per_layer_input_gate(h1)) * ple[:, :, i, :]
      g = layer.post_per_layer_input_norm(layer.per_layer_projection(g))
      y = y + g
      h1 = h1 + g
    scalar = layer.layer_scalar if layer.layer_scalar is not None else 1.0
    h = h1 * scalar
    tc = tcs[i]
    pre, z = encode_tc(tc, x[0])
    skip = (x[0] / tc['sx'] - tc['b_pre']) @ tc['W_skip'] * tc['sy']
    yhat = (z @ tc['W_dec'] + tc['b_dec']) * tc['sy'] + skip
    err = y[0] - yhat
    F.append(
      dict(
        s_in=s_in,
        s_v=s_v,
        kv_src=src,
        probs=probs,
        s_pa=s_pa,
        s_pf=s_pf,
        scalar=scalar,
      )
    )
    S.append(dict(z=z, pre=pre, err=err, x=x[0], y=y[0]))
  s_fin = inv_rms(h, eps)
  hf = nrm(h, s_fin, weight(m.norm))
  return dict(layers=F, s_fin=s_fin, h0=h0), S, hf


def linear(lm, tcs, frozen, h0, writes, stop: int | None = None):
  """The frozen replacement model: h0 (B, P, d), writes[l] (B, P, d) = everything a layer adds
  besides its skip path. Returns the final normed residual (B, P, d), or with stop=l the MLP
  input of layer l."""
  m = lm.model
  h = h0
  vs = {}
  for i, layer in enumerate(m.layers):
    f = frozen['layers'][i]
    att = layer.self_attn
    B, P, _ = h.shape
    if att.has_kv:
      hn = nrm(h, f['s_in'], weight(layer.input_layernorm))
      KV, hd = att.n_kv_heads, att.head_dim
      v = (att.v_proj(hn).reshape(B, P, KV, hd) * f['s_v']).transpose(
        0, 2, 1, 3
      )
      vs[i] = v
    v = vs[f['kv_src']]
    import mlx.core as mx

    vv = mx.repeat(v, att.n_heads // v.shape[1], axis=1)
    a = (f['probs'] @ vv).transpose(0, 2, 1, 3).reshape(B, P, -1)
    a = att.o_proj(a)
    mid = h + nrm(a, f['s_pa'], weight(layer.post_attention_layernorm))
    x = nrm(mid, f['s_pf'], weight(layer.pre_feedforward_layernorm))
    if stop == i:
      return x
    tc = tcs[i]
    h = (mid + writes[i] + (x / tc['sx']) @ tc['W_skip'] * tc['sy']) * f[
      'scalar'
    ]
  return nrm(h, frozen['s_fin'], weight(m.norm))


def unembed_rows(lm, ids: list[int]):
  import mlx.core as mx

  return lm.model.embed_tokens(mx.array(ids, dtype=mx.int32)).astype(
    mx.float32
  )


def unembed_mean(lm, chunk: int = 16384):
  import mlx.core as mx

  V = lm.args.vocab_size
  acc = mx.zeros((lm.args.hidden_size,), mx.float32)
  for a in range(0, V, chunk):
    rows = lm.model.embed_tokens(mx.arange(a, min(V, a + chunk))).astype(
      mx.float32
    )
    acc = acc + rows.sum(axis=0)
    mx.eval(acc)
  return acc / V

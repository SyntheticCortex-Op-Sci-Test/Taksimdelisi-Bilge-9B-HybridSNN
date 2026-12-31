"""Bilge weights running as a hybrid spiking neural network (SNN).

Every weight matrix inside the layers is stored in 8 bits and is read by +1 / -1 spikes that arrive over time:
    sender    V(0) = signal / (step * 2^B);  |V| >= 2/3 -> spike s = sign(V);  V <- 2 (V - s)      (last step: threshold 1/2)
    receiver  U <- U + 2^(B - t) * sum_j( w_ij * step_j * s_j(t) )
At the end of the loop U equals the weighted sum of round(signal / step). `spike_loop=True` really runs the loop; by default the
same result is computed directly, which is much faster on a GPU or CPU. Softmax, normalization, the SiLU gate, the embedding and
the output layer stay classic, so the network is a hybrid. The very first token is computed without spikes.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_bilge_snn import BilgeSnnConfig

LIMIT = 32767
CACHE = "cache" if "cache" in CausalLMOutputWithPast.__dataclass_fields__ else "past_key_values"      # newer transformers versions renamed the cache


def spike_round(x):
    r = x.trunc()
    return r + x.sign() * ((x - r).abs() >= 0.5)


def spike_masks(n):
    """Signed spikes of an integer as (+1 mask, -1 mask); bit i is the spike that arrives i steps before the end."""
    a = n.abs().int()
    p, e = ((3 * a) & ~a) >> 1, (a & ~(3 * a)) >> 1
    neg = n < 0
    return torch.where(neg, e, p), torch.where(neg, p, e)


def without_last(n, b):
    """What has been received before the last b steps."""
    if b == 0:
        return n
    p, e = spike_masks(n)
    return ((p >> b << b) - (e >> b << b)).to(n.dtype)


def count_spikes(n):
    p, e = spike_masks(n)
    x = (p | e).long()
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & 0xFFFFFFFF) >> 24


def fire(v, B):
    """The real time loop of the sending neurons: yields (step, spikes)."""
    v = v / 2**B
    for t in range(B + 1):
        th = 2 / 3 if t < B else 0.5
        s = (v >= th).to(v.dtype) - (v <= -th).to(v.dtype)
        v = 2 * (v - s)
        yield t, s


class Run:
    """What the layers share during one call. A plain object: accelerate moves modules it finds among the arguments, so the model itself is never passed."""

    def __init__(self, spike_loop, stats):
        self.spike_loop, self.stats, self.first = spike_loop, stats, None

    def loop(self, x, step, W, first):
        """Runs the time loop for real: spikes are sent one step at a time and the receiver accumulates them."""
        z = (x.float() / step).masked_fill(first, 0.0)
        B = max(1, math.ceil(math.log2(max(1.0, float(z.abs().max())))))
        U, W32 = 0, W.float()
        for t, d in fire(z, B):
            U = U + 2.0 ** (B - t) * F.linear(d * step, W32)
        return torch.where(first, F.linear(x.float(), W32), U)

    def read(self, proj, x, step):
        W = proj.dense(x.dtype)
        if self.spike_loop:
            return self.loop(x, step, W, self.first).to(x.dtype)
        return F.linear(torch.where(self.first, x.float(), spike_round(x.float() / step) * step).to(x.dtype), W)

    def note(self, layer, **values):
        self.stats.setdefault(layer, {}).update(values)


class SpikingWeight(nn.Module):
    """An 8-bit weight matrix with one scale per group of 64 weights."""

    def __init__(self, rows, cols, group):
        super().__init__()
        self.group = group
        self.register_buffer("weight", torch.zeros(rows, cols, dtype=torch.int8))
        self.register_buffer("scale", torch.zeros(rows, cols // group, dtype=torch.float32))

    def dense(self, dtype):
        w = self.weight.view(self.weight.shape[0], -1, self.group).float() * self.scale.float()[..., None]
        return w.view(self.weight.shape).to(dtype)


class Norm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(size)), eps

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class SpikeSettings(nn.Module):
    """Per-layer spike steps, thresholds and resting current. All of them were computed without training and without text."""

    def __init__(self, c):
        super().__init__()
        H, M, R, q, k, d = c.hidden_size, c.intermediate_size, c.rest_rank, c.num_attention_heads, c.num_key_value_heads, c.head_dim
        for name, shape in dict(att_in=(H,), mlp_in=(H,), v_step=(k, 1, d), o_step=(q, 1, d), mlp_out=(M,), impact=(M,), column=(M,), gate_noise=(M,), up_noise=(M,),
                                threshold=(1,), tolerance=(1,), rest_read=(H, R), rest_center=(R,), rest_write=(R, H), rest_bias=(H,)).items():
            self.register_buffer(name, torch.zeros(shape, dtype=torch.float32))


class Attention(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        H, d, g = c.hidden_size, c.head_dim, c.weight_group
        self.c, self.layer = c, layer
        self.q_proj, self.k_proj = SpikingWeight(c.num_attention_heads * d, H, g), SpikingWeight(c.num_key_value_heads * d, H, g)
        self.v_proj, self.o_proj = SpikingWeight(c.num_key_value_heads * d, H, g), SpikingWeight(H, c.num_attention_heads * d, g)
        self.q_norm, self.k_norm = Norm(d, c.rms_norm_eps), Norm(d, c.rms_norm_eps)

    def forward(self, x, s, rope, seen, first_key, cache, net):
        c, (B, T, _) = self.c, x.shape
        split = lambda y, h: y.view(B, T, h, c.head_dim)
        q, k, v = (net.read(p, x, s.att_in) for p in (self.q_proj, self.k_proj, self.v_proj))
        q = self.q_norm(split(q, c.num_attention_heads)).transpose(1, 2)
        k = self.k_norm(split(k, c.num_key_value_heads)).transpose(1, 2)
        v = split(v, c.num_key_value_heads).transpose(1, 2).float()
        cos, sin = rope
        turn = lambda y: torch.cat([-y[..., c.head_dim // 2:], y[..., : c.head_dim // 2]], -1)
        q, k = q * cos + turn(q) * sin, k * cos + turn(k) * sin
        v = (spike_round(v / s.v_step).clamp(-LIMIT, LIMIT) * s.v_step).to(k.dtype if k.dtype == torch.float32 else torch.float32)
        if cache is not None:
            k, v = cache.update(k, v, self.layer)
        r = c.num_attention_heads // c.num_key_value_heads
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1).float()
        o = self.quiet(q, k, v, seen, first_key) if c.silent_words else ((q @ k.transpose(-1, -2) / c.head_dim**0.5).float().masked_fill(~seen, -math.inf).softmax(-1) @ v)
        o = spike_round(o / s.o_step).clamp(-LIMIT, LIMIT) * s.o_step
        if net.stats is not None:
            net.note(self.layer, att_out=count_spikes(spike_round(o / s.o_step)).float().mean().item())
        return F.linear(o.to(x.dtype).transpose(1, 2).reshape(B, T, -1), self.o_proj.dense(x.dtype))

    def quiet(self, q, k, v, seen, first_key):
        """Words far behind the leading word stop listening and do not send V; their share is replaced by the mean of V."""
        c = self.c
        a = 6 * c.silent_fineness**2 * c.head_dim
        sq, sk = torch.sqrt(a / self.k_norm.weight.float().pow(2).sum()), torch.sqrt(a / self.q_norm.weight.float().pow(2).sum())
        n, K = spike_round(q.float() / sq), (spike_round(k.float() / sk) * sk).transpose(-1, -2) / c.head_dim**0.5
        A = ((n * sq) @ K).masked_fill(~seen, -math.inf).softmax(-1)
        e = ((without_last(n, c.silent_early) * sq) @ K).masked_fill(~seen, -math.inf)
        keep = (e >= e.amax(-1, keepdim=True) - c.silent_window - 2 * c.silent_fineness * 2**c.silent_early / 2**0.5) & seen
        keep = (keep & (A >= A.amax(-1, keepdim=True) * math.exp(-c.silent_window))) | (first_key & seen)
        P = A * keep
        rest = 1 - P.sum(-1, keepdim=True)
        g = (seen & ~first_key).float()
        count = g.sum(-1, keepdim=True)
        return P @ v + torch.where(count > 0, rest, torch.zeros_like(rest)) * ((g / count.clamp(min=1)) @ v)


class SpikingMLP(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        H, M, g = c.hidden_size, c.intermediate_size, c.weight_group
        self.c, self.layer = c, layer
        self.gate_proj, self.up_proj, self.down_proj = SpikingWeight(M, H, g), SpikingWeight(M, H, g), SpikingWeight(M, H, g)  # down: one row per neuron

    def forward(self, x, s, first, net):
        G, U, D = (p.dense(torch.float32) for p in (self.gate_proj, self.up_proj, self.down_proj))
        x = x.float()
        n = spike_round(x / s.mlp_in)
        full = torch.where(first, x, n * s.mlp_in)
        if net.spike_loop:
            g, u = net.loop(x, s.mlp_in, G, first), net.loop(x, s.mlp_in, U, first)
        elif self.c.early_leaving:
            g, u = self.listen(n, s, G, U)
            g, u = torch.where(first, F.linear(full, G), g), torch.where(first, F.linear(full, U), u)
        else:
            g, u = F.linear(full, G), F.linear(full, U)
        k = F.silu(g)
        y = k * u
        is_open = (k.abs() * s.impact >= s.threshold) | first                      # neurons with a small expected effect stay silent
        m = spike_round(y * is_open / s.mlp_out).clamp(-LIMIT, LIMIT)
        out = torch.where(first, y, m * s.mlp_out) @ D
        rest = s.rest_bias + (full @ s.rest_read - s.rest_center) @ s.rest_write      # resting current of the silent neurons
        if net.stats is not None:
            w = (~first).float()
            f = lambda z: float((z.float() * w).sum() / w.sum().clamp(min=1) / z.shape[-1])
            net.note(self.layer, open_neurons=f(is_open), mlp_in=f(count_spikes(n)), mlp_out=f(count_spikes(m)))
        return out + torch.where(first, torch.zeros_like(rest), rest)

    def listen(self, n, s, G, U):
        """Early, strong spikes tell a neuron how close it is to its firing point; far neurons skip up to K late spikes."""
        K = self.c.listening_window
        part = [without_last(n, b) * s.mlp_in for b in range(K + 1)]
        last = lambda h: torch.log2(s.tolerance / h.clamp(min=1e-12)).floor().clamp(0, K).long()

        def gather(W, skip, start):
            r = start
            for b in range(K):
                if (skip == b).any():
                    r = torch.where(skip == b, F.linear(part[b], W), r)
            return r

        g0 = F.linear(part[K], G)
        g = gather(G, last(s.impact * (torch.sigmoid(g0) + 0.1) * s.gate_noise), g0)
        u = gather(U, last(F.silu(g).abs() * s.column * s.up_noise), F.linear(part[K], U))
        return g, u


class Layer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.self_attn, self.mlp, self.snn = Attention(c, i), SpikingMLP(c, i), SpikeSettings(c)
        self.input_layernorm, self.post_attention_layernorm = Norm(c.hidden_size, c.rms_norm_eps), Norm(c.hidden_size, c.rms_norm_eps)

    def forward(self, h, first, rope, seen, first_key, cache, net):
        first, rope, seen, first_key = first.to(h.device), tuple(r.to(h.device) for r in rope), seen.to(h.device), first_key.to(h.device)
        net.first = first
        h = h + self.self_attn(self.input_layernorm(h), self.snn, rope, seen, first_key, cache, net)
        return h + self.mlp(self.post_attention_layernorm(h), self.snn, first, net).to(h.dtype)


class Body(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([Layer(c, i) for i in range(c.num_hidden_layers)])
        self.norm = Norm(c.hidden_size, c.rms_norm_eps)


class BilgeSnnForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = BilgeSnnConfig
    base_model_prefix = "model"
    _no_split_modules = ["Layer"]
    _keep_in_fp32_modules = ["snn", "scale"]
    _keep_in_fp32_modules_strict = ["snn", "scale"]
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _supports_cache_class = True
    _skip_keys_device_placement = ["past_key_values", "cache"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Body(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.spike_loop, self.stats = False, None
        self.post_init()

    def _init_weights(self, module):
        pass

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def record_spikes(self, on=True):
        """After this, `model.stats[layer]` holds the share of open neurons and the spikes per value of the last forward pass."""
        self.stats = {} if on else None

    # ---- forward ------------------------------------------------------------------------------------------------------------
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, use_cache=None, labels=None, logits_to_keep=0, cache=None, **kwargs):
        c, (B, T) = self.config, input_ids.shape
        use_cache = c.use_cache if use_cache is None else use_cache
        cache = cache if cache is not None else past_key_values
        cache = (cache if cache is not None else DynamicCache()) if use_cache else None
        past = cache.get_seq_length() if cache is not None else 0
        h = self.model.embed_tokens(input_ids)
        real = torch.ones(B, past + T, dtype=torch.bool, device=h.device) if attention_mask is None or attention_mask.dim() != 2 else attention_mask[:, -(past + T):].bool().to(h.device)
        order = real.long().cumsum(-1)
        first_key = real & (order == 1)
        pos = (order - 1).clamp(min=0)[:, past:]
        first = (first_key | ~real)[:, past:, None]                                   # the start token (and padding) is computed without spikes
        freq = 1.0 / c.rope_theta ** (torch.arange(0, c.head_dim, 2, device=h.device).float() / c.head_dim)
        angle = pos[:, None, :, None].float() * freq
        angle = torch.cat([angle, angle], -1)
        rope = (angle.cos().to(h.dtype), angle.sin().to(h.dtype))
        S = past + T
        causal = torch.ones(T, S, dtype=torch.bool, device=h.device).tril(past)
        seen = causal[None, None] & real[:, None, None, :]
        seen = seen | (~real[:, None, past:, None] & torch.eye(S, dtype=torch.bool, device=h.device)[past:][None, None])      # padding only sees itself
        run = Run(self.spike_loop, self.stats)
        for layer in self.model.layers:
            h = layer(h, first, rope, seen, first_key[:, None, None, :], cache, run)
        h = self.model.norm(h.to(self.model.norm.weight.device))
        if isinstance(logits_to_keep, int):
            h = h[:, -logits_to_keep:] if logits_to_keep else h
        else:
            h = h[:, logits_to_keep]
        logits = self.lm_head(h.to(self.lm_head.weight.device)).float()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1).to(logits.device)) if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=logits, **{CACHE: cache})

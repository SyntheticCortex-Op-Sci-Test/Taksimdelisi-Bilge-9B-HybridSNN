"""Bilge weights running as a full spiking neural network (SNN). Idea of the wave scheme: Baran Akyol.

While the model runs, two changing signals are never multiplied with each other. What is left is adding, shifting by powers of two,
comparing, and reading fixed tables:
    weights          8 bits, read by +1 / -1 spikes that arrive over time (strong signals first)
    normalization    one neuron finds the size of the signal; the firing threshold moves instead of dividing
    Q and K          each pair of numbers is a wave: a rotating neuron finds its phase; the amplitude is kept as a log2
    word order       a constant added to the phase
    Q.K              phases are subtracted, log2 amplitudes added, the cosine is read from a table
    far words        dropped after the 16 strongest frequencies when they trail too far behind
    softmax          the strongest word fires first; a word that trails by ln 2 points fires one halving later
    SiLU gate        a two-way race against a neuron with charge 0; gate x signal is an addition of log2 values
    first token      fixed values, computed once
On an ordinary computer or GPU the result of these steps is computed directly with matrix products; the numbers are the same.
`spike_loop=True` reads every weight matrix with the real spike-by-spike loop and finds the phases with the rotating neurons.
"""
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_bilge_full_snn import BilgeFullSnnConfig

LN2, SHIFT = math.log(2), 0.6180339887 * 2.0**-10                 # SHIFT: a small constant current, so that no value lies exactly halfway between two steps
CACHE = "cache" if "cache" in CausalLMOutputWithPast.__dataclass_fields__ else "past_key_values"      # newer transformers versions renamed the cache


def spikes(x):
    """The whole number a spike train adds up to."""
    return torch.floor((x + SHIFT).abs() + 0.5) * torch.sign(x + SHIFT)


def count_spikes(n):
    a = n.abs().long()
    x, c = (3 * a) ^ a, torch.zeros_like(a)
    for i in range(24):
        c += (x >> i) & 1
    return c.float()


def fire(x, B):
    """The real time loop of the sending neurons: V(0) = x / 2^B; |V| >= 2/3 -> spike s = sign(V); V <- 2 (V - s). The last step uses the threshold 1/2."""
    V = (x + SHIFT) * 2.0**-B
    for b in range(B, -1, -1):
        th = 2 / 3 if b else 0.5
        s = (V >= th).to(V.dtype) - (V <= -th).to(V.dtype)
        V = 2 * (V - s)
        yield b, s


def steps_needed(x):
    return max(1, math.ceil(math.log2(max(1.0, float((x + SHIFT).abs().max())))))


def log_size(x, steps):
    """The energy neuron: log2 of the root mean square, read from fixed thresholds."""
    return (steps / 2 * x.double().pow(2).mean(-1, keepdim=True).clamp(min=1e-18).log2()).round().float() / steps


class Run:
    """What the layers share during one call."""

    def __init__(self, spike_loop, stats, dtype):
        self.spike_loop, self.stats, self.dtype = spike_loop, stats, dtype

    def open(self, proj):
        """The 8-bit weights of a matrix as plain numbers for this device."""
        return proj.dense(torch.float32 if self.spike_loop else self.dtype)

    def read(self, W, x, step=None, shift=1.0):
        """Reads an opened weight matrix. x: the signal, or whole numbers of spikes when step is given. shift: a power of two that keeps 16-bit numbers in range."""
        if step is not None and self.spike_loop:
            U = 0
            for b, s in fire(x - SHIFT, steps_needed(x)):
                U = U + 2.0**b * F.linear(s * step, W)
            return U
        x = x if step is None else x * step
        return F.linear((x / shift).to(W.dtype), W).float() * shift

    def note(self, layer, **values):
        if self.stats is not None:
            self.stats.setdefault(layer, {}).update({k: float(v) for k, v in values.items()})


class SpikingWeight(nn.Module):
    """An 8-bit weight matrix with one scale per group of 64 weights."""

    def __init__(self, rows, cols, group, by_sender=False):
        super().__init__()
        self.group, self.by_sender, self.open = group, by_sender, None      # by_sender: one row per sending neuron, so a silent neuron's row is never needed
        self.register_buffer("weight", torch.zeros(rows, cols, dtype=torch.int8))
        self.register_buffer("scale", torch.zeros(rows, cols // group, dtype=torch.float32))

    def rows(self, i):
        w = self.weight[i]
        return (w.view(*w.shape[:-1], -1, self.group).float() * self.scale[i].float()[..., None]).view(w.shape)

    def dense(self, dtype):
        if self.open is not None:
            return self.open.to(dtype)
        w = self.rows(slice(None)).to(dtype)
        return w.T if self.by_sender else w


class Settings(nn.Module):
    """Spike steps, thresholds and constants. All of them were computed without training and without outside text. Always kept in 32 bits."""

    def __init__(self, **shapes):
        super().__init__()
        for name, shape in shapes.items():
            self.register_buffer(name, torch.zeros(shape, dtype=torch.float32))


class Attention(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        H, d, g, q, k = c.hidden_size, c.head_dim, c.weight_group, c.num_attention_heads, c.num_key_value_heads
        self.c, self.layer = c, layer
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = SpikingWeight(q * d, H, g), SpikingWeight(k * d, H, g), SpikingWeight(k * d, H, g), SpikingWeight(H, q * d, g)

    def wave(self, z, log2_size, place, rotate):
        """A pair of numbers becomes a phase and a log2 amplitude. The neuron pair is rotated step by step; every step sends one spike, the direction of
        the turn. Without `rotate` the same angle and length are computed directly, which is faster."""
        c, m = self.c, self.c.head_dim // 2
        a, b = z[..., :m], z[..., m:]
        phase, size = self.turn(a, b) if rotate else (torch.atan2(b, a), torch.hypot(a, b))
        size = size.clamp(min=1e-30).log2() - log2_size
        phase = (phase * c.phase_steps / (2 * math.pi) + place).round() % c.phase_steps
        return phase, torch.where(size < -1, torch.full_like(size, -99.0), (size * c.amplitude_steps).round() / c.amplitude_steps)

    def turn(self, a, b):
        back = a < 0
        a, b, phase = torch.where(back, -a, a), torch.where(back, -b, b), torch.where(back, math.pi, 0.0)
        n = self.c.rotation_steps
        for i in range(n):
            s = torch.where(b >= 0, 1.0, -1.0)
            a, b = a + s * b * 2.0**-i, b - s * a * 2.0**-i
            phase = phase + s * math.atan(2.0**-i)
        return phase, a / math.prod(math.sqrt(1 + 4.0**-i) for i in range(n + 1))

    def table(self, phase, size):
        """Amplitude x cosine and amplitude x sine, as read from the fixed tables."""
        A, t = torch.where(size < -50, torch.zeros_like(size), 2.0**size), phase * 2 * math.pi / self.c.phase_steps
        return torch.cat([A * t.cos(), A * t.sin()], -1)

    def forward(self, h, s, place, seen, first, first_key, cache, net):
        c, (B, T, _) = self.c, h.shape
        heads = lambda y, n: y.view(B, T, n, c.head_dim).transpose(1, 2)
        n = spikes(h * s.att_scale * 2.0 ** -log_size(h, c.norm_steps))
        q = heads(net.read(net.open(self.q_proj), n, s.att_step), c.num_attention_heads)
        k, v = (heads(net.read(net.open(p), n, s.att_step), c.num_key_value_heads) for p in (self.k_proj, self.v_proj))
        phase, size = self.wave(q * s.q_weight, log_size(q, c.qk_norm_steps) + s.q_log, place, net.spike_loop)
        q = self.table(phase, size)
        k = self.table(*self.wave(k * s.k_weight, log_size(k, c.qk_norm_steps) + s.k_log, place, net.spike_loop))
        v = spikes(v / s.v_step) * s.v_step
        w = first[:, None, :, None]
        k, v = torch.where(w, s.first_key, k), torch.where(w, s.first_value, v)                # the first token is a fixed wave
        if cache is not None:
            k, v = cache.update(k, v, self.layer)
        r = c.num_attention_heads // c.num_key_value_heads
        kT, v = k.repeat_interleave(r, 1).transpose(-1, -2), v.repeat_interleave(r, 1)
        # first stage: only the strongest frequencies of Q are compared
        strong = torch.zeros_like(size).scatter_(-1, size.topk(c.strong_frequencies, -1).indices, 1.0)
        strong = torch.cat([strong, strong], -1)
        score = ((q * strong) @ kT).masked_fill(~seen, -math.inf)
        keep = ((score >= score.amax(-1, keepdim=True) - (c.silence_window + c.pruning_margin) / s.score_unit) | first_key) & seen
        # second stage: the other frequencies, only for the words that are left
        score = (score + (q * (1 - strong)) @ kT).masked_fill(~keep, -math.inf)
        behind = (score.amax(-1, keepdim=True) - score) * s.score_unit
        share = torch.where(behind < c.silence_window, 2.0 ** (-(behind * c.delay_steps / LN2).round() / c.delay_steps), torch.zeros_like(behind))      # delay -> share
        total = 2.0 ** ((share.sum(-1, keepdim=True).log2() * c.share_steps).round() / c.share_steps)
        o = spikes((share @ v) / (total * s.o_step))                                                 # the total moves the threshold, nothing is divided
        if net.stats is not None:
            net.note(self.layer, attention_in=count_spikes(n).mean(), attention_out=count_spikes(o).mean(), words_read_to_the_end=(keep.sum() / (seen.sum() * keep.shape[1])))
        flat = lambda y: y.transpose(1, 2).reshape(B, T, -1)
        return net.read(net.open(self.o_proj), flat(o), flat(s.o_step.expand_as(o)), 64.0)


class SpikingMLP(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        H, M, g = c.hidden_size, c.intermediate_size, c.weight_group
        self.c, self.layer = c, layer
        self.gate_proj, self.up_proj, self.down_proj = SpikingWeight(M, H, g), SpikingWeight(M, H, g), SpikingWeight(M, H, g, by_sender=True)

    def delay(self, g):
        """A two-way race against a neuron with charge 0: how much later the gate fires."""
        r = self.c.gate_steps
        t = (g.abs() * r / LN2 + 0.5).floor()
        both = (r * (1 + 2.0 ** (-t / r)).log2()).round()
        return torch.where(g >= 0, both, t + both)

    def forward(self, h, s, net):
        r, K = self.c.gate_steps, self.c.listening_window
        G, U = net.open(self.gate_proj), net.open(self.up_proj)
        charge = h * s.mlp_scale * 2.0 ** -log_size(h, self.c.norm_steps)
        n = spikes(charge)
        early = self.c.early_leaving and not net.spike_loop
        if early:                                                                            # what has arrived before the last b steps
            part, got = {}, torch.zeros_like(charge)
            for b, d in fire(charge, max(K, steps_needed(charge))):
                got = got + d * 2.0**b
                if b <= K:
                    part[b] = got * s.mlp_step
            late = [part[b] - part[b + 1] for b in range(K)]
            g = net.read(G, part[K])
            skip = (s.gate_limit / (2.0 ** (-self.delay(g) / r) + 0.1)).log2().floor().clamp(0, K)      # neurons far from their firing point skip late spikes
            for b in range(K - 1, -1, -1):
                g = g + net.read(G, late[b]) * (skip <= b)
        else:
            g = net.read(G, n, s.mlp_step)
        d = self.delay(g)
        gate = (g.abs().clamp(min=1e-30).log2() * r).round() / r - d / r                      # log2 |SiLU(g)|
        is_open = (2.0**gate * s.impact >= s.threshold) & (d <= 30 * r)                       # neurons with a small expected effect stay silent
        if early:
            skip = (s.up_limit / (2.0**gate).clamp(min=1e-20)).log2().floor().clamp(0, K)
            u = net.read(U, part[K])
            for b in range(K - 1, -1, -1):
                u = u + net.read(U, late[b]) * (skip <= b)
        else:
            u = net.read(U, n, s.mlp_step)
        y = 2.0 ** (gate + (u.abs().clamp(min=1e-30).log2() * r).round() / r)                  # gate x signal: log2 values are added
        m = spikes(torch.where((g > 0) == (u > 0), y, -y) * is_open / s.out_step) * is_open
        rest = spikes((n * s.mlp_step @ s.rest_read - s.rest_center) / s.rest_step) * s.rest_step      # resting current of the silent neurons
        if net.stats is not None:
            net.note(self.layer, open_neurons=is_open.float().mean(), mlp_in=count_spikes(n).mean(), mlp_out=count_spikes(m).mean())
        return net.read(net.open(self.down_proj), m, s.out_step, 64.0) + rest @ s.rest_write + s.rest_bias


class Layer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        H, M, R, q, k, d = c.hidden_size, c.intermediate_size, c.rest_rank, c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.self_attn, self.mlp = Attention(c, i), SpikingMLP(c, i)
        self.snn = Settings(att_scale=(H,), att_step=(H,), mlp_scale=(H,), mlp_step=(H,), q_weight=(d,), k_weight=(d,), q_log=(1,), k_log=(1,), score_unit=(1,), v_step=(k, 1, d), o_step=(q, 1, d),
                            first_key=(k, 1, d), first_value=(k, 1, d), impact=(M,), threshold=(1,), out_step=(M,), gate_limit=(M,), up_limit=(M,),
                            rest_read=(H, R), rest_center=(R,), rest_step=(R,), rest_write=(R, H), rest_bias=(H,))

    def forward(self, h, place, seen, first, first_key, cache, net):
        place, seen, first, first_key = (x.to(h.device) for x in (place, seen, first, first_key))
        h = h + self.self_attn(h, self.snn, place, seen, first, first_key, cache, net)
        return h + self.mlp(h, self.snn, net)


class WordTable(SpikingWeight):
    def forward(self, ids):
        return self.rows(ids)


class WordScores(nn.Module):
    """The output layer: spikes read an 8-bit table. Scores are added up in 32 bits, otherwise close words would come out equal."""

    def __init__(self, c):
        super().__init__()
        self.c, self.open = c, None
        self.snn = Settings(scale_in=(c.hidden_size,), step=(c.hidden_size,), first_out=(c.hidden_size,))
        if not c.tie_word_embeddings:
            self.table = SpikingWeight(c.vocab_size, c.hidden_size, c.weight_group)

    def forward(self, h, first, table, net):
        s = self.snn
        h = torch.where(first[..., None], s.first_out, h)
        n = spikes(h * s.scale_in * 2.0 ** -log_size(h, self.c.output_norm_steps))
        net.note("output", spikes_in=count_spikes(n).mean() if net.stats is not None else 0)
        out = []
        for i in range(0, self.c.vocab_size, 16384):
            W = (table.rows(slice(i, i + 16384)) if self.open is None else self.open[i : i + 16384]).to(h.device)
            if net.spike_loop:
                U = 0
                for b, d in fire(n - SHIFT, steps_needed(n)):
                    U = U + 2.0**b * F.linear(d * s.step, W)
                out.append(U)
            else:
                out.append(F.linear(n * s.step, W))
        return torch.cat(out, -1)


class Body(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = WordTable(c.vocab_size, c.hidden_size, c.weight_group)
        self.layers = nn.ModuleList([Layer(c, i) for i in range(c.num_hidden_layers)])


class BilgeFullSnnForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = BilgeFullSnnConfig
    base_model_prefix = "model"
    _no_split_modules = ["Layer", "WordScores"]
    _keep_in_fp32_modules = ["snn", "scale"]
    _keep_in_fp32_modules_strict = ["snn", "scale"]
    _supports_cache_class = True
    _skip_keys_device_placement = ["past_key_values", "cache"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Body(config)
        self.word_scores = WordScores(config)
        self.spike_loop, self.stats = False, None
        self.post_init()

    def _init_weights(self, module):
        pass

    @property
    def device(self):                                                  # all numbers are fixed buffers, there are no trainable parameters to ask
        return self.model.embed_tokens.weight.device

    @property
    def dtype(self):
        return self.working_type(self.device)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return None

    def tie_weights(self, *args, **kwargs):
        pass

    def record_spikes(self, on=True):
        """After this, `model.stats[layer]` holds the share of open neurons, spikes per value and the share of words read to the end."""
        self.stats = {} if on else None

    def unpack(self):
        """Swaps the 8-bit layer weights for 16-bit copies of the same numbers, for faster writing. Uses about 19 GB instead of 10 GB. To go back, load the model again."""
        for layer in self.model.layers:
            for w in layer.modules():
                if isinstance(w, SpikingWeight) and w.open is None:
                    w.open = w.dense(self.working_type(w.weight.device)).contiguous()
                    w.weight, w.scale = w.weight.new_empty(0), w.scale.new_empty(0)
        out = self.word_scores
        out.open = (self.model.embed_tokens if self.config.tie_word_embeddings else out.table).rows(slice(None)).to(out.snn.step.device)
        return self

    @staticmethod
    def working_type(device):
        return torch.float32 if device.type == "cpu" else torch.float16

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, use_cache=None, labels=None, logits_to_keep=0, cache=None, **kwargs):
        c, (B, T) = self.config, input_ids.shape
        use_cache = c.use_cache if use_cache is None else use_cache
        cache = cache if cache is not None else past_key_values
        cache = (cache if cache is not None else DynamicCache()) if use_cache else None
        past = cache.get_seq_length() if cache is not None else 0
        h = self.model.embed_tokens(input_ids.to(self.model.embed_tokens.weight.device)).float()
        ids, S = input_ids.to(h.device), past + T
        real = torch.ones(B, S, dtype=torch.bool, device=h.device) if attention_mask is None or attention_mask.dim() != 2 else attention_mask[:, -S:].bool().to(h.device)
        order = real.long().cumsum(-1)
        first_key = real & (order == 1)
        first = first_key[:, past:]
        if (first & (ids != c.bos_token_id)).any():
            warnings.warn("This model expects every text to start with tokenizer.bos_token. Without it the first word is replaced by the start token.")
        pos = (order - 1).clamp(min=0)[:, past:]
        rate = 1.0 / c.rope_theta ** (torch.arange(0, c.head_dim, 2, device=h.device).double() / c.head_dim)
        place = ((pos[:, None, :, None].double() * rate / (2 * math.pi)) % 1.0 * c.phase_steps).float()      # word order: a constant added to the phase
        seen = torch.ones(T, S, dtype=torch.bool, device=h.device).tril(past)[None, None] & real[:, None, None, :]
        seen = seen | (~real[:, None, past:, None] & torch.eye(S, dtype=torch.bool, device=h.device)[past:][None, None])      # padding only sees itself
        net = Run(self.spike_loop, self.stats, self.working_type(h.device))
        for layer in self.model.layers:
            h = layer(h, place, seen, first, first_key[:, None, None, :], cache, net)
        if isinstance(logits_to_keep, int):
            pick = lambda x: x[:, -logits_to_keep:] if logits_to_keep else x
        else:
            pick = lambda x: x[:, logits_to_keep.to(x.device)]
        out = self.word_scores
        h = pick(h).to(out.snn.step.device)
        table = self.model.embed_tokens if c.tie_word_embeddings else out.table
        logits = out(h, pick(first).to(h.device), table, net)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1).to(logits.device)) if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=logits, **{CACHE: cache})

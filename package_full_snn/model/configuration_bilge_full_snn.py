from transformers import PretrainedConfig


class BilgeFullSnnConfig(PretrainedConfig):
    """Bilge weights running as a full spiking neural network."""

    model_type = "bilge_full_snn"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, vocab_size=144000, hidden_size=4096, intermediate_size=14336, num_hidden_layers=36, num_attention_heads=32,
                 num_key_value_heads=8, head_dim=128, rope_theta=1000000.0, max_position_embeddings=40960, tie_word_embeddings=False,
                 weight_group=64, rest_rank=64, phase_steps=4096, amplitude_steps=128, rotation_steps=13, norm_steps=256, qk_norm_steps=512,
                 output_norm_steps=256, delay_steps=4, share_steps=128, gate_steps=32, silence_window=8.0, strong_frequencies=16,
                 pruning_margin=2.0, listening_window=5, early_leaving=True, use_cache=True, **kwargs):
        self.vocab_size, self.hidden_size, self.intermediate_size, self.num_hidden_layers = vocab_size, hidden_size, intermediate_size, num_hidden_layers
        self.num_attention_heads, self.num_key_value_heads, self.head_dim = num_attention_heads, num_key_value_heads, head_dim
        self.rope_theta, self.max_position_embeddings, self.use_cache = rope_theta, max_position_embeddings, use_cache
        self.weight_group, self.rest_rank = weight_group, rest_rank                  # one 8-bit scale per 64 weights; resting current from 64 coordinates
        self.phase_steps, self.amplitude_steps, self.rotation_steps = phase_steps, amplitude_steps, rotation_steps      # clock of the phase, steps per doubling of the amplitude, rotations that find the phase
        self.norm_steps, self.qk_norm_steps, self.output_norm_steps = norm_steps, qk_norm_steps, output_norm_steps      # how finely the signal size (log2) is read
        self.delay_steps, self.share_steps = delay_steps, share_steps                # delays per halving of a word's share; steps of the total share
        self.gate_steps = gate_steps                                                 # delays per halving in the gate
        self.silence_window, self.strong_frequencies, self.pruning_margin = silence_window, strong_frequencies, pruning_margin      # words this far behind stay silent; decided on the strongest frequencies first
        self.listening_window, self.early_leaving = listening_window, early_leaving  # far neurons skip up to this many late spikes
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

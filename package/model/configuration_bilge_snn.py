from transformers import PretrainedConfig


class BilgeSnnConfig(PretrainedConfig):
    """Bilge weights running as a hybrid spiking neural network."""

    model_type = "bilge_snn"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, vocab_size=144000, hidden_size=4096, intermediate_size=14336, num_hidden_layers=36, num_attention_heads=32,
                 num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, rope_theta=1000000.0, max_position_embeddings=40960,
                 tie_word_embeddings=False, weight_group=64, rest_rank=64, listening_window=5, early_leaving=True, silent_words=False,
                 silent_window=5.0, silent_early=3, silent_fineness=0.1, use_cache=True, **kwargs):
        self.vocab_size, self.hidden_size, self.intermediate_size, self.num_hidden_layers = vocab_size, hidden_size, intermediate_size, num_hidden_layers
        self.num_attention_heads, self.num_key_value_heads, self.head_dim = num_attention_heads, num_key_value_heads, head_dim
        self.rms_norm_eps, self.rope_theta, self.max_position_embeddings, self.use_cache = rms_norm_eps, rope_theta, max_position_embeddings, use_cache
        self.weight_group, self.rest_rank = weight_group, rest_rank            # 8-bit scale per 64 weights; resting current from 64 coordinates
        self.listening_window, self.early_leaving = listening_window, early_leaving      # far neurons skip up to this many late spikes
        self.silent_words, self.silent_window, self.silent_early, self.silent_fineness = silent_words, silent_window, silent_early, silent_fineness
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

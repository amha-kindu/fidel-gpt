import copy

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F

from config import *
from probes import register, FLOOR
from lora import LoRAdapter
from cache import SlidingKVCache
from parametrization import Parametrization


class EmbeddingModule(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.mult: float = getattr(config, "embed_mult", 1.0)

    # Input shape: x -> (N_BATCHES, SEQ_LEN)
    # Output shape: (N_BATCHES, SEQ_LEN, EMBED_DIM)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        return self.dropout(x if self.mult == 1.0 else x * self.mult)


class RoPeModule(nn.Module):
    def __init__(self, dim: torch.Tensor):
        super().__init__()
        assert dim % 2 == 0, "RoPE requires an even head dimension"

        # (DIM // 2,)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, offset: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positions = torch.arange(offset, offset + seq_len, device=device, dtype=self.inv_freq.dtype)

        # (SEQ_LEN, DIM // 2)
        phase_angles = torch.outer(positions, self.inv_freq)
        return phase_angles


class MultiHeadAttentionModule(nn.Module):
    def __init__(self, config: ModelConfig):
        assert config.attn_dim % config.heads == 0, "ATTN_DIM is not divisible by heads"

        super().__init__()
        self.heads = config.heads
        self.attn_dim: int = config.attn_dim
        self.d_head: int = config.attn_dim // config.heads

        self.dropout_p: float = config.dropout
        parametrization = Parametrization.from_config(config)
        # None is SDPA's 1/sqrt(d_head); muP with a base head dim overrides it.
        self.scale: float | None = parametrization.attention_scale()
        # Depth scaling's block-output multiplier
        self.branch_mult: float = parametrization.branch_multiplier()
        self.Wqkv: nn.Linear = nn.Linear(config.embed_dim, 3*config.attn_dim, bias=False)
        self.Wo: nn.Linear = nn.Linear(config.attn_dim, config.embed_dim, bias=False)
        # QK-norm: per-head RMSNorm on query and key, so the logits' scale is set by
        # q_norm/k_norm's gains rather than by norm1's gain and Wqkv's size.
        self.q_norm: nn.RMSNorm | None = nn.RMSNorm(self.d_head) if config.qk_norm else None
        self.k_norm: nn.RMSNorm | None = nn.RMSNorm(self.d_head) if config.qk_norm else None

    # Input shape: x(y) -> (N_BATCHES, HEADS, SEQ_LEN, HEAD_DIM); cos/sin -> (SEQ_LEN, HEAD_DIM // 2)
    # Output shape: (N_BATCHES, HEADS, SEQ_LEN, HEAD_DIM)
    def _apply_rotary(self, x: torch.Tensor, y: torch.Tensor, cos_phase: torch.Tensor, sin_phase: torch.Tensor):        
        # (1, 1, SEQ_LEN, HEAD_DIM // 2)
        cos = cos_phase.to(x.dtype).view(1, 1, x.shape[2], -1)
        sin = sin_phase.to(x.dtype).view(1, 1, x.shape[2], -1)

        # (N_BATCHES, HEADS, SEQ_LEN, HEADS, HEAD_DIM) -> 2x tuple[(N_BATCHES, HEADS, SEQ_LEN, HEAD_DIM // 2)]
        x1, x2 = x.chunk(2, dim=-1)
        y1, y2 = y.chunk(2, dim=-1)

        return torch.cat(
            [
                x1 * cos - x2 * sin,
                x2 * cos + x1 * sin,
                y1 * cos - y2 * sin,
                y2 * cos + y1 * sin,
            ],
            dim=-1,
        ).chunk(2, dim=-1)

    # Input shape: x -> (N_BATCHES, SEQ_LEN, EMBED_DIM), attn_mask -> (SEQ_LEN, SEQ_LEN)
    # Output shape: (N_BATCHES, SEQ_LEN, EMBED_DIM)
    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
        use_cache: bool = False,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cos_sin_phases: tuple[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # (N_BATCHES, SEQ_LEN, EMBED_DIM) @ (EMBED_DIM, 3 * ATTN_DIM) --> (N_BATCHES, SEQ_LEN, 3 * ATTN_DIM)
        qkv: torch.Tensor = self.Wqkv(x)
        
        # (N_BATCHES, SEQ_LEN, ATTN_DIM)
        query: torch.Tensor = qkv[..., :self.attn_dim]
        key: torch.Tensor = qkv[..., self.attn_dim: 2*self.attn_dim]
        value: torch.Tensor = qkv[..., 2*self.attn_dim:]

        # (N_BATCHES, SEQ_LEN, ATTN_DIM) --> (N_BATCHES, SEQ_LEN, HEADS, d_head) --> (N_BATCHES, HEADS, SEQ_LEN, d_head)
        query = query.view(query.shape[0], query.shape[1], self.heads, -1).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.heads, -1).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.heads, -1).transpose(1, 2)

        if self.q_norm is not None:
            query, key = self.q_norm(query), self.k_norm(key)

        if cos_sin_phases is not None:
            query, key = self._apply_rotary(query, key, cos_sin_phases[0], cos_sin_phases[1])        

        # Cache accumulates past tokens; the model only returns the new KV pairs.
        # Concatenation of past+new is the cache's responsibility. Keys are cached
        # already rotated (rotation only depends on each token's own absolute
        # position), so SlidingKVCache's non-chronological ring-buffer order
        # doesn't affect correctness.
        new_kv = (key, value) if use_cache else None
        if use_cache and kv_cache is not None:
            key_past, value_past = kv_cache
            key = torch.cat([key_past, key], dim=2)
            value = torch.cat([value_past, value], dim=2)

        # attn_mask/is_causal are resolved once per forward pass by GPTmodel._decode
        # (identical for every block), instead of rebuilding a float bias here on
        # every one of the n_decoders calls. SDPA accepts a boolean attn_mask directly.
        output = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal,
            scale=self.scale,
        )

        # (N_BATCHES, HEADS, SEQ_LEN, d_head) -> (N_BATCHES, SEQ_LEN, HEADS, d_head)
        output = output.transpose(1, 2)

        # (N_BATCHES, SEQ_LEN, HEADS, d_head) -> (N_BATCHES, SEQ_LEN, ATTN_DIM)
        output = output.contiguous().view(*x.shape[:-1], -1)

        # (N_BATCHES, SEQ_LEN, ATTN_DIM) @ (ATTN_DIM, EMBED_DIM) -> (N_BATCHES, SEQ_LEN, EMBED_DIM)
        output = self.Wo(output)
        return (output if self.branch_mult == 1.0 else output * self.branch_mult), new_kv
    

class GatedFeedForwardModule(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.Wug = nn.Linear(config.embed_dim, 2 * config.ff_dim)
        self.Wd = nn.Linear(config.ff_dim, config.embed_dim)
        # Depth scaling's block-output multiplier, as in MultiHeadAttentionModule.
        self.branch_mult: float = Parametrization.from_config(config).branch_multiplier()

    # Input shape: x -> (N_BATCHES, SEQ_LEN, EMBED_DIM)
    # Output shape: (N_BATCHES, SEQ_LEN, EMBED_DIM)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, gate = self.Wug(x).chunk(2, dim=-1)

        output = self.Wd(
            self.dropout(
                F.silu(gate) * up
            )
        )
        return output if self.branch_mult == 1.0 else output * self.branch_mult

class DecoderModule(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.strategy = config.norm_strategy
        self.dropout = nn.Dropout(config.dropout)

        norm_cls = nn.RMSNorm if "-rms" in self.strategy else nn.LayerNorm
        self.norm1 = norm_cls(config.embed_dim)
        self.norm2 = norm_cls(config.embed_dim)

        if self.strategy == "deepnorm":
            self.alpha = (2 * config.n_decoders) ** 0.25
        else:
            self.alpha = 1.0

        self.feed_forward = GatedFeedForwardModule(config)
        self.attention = MultiHeadAttentionModule(config)

    # Input shape: x -> (N_BATCHES, SEQ_LEN, EMBED_DIM), attn_mask -> (SEQ_LEN, SEQ_LEN)
    # Output shape: (N_BATCHES, SEQ_LEN, EMBED_DIM)
    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
        use_cache: bool = False,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cos_sin_phases: tuple[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, SlidingKVCache | None]:
        if "post" in self.strategy:
            x_update, new_kv = self.attention(x, attn_mask, is_causal, use_cache, kv_cache, cos_sin_phases)
            x = self.norm1(x + self.dropout(x_update))
            x = self.norm2(x + self.dropout(self.feed_forward(x)))
        elif self.strategy == "deepnorm":
            x_update, new_kv = self.attention(x, attn_mask, is_causal, use_cache, kv_cache, cos_sin_phases)
            x = self.norm1(self.alpha * x + self.dropout(x_update))
            x = self.norm2(self.alpha * x + self.dropout(self.feed_forward(x)))
        else:
            x_update, new_kv = self.attention(self.norm1(x), attn_mask, is_causal, use_cache, kv_cache, cos_sin_phases)
            x = x + self.dropout(x_update)
            x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x, new_kv


class ProjectionModule(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.linear = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        # muP's output multiplier, base_embed_dim / embed_dim; 1 without muP.
        self.output_mult: float = Parametrization.from_config(config).output_multiplier()

    # Input shape: x -> (N_BATCHES, SEQ_LEN, EMBED_DIM)
    # Output shape: (N_BATCHES, SEQ_LEN, VOCAB_SIZE)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.linear(x)
        return logits if self.output_mult == 1.0 else logits * self.output_mult


class GPTmodel(nn.Module):
    def __init__(self, config: ModelConfig):
        assert config.norm_strategy in ModelConfig.NORM_STRATEGIES, \
            f"norm_strategy must be one of {ModelConfig.NORM_STRATEGIES}"

        super().__init__()
        self.config: ModelConfig = config
        
        self.embedding = EmbeddingModule(config)
        self.projection = ProjectionModule(config)
        self.rope = RoPeModule(config.attn_dim // config.heads)
        self.decoders = nn.ModuleList([DecoderModule(config) for _ in range(config.n_decoders)])
        self.norm_f = (nn.RMSNorm if "-rms" in config.norm_strategy else nn.LayerNorm)(config.embed_dim)
        self.activation_ckpt = False
        self._stream_sq: torch.Tensor | None = None

    def register_hooks(self, optimizer: torch.optim.Optimizer):
        pass

    def auxiliary_loss(self) -> torch.Tensor | None:
        stream_sq, self._stream_sq = self._stream_sq, None
        if stream_sq is None:
            return None
        return self.config.stream_penalty * stream_sq

    # Input shape: x -> (N_BATCHES, SEQ_LEN)
    # Output shape: (N_BATCHES, SEQ_LEN, EMBED_DIM)
    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x)

    # Input shape: x -> (N_BATCHES, SEQ_LEN, EMBED_DIM)
    # Output shape: (N_BATCHES, SEQ_LEN, VOCAB_SIZE)
    def _project(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)

    # Input/Output shape: (N_BATCHES, SEQ_LEN, EMBED_DIM)
    def _final_norm(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.config.norm_strategy in ("post-ln", "post-rms", "deepnorm") else self.norm_f(x)

    # Input shape: x -> (N_BATCHES, SEQ_LEN, EMBED_DIM), mask -> (SEQ_LEN, SEQ_LEN)
    # Output shape: (N_BATCHES, SEQ_LEN, EMBED_DIM)
    def _decode(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        use_cache: bool = False,
        kv_caches: list[SlidingKVCache] | None = None,
        phase_angles: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # During decode (single new token against full KV cache), Q is shorter than K.
        # The cache already enforces causal ordering, so no mask is needed.
        in_decode_phase = use_cache and kv_caches is not None and kv_caches[0].get() is not None
        attn_mask = mask if (mask is not None and not in_decode_phase) else None
        is_causal = (mask is None) and not in_decode_phase
        
        cos_sin_phases = phase_angles.cos().to(x.dtype), phase_angles.sin().to(x.dtype)

        # Taken outside any activation checkpoint, so recomputation never sees it.
        penalize = self.training and not use_cache and self.config.stream_penalty > 0
        stream_sq = []

        for i, decoder in enumerate(self.decoders):
            kv_cache = None if not use_cache else kv_caches[i].get()
            if self.training and self.activation_ckpt and not use_cache:
                x, new_kv = torch.utils.checkpoint.checkpoint(
                    decoder, x, attn_mask, is_causal, use_cache, kv_cache, cos_sin_phases,
                    use_reentrant=False,
                )
            else:
                x, new_kv = decoder(x, attn_mask, is_causal, use_cache, kv_cache, cos_sin_phases)
            if use_cache:
                kv_caches[i].append(new_kv[0], new_kv[1])
            if penalize:
                stream_sq.append(x.float().square().mean())
        if penalize:
            self._stream_sq = torch.stack(stream_sq).mean()
        return self._final_norm(x)

    # Input shape: x -> (N_BATCHES, SEQ_LEN), mask -> (SEQ_LEN, SEQ_LEN)
    # Output shape: (N_BATCHES, SEQ_LEN, VOCAB_SIZE)
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        use_cache: bool = False,
        kv_caches: list[SlidingKVCache] | None = None,
        position_offset: int = 0,
    ) -> torch.Tensor:
        x = self._embed(x)
        phase_angles = self.rope(x.shape[1], position_offset, x.device, x.dtype)
        x = self._decode(x, mask, use_cache, kv_caches, phase_angles)
        return self._project(x)
    

    @staticmethod
    def output_layers(model: nn.Module) -> list[nn.Linear]:
        """The layers that write each block's update into the residual stream -- what zero_out zeroes. Every
        block's attention.Wo and feed_forward.Wd where they exist; a subclass with other blocks overrides this."""
        layers = []
        for block in getattr(model, "decoders", []):
            for sublayer, name in ((getattr(block, "attention", None), "Wo"), (getattr(block, "feed_forward", None), "Wd")):
                layer = getattr(sublayer, name, None)
                if isinstance(layer, nn.Linear):
                    layers.append(layer)
        return layers

    @classmethod
    def build(
        cls,
        config: ModelConfig | ModelWithLoRAConfig,
        weights: dict | None = None,
    ):
        if cls is GPTmodel:
            model = cls(config)
        else:
            # Replay the standard constructor's RNG draws so a subclass gets the
            # standard init at the same seed.
            cpu_state = torch.get_rng_state()
            cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            model = cls(config)
            torch.set_rng_state(cpu_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
            GPTmodel(config)
        weights = weights or {}

        lora_weights = {k: v for k, v in weights.items() if isinstance(config, ModelWithLoRAConfig) and k in LoRAdapter.get_lora_param_names(config.lora_targets)}
        base_weights = {k: v for k, v in weights.items() if k not in lora_weights}

        if weights:
            model.load_state_dict(base_weights, strict=True)
        else:
            def init_weights(m):
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.normal_(m.weight, mean=0.0, std=config.embed_std)
                elif isinstance(m, (nn.LayerNorm, nn.RMSNorm)):
                    if m.weight is not None:
                        nn.init.ones_(m.weight)
                    if getattr(m, "bias", None) is not None:
                        nn.init.zeros_(m.bias)

            model.apply(init_weights)

            parametrization = Parametrization.from_config(config)
            if parametrization:
                # Hidden matrices and the head to their muP variances; identical to
                # the init above when embed_dim is the base width.
                parametrization.init_(model)

            if config.norm_strategy == "deepnorm":
                # DeepNorm's other half: shrink the residual branch at init so the alpha
                # up-weighting of the identity path in DecoderModule.forward isn't just
                # post-norm with extra steps. apply() dispatches on module type and can't
                # tell a branch projection from any other Linear, so this needs a second,
                # name-aware pass. Q/K are deliberately left unscaled.
                beta = (8 * config.n_decoders) ** -0.25
                for block in model.decoders:
                    nn.init.xavier_uniform_(block.feed_forward.Wug.weight, gain=beta)
                    nn.init.xavier_uniform_(block.feed_forward.Wd.weight, gain=beta)
                    if hasattr(block.attention, "Wo"):
                        nn.init.xavier_uniform_(block.attention.Wo.weight, gain=beta)
                    with torch.no_grad():
                        # Wqkv is fused (embed_dim -> 3 * attn_dim); scale the V third only.
                        qkv_weight = block.attention.Wqkv.weight
                        qkv_weight[qkv_weight.shape[0] // 3 * 2:].mul_(beta)

            if config.zero_out:
                # Last, so it overrides any rescale above (muP, DeepNorm's beta). Draws no RNG.
                with torch.no_grad():
                    for layer in cls.output_layers(model):
                        nn.init.zeros_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)

        if isinstance(config, ModelWithLoRAConfig):
            LoRAdapter.apply_lora(model, config.lora_targets, config.lora_rank, config.lora_alpha, config.lora_dropout)
            
            if lora_weights:
                model.load_state_dict(lora_weights, strict=False)

        return model


# --------------------------------------------------------------------------- #
# Diagnostic Probes
# --------------------------------------------------------------------------- #


def _sublayer_metrics(module: nn.Module, inputs, output, ctx) -> dict[str, torch.Tensor]:
    """The sublayer-health numbers, for whichever residual branch this is.

    Registered TWICE, once as `attn` and once as `ffn`, deliberately sharing one
    body: the pair only answers "which branch is responsible" if both sides are
    measured against identical definitions, and two copies would eventually drift
    apart exactly where comparing them is the point.

      update_ratio      rms(update) / rms(x), the sublayer's gain into the residual
                        stream. Far above 1 is a block shouting over the stream;
                        far below 1 is a sublayer that has switched off.
      update_cos        mean cos(update_i, x_i). ~0 is a sublayer writing genuinely
                        new content; -> 1 means it is mostly rescaling what each
                        token already held.
      update_isotropy   how evenly the update spreads over the directions
                        available to it. -> 0 is a sublayer writing everything into
                        a handful of directions however wide embed_dim is, which
                        cosine collapse cannot see.

    x is the STREAM, not what the sublayer was handed: under pre-norm the
    sublayer reads Norm(x), whose size is set by the norm's gains and says
    nothing about the stream. ctx.residual_stream says which tensor that is.
    The stream's own size is stream/rms_norm.

    The two families share definitions but NOT resting values -- at init attention
    averages over positions with near-uniform weights, close to rank one, while
    the feed-forward's update comes through a random down-projection. Compare each
    against its own trajectory; comparing attn/x to ffn/x at a point in time reads
    a structural difference as a finding.
    """
    update = (output[0] if isinstance(output, tuple) else output).float()
    x = ctx.residual_stream(inputs[0], update).float()

    x_rms = ctx.rms(x)
    update_rms = ctx.rms(update)

    return {
        "update_ratio": ctx.mean(update_rms) / ctx.mean(x_rms).clamp_min(ctx.floor),
        "update_cos": ctx.mean((update * x).mean(dim=-1, keepdim=True)
                               / (update_rms * x_rms).clamp_min(ctx.floor)),
        "update_isotropy": ctx.isotropy(update),
    }


def _stream_metrics(module: nn.Module, _inputs, output, ctx) -> dict[str, torch.Tensor]:
    """The residual stream as it leaves a decoder block.

      rms_norm    mean rms(x) over valid tokens -- stream drift, and the scale every
                  attn/* and ffn/* update is measured against.
      collapse    mean pairwise token cosine. ~0 is tokens spread out; -> 1 is
                  tokens collapsed onto each other, depth no longer buying anything.

    Block l's output is block l+1's input, so this one reading per block covers
    the stream between every pair of blocks, and the last block's is what norm_f
    and the head read.
    """
    x = output[0] if isinstance(output, tuple) else output
    return {"rms_norm": ctx.mean_rms(x), "collapse": ctx.collapse(x)}


def _head_metrics(_module, inputs, output, ctx) -> dict[str, torch.Tensor]:
    """What the output head was handed, and how sharply it answers.

    A forward hook sees no labels, so nothing target-relative -- accuracy,
    calibration, per-token loss -- can live here. These are what the head's own
    input and output say on their own.

      logit_std       per-token spread of the logits: the temperature the head
                      has taught itself. Rising while the validation loss is flat
                      is a head sharpening rather than learning.
      isotropy        how many directions the final representation actually uses,
                      as a fraction of those available. This is the head's raw
                      material: a rank-starved input caps what ANY head can
                      discriminate, however well trained. Read it against
                      ffn/update_isotropy at the last block to see whether the
                      narrowing happened in the stack or at norm_f.

    No collapse here: what the head reads is the last block's output (post-norm,
    DeepNorm) or a per-token rescale of it (pre-norm), so it would repeat the last
    stream/collapse at the cost of another (B, S, S) cosine matrix.
    """
    # channel_std never casts the whole tensor: logits are (B, S, VOCAB), the widest
    # activation in the model, and .float() on them would double that transient.
    return {
        "logit_std": ctx.channel_std(output),
        "isotropy": ctx.isotropy(inputs[0]),
    }


def _embedding_metrics(_module, inputs, output, ctx) -> dict[str, torch.Tensor]:
    """What the embedding table hands the stack -- the head probe's mirror image.

      embed_std   per-token spread of the embedding across channels, the mirror of
                  head/logit_std: the scale the first block's residual stream
                  starts at, and what every update_ratio in block 0 is against.
      isotropy    how many directions the embedded tokens actually use, as a
                  fraction of those available. Weighted by token frequency, since
                  that is the distribution block 0 sees.
      collapse    mean pairwise cosine between DISTINCT token ids in the batch.
                  Repeats of one id embed identically, so the per-sequence pairs
                  stream/collapse uses would read the batch's repetition, not the
                  table. This reads how far apart the table keeps its words.

    Hooked on EmbeddingModule rather than the table, so it reads the output after
    embed_mult -- what the stack actually receives (dropout is the identity in the
    eval-mode diagnostic pass).
    """
    return {
        "embed_std": ctx.channel_std(output),
        "isotropy": ctx.isotropy(output),
        "collapse": ctx.unique_collapse(inputs[0], output),
    }


def _attention_qk(module: MultiHeadAttentionModule, inputs) -> tuple[torch.Tensor, torch.Tensor]:
    """The module's normed, RoPE'd q and k on the probe batch, (B, H, S, d_head) each,
    recomputed from its input."""
    x, cos_sin = inputs[0], (inputs[5] if len(inputs) > 5 else None)
    B, S = x.shape[:2]
    q, k, _ = module.Wqkv(x).split(module.attn_dim, dim=-1)
    q, k = (t.view(B, S, module.heads, -1).transpose(1, 2) for t in (q, k))
    if module.q_norm is not None:
        q, k = module.q_norm(q), module.k_norm(k)
    if cos_sin is not None:
        q, k = module._apply_rotary(q, k, cos_sin[0], cos_sin[1])
    return q, k


def _attention_weights(q: torch.Tensor, k: torch.Tensor, scale: float | None, ctx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal, pad-masked attention rows from (B, H, S, d) q and k.

    Returns (attn, n_keys, query_ok): attn is (B, H, S, S) float32, zero outside
    each query's causal, non-pad keys; n_keys is (B, S), how many keys each query
    sees; query_ok is (B, S), True at queries that are
    valid AND see at least two keys. Position 0 sees only itself, so its row is
    the same one-hot for every head at any length; counting it would add a
    constant 1/S of perfect similarity and zero entropy, which drifts with S.
    """
    q, k = q.float(), k.float()
    S = q.shape[2]
    scale = scale if scale is not None else q.shape[-1] ** -0.5

    keep = torch.ones(S, S, dtype=torch.bool, device=q.device).tril() & ctx.valid[:, None, :]   # (B, S, S)
    scores = (q @ k.transpose(-1, -2) * scale).masked_fill(~keep[:, None], float("-inf"))
    attn = torch.softmax(scores, dim=-1).nan_to_num(0.0)                                       # (B, H, S, S)
    n_keys = keep.sum(-1)                                                                      # (B, S)
    return attn, n_keys, ctx.valid & (n_keys >= 2)


def _attention_head_metrics(module: MultiHeadAttentionModule, inputs, _output, ctx) -> dict[str, torch.Tensor]:
    q, k = _attention_qk(module, inputs)
    return attention_head_metrics(q, k, module.scale, ctx)


def attention_head_metrics(q: torch.Tensor, k: torch.Tensor, scale: float | None, ctx) -> dict[str, torch.Tensor]:
    """attn2: per-head attention sharpness, and how alike the heads attend, from a
    module's (B, H, S, d) q and k. A subclass that builds q/k differently (model5's
    rotated heads) passes its own, so every arm reads on one scale.

      headXX/entropy   mean over valid queries of H(row) / ln(n_keys): the head's
                       attention entropy as a fraction of the most it could have,
                       uniform over every key the query can see. 1 = the head
                       averages its whole context; -> 0 = it picks one key.
                       Divided per query by ln(n_keys) because raw entropy grows
                       with how many keys a query sees -- with the position and so
                       with seq_len -- and a fixed habit would read differently at
                       every length.
      heads/similarity mean over head pairs and valid queries of the cosine between
                       two heads' attention rows. 1 = the heads attend identically
                       (effectively one head); ~0 = disjoint keys.

    Invariance: neither depends on embed_dim or d_head (they read only attention
    probabilities; the logit scale is the module's own), on depth (one reading per
    layer, reduced by the driver), or on the head count (a mean over pairs, not a
    sum). Patterns that scale with the context -- uniform, the last half, every
    other key -- read the same at any seq_len. A pattern of FIXED width (the last 3
    keys) honestly reads sharper and less alike against a longer context: that is
    a real change in what fraction of the context it uses, under any overlap measure.
    Position 0 (one key) is excluded; see _attention_weights.
    """
    attn, n_keys, query_ok = _attention_weights(q, k, scale, ctx)
    H = attn.shape[1]
    count = query_ok.sum().clamp_min(1)

    def masked_mean(values: torch.Tensor) -> torch.Tensor:          # (B, S) -> ()
        return torch.where(query_ok, values, torch.zeros_like(values)).sum() / count

    metrics = {}
    entropy = -(attn * attn.clamp_min(FLOOR).log()).sum(-1)                         # (B, H, S)
    normalised = entropy / n_keys.clamp_min(2).float().log()[:, None]
    for h in range(H):
        metrics[f"head{h:02d}/entropy"] = masked_mean(normalised[:, h])
    if H > 1:
        rows = attn / attn.norm(dim=-1, keepdim=True).clamp_min(FLOOR)
        cos = torch.einsum("bhsk,bgsk->bshg", rows, rows)                             # (B, S, H, H)
        off = ~torch.eye(H, dtype=torch.bool, device=attn.device)
        metrics["heads/similarity"] = masked_mean(cos[..., off].mean(-1))
    return metrics


register("attn", lambda m: isinstance(m, MultiHeadAttentionModule), per_site=False)(_sublayer_metrics)
register("attn2", lambda m: type(m) is MultiHeadAttentionModule, per_site=False)(_attention_head_metrics)
register("ffn", lambda m: isinstance(m, GatedFeedForwardModule), per_site=False)(_sublayer_metrics)

register("stream", lambda m: isinstance(m, DecoderModule), per_site=False)(_stream_metrics)

register("head", lambda m: isinstance(m, ProjectionModule), per_site=False)(_head_metrics)

register("embedding", lambda m: isinstance(m, EmbeddingModule), per_site=False)(_embedding_metrics)

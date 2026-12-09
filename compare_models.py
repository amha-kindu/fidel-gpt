"""Short-run A/B of model architectures and attention variants on real data.

Trains one model per VARIANT from identical seeds on identical batches and
reports the three things that actually decide the question.

The batches, their order and the validation set are built once and shared by
every variant, and each variant re-verifies an order-sensitive digest of all of
it before it trains a step, so a difference in the reported numbers can only
come from the variant itself (see DataPlan). What gets reported:

  * validation loss vs step       -- quality per unit of learning
  * validation loss vs wall-clock -- quality per unit of compute, the honest
    axis when the variants differ in speed by 20-30%
  * area under the loss curve     -- each of the two above reduced to one
    number, so an arm that led for the whole run is not scored on its last
    evaluation alone (see aulc)
  * train/val generalisation gap  -- how much of an arm's win is fit to the
    batches it trained on rather than learning, read off the two loss curves
    above as loss/gap
  * per-layer attention health    -- how the sublayer is behaving in each decoder
    block, not averaged into a single scalar that hides the one bad layer
  * per-layer gradient norms      -- param/grad_rms/<component>, computed by the
    same code a training run uses (diagnostics.py), so a variant's gradient
    trace here reads directly against a real training run's

The first variant is the baseline every other one is reported against. It is the
model the flags describe -- model.GPTmodel, standard multi-head attention --
unless you put something else first.

A variant is a name, optionally a model class, and a set of ModelConfig
overrides, given on the command line:

    --variant base:                     # the flags as they stand, no overrides
    --variant wide:heads=16             # same class, different config
    --variant post:post_norm=true,ff_dim=2048
    --variant flat:model=model2.GPTWide           # a DIFFERENT architecture
    --variant flat6:model=model2.GPTWide,n_decoders=6

A variant may also override its own training settings -- lr, weight_decay, beta1,
beta2, grad_clip, warmup_frac and seed (init/dropout only; the data order stays
the shared --seed's) -- so learning-rate and seed sweeps are just more arms:

    --variant lr1e-3:lr=0.001 --variant lr2e-3:lr=0.002
    --variant pen-lr2e-3:stream_penalty=0.01,lr=0.002
    --variant s1:seed=1 --variant s2:seed=2

Knobs that shape the shared batch schedule or timing (steps, batch_size,
eval_every, ...) stay global flags; a variant that sets one is refused.

--grad-accum-steps N splits every --batch-size batch into N micro-batches that
are run one after another and summed into one optimiser step, so a batch that
does not fit in memory still trains as one. --batch-size stays the batch per
optimiser step: the data, its order, the fingerprint and every per-step number
are the same at any N, which makes N a memory knob and nothing else. The loss is
weighted by each micro-batch's share of the batch's labelled tokens, so the
gradient is the full batch's, up to float summation order.

`model=` is the one key that is not a ModelConfig field: it names an importable
nn.Module subclass ('module.Class', or a bare 'Class' from model.py), and
`--model` sets the default for variants that do not name one. So the comparison
is between arbitrary architectures, not only between configurations of one -- and
neither a class name nor a config field name is hardcoded anywhere in this file.
`--config` sets the shared config base every variant starts from.

muP (parametrization.py) is model config: mup_width names the width the lr was tuned at, and
wider arms then train with per-layer lr / init / weight decay that keep their
dynamics the base's. At the base width it is the standard model exactly:

    --embed-dim 128 --ff-dim 512 --heads 4 --lr 0.006
    --variant "base:mup_width=128"
    --variant "w512:embed_dim=512,heads=8,ff_dim=1362,mup_width=128,mup_ff=512,mup_head=32"

Depth works the same way: dmup_depth names the depth the lr was tuned at, and
dmup_alpha picks the rule (0.5 Depth-muP, 1 CompleteP). Pre-norm only:

    --variant "L4:dmup_depth=4" --variant "L14:n_decoders=14,dmup_depth=4"

n_decoders=0 is a zero-block arm -- embedding, final norm and head only -- the floor
the tables reach on their own (close to a bigram model), so an arm's gain over its
own zero-block twin is what its blocks bought:

    --variant "base0:n_decoders=0"

Nothing in this script knows what is inside a model beyond two structural
assumptions, both of which GPTmodel subclasses satisfy for free: the blocks live
in `model.decoders`, and each block holds exactly one attention submodule whose
attribute name says so. Everything else is read off forward hooks -- the tensor
the sublayer reads, the update it writes and the block's output -- so every tag
means the same thing for every variant, which is the only way two of them can
honestly share a chart.

Defaults are sized for a CPU smoke run. On a GPU, scale up -- the comparison is
only meaningful once the model is big enough to be data-bound rather than
noise-bound:

    python compare_models.py --steps 4000 --embed-dim 512 --n-decoders 6 \
        --seq-len 512 --batch-size 32 --training-data <path> --validation-data <path>
"""
import argparse
import hashlib
import importlib
import json
import math
import os
import random
import time
from datetime import datetime
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
import sentencepiece as spm
from tqdm import tqdm
from torch.utils.data import SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter

from config import DEVICE, ENV, LOGGER, MIXED_PRECISION_ENABLED, ModelConfig
from dataset import TextStreamDataset
from diagnostics import (ClipStats, GradientEstimator, diagnose_modules, fenced_json, flop_census, gradient_norms,
                         norm_gains, parameter_census, resolve_parameters, snapshot_parameters,
                         update_norms, weight_norms)
from parametrization import Parametrization
from utils import build_param_groups, get_causal_mask

# model classes are NOT imported here: every arm names its own, and resolve_model
# imports it at parse time (see DEFAULT_MODEL).

# Norms are clamped here rather than at finfo.tiny: dividing by 1e-38 produces
# inf, which then poisons an entire masked mean. These are diagnostics, so a
# bounded wrong answer beats an unbounded one.
FLOOR = 1e-12

# name:key=value,... -- the model exactly as the flags configure it, and nothing
# else. Naming a second variant here would mean naming a ModelConfig field or a
# model class, and a default that hardcodes either is a default that breaks the
# day that field is renamed or that class moves. Every comparison arm comes from
# --variant on the command line; this is only the baseline they are measured
# against.
DEFAULT_VARIANTS = ("baseline:",)

# The class every variant uses unless --model or its own `model=` says otherwise.
# It is a string resolved by import, not the imported class, so this module has
# exactly one hardcoded model reference and it is this line.
DEFAULT_MODEL = "model.GPTmodel"

# The one override key that is not a ModelConfig field.
MODEL_KEY = "model"

# Training knobs a variant may override alongside its ModelConfig fields, keyed by
# the argparse dest they replace, with the type to coerce to. Only knobs that act
# inside one arm's training belong here: `seed` re-seeds that arm's init and
# dropout, while the data order stays pinned by the shared --seed (see DataPlan).
TRAINING_KEYS = {"lr": float, "weight_decay": float, "beta1": float, "beta2": float,
                 "grad_clip": float, "warmup_frac": float, "seed": int}

# Run knobs that look per-arm but are not: they shape the shared batch schedule,
# the evaluation grid or the timing setup, which every arm must agree on for the
# comparison to mean anything. Named so the error can say where to set them.
SHARED_RUN_KEYS = ("steps", "batch_size", "grad_accum_steps", "eval_every", "max_samples",
                   "val_samples", "warmup_steps", "amp", "compile", "compile_mode")

# Substrings that identify the attention submodule of a decoder block. Matched on
# the attribute NAME, not on the type: the whole point of comparing two models is
# that their attention classes have nothing in common but nn.Module.
ATTENTION_HINTS = ("attention", "attn")

# The same, for the feed-forward submodule. Deliberately no bare "ff": at two
# characters it matches "offset" and "buffer" as readily as a branch name, and a
# spurious second match fails the block rather than mislabelling it.
FEEDFORWARD_HINTS = ("feed_forward", "feedforward", "ffn", "mlp")


# --------------------------------------------------------------------------- #
# device + determinism
# --------------------------------------------------------------------------- #

def sync() -> None:
    """CUDA kernels launch asynchronously, so an unsynchronised perf_counter
    measures queue time, not compute. Wall-clock is the headline number this
    script exists to produce, so every timed boundary syncs first."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def seed_everything(seed: int) -> None:
    """Every variant starts from the same RNG state -- same init, same dropout
    draw, same everything the data order does not already pin down."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_mask(inputs: torch.Tensor, pad: int, causal: torch.Tensor) -> torch.Tensor:
    """Rebuild the dataset's (input != pad) & causal mask from the inputs alone.

    Materialising the loader's masks alongside the batches would cost
    batches * batch_size * seq_len^2 bytes -- gigabytes at seq_len 512 -- so the
    batch lists hold only inputs and labels and this reconstructs the mask per
    step, exactly matching what TextStreamDataset.__getitem__ produces.
    """
    return (inputs != pad).view(inputs.shape[0], 1, 1, -1) & causal


# --------------------------------------------------------------------------- #
# variant specs
# --------------------------------------------------------------------------- #

_TRUE = {"1", "true", "t", "yes", "y", "on"}
_FALSE = {"0", "false", "f", "no", "n", "off"}


def coerce(key: str, raw: str, template: ModelConfig):
    """Cast a command-line string to whatever type ModelConfig holds for `key`.

    The template's own default is the type authority, so a new config field is
    settable from the command line the moment it exists, with no table here to
    keep in sync.
    """
    if not hasattr(template, key):
        fields = ", ".join(sorted(template.to_dict()))
        raise argparse.ArgumentTypeError(f"unknown ModelConfig field '{key}'. Known fields: {fields}")
    default = getattr(template, key)
    # bool before int -- bool IS an int subclass, and int("false") is a crash.
    if isinstance(default, bool):
        low = raw.strip().lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
        raise argparse.ArgumentTypeError(f"'{key}' is a flag; use true/false, got '{raw}'")
    for caster in (int, float) if isinstance(default, (int, float)) else ():
        if isinstance(default, caster):
            try:
                return caster(raw)
            except ValueError:
                raise argparse.ArgumentTypeError(f"'{key}' expects {caster.__name__}, got '{raw}'")
    return raw


def config_class(cls: type) -> type:
    """The ModelConfig subclass an architecture wants, or ModelConfig itself.

    An architecture with extra knobs declares them on its own config class and
    points `CONFIG` at it, rather than growing config.py a block of fields per
    experiment. Everything that types or builds a config goes through here, so
    a flag only exists for the arms whose model actually reads it.
    """
    resolved = getattr(cls, "CONFIG", ModelConfig)
    if not (isinstance(resolved, type) and issubclass(resolved, ModelConfig)):
        raise argparse.ArgumentTypeError(
            f"{cls.__name__}.CONFIG must be a ModelConfig subclass, got {resolved!r}")
    return resolved


def coerce_training(key: str, raw: str):
    caster = TRAINING_KEYS[key]
    try:
        return caster(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{key}' expects {caster.__name__}, got '{raw}'")


def parse_overrides(text: str, default_model: str) -> tuple[dict, dict, str | None]:
    """key=value,... -> (config overrides, training overrides, model path or None).

    `model=` is pulled out rather than coerced, because it is the one key that
    names a class instead of a config field. It is also read FIRST, in a pass of
    its own, because which fields exist depends on which architecture this arm
    builds -- `cp_fast` is a real field for RotaryScaleGPT and a typo for
    anything else, and that cannot be decided before the class is known.

    Keys in TRAINING_KEYS (lr, weight_decay, ...) are training overrides rather
    than config fields; a key that is both is refused rather than guessed at.
    """
    items = []
    model = None
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"expected key=value, got '{item}'")
        key, _, value = item.partition("=")
        key = key.strip()
        if key == MODEL_KEY:
            if not value.strip():
                raise argparse.ArgumentTypeError("'model=' needs a class, e.g. 'model=model2.GPTWide'")
            model = value.strip()
            continue
        items.append((key, value))

    template = config_class(resolve_model(model or default_model))()
    config, training = {}, {}
    for key, value in items:
        if key in TRAINING_KEYS:
            if hasattr(template, key):
                raise argparse.ArgumentTypeError(
                    f"'{key}' is both a training setting and a {type(template).__name__} "
                    "field, so it is ambiguous here; rename the config field")
            training[key] = coerce_training(key, value)
        elif key in SHARED_RUN_KEYS and not hasattr(template, key):
            raise argparse.ArgumentTypeError(
                f"'{key}' is shared by every variant (it shapes the common batch schedule, "
                f"evaluation grid or timing); set it with --{key.replace('_', '-')}")
        else:
            config[key] = coerce(key, value, template)
    return config, training, model


def resolve_model(path: str) -> type:
    """Import 'module.Class' -- or a bare 'Class' from model.py -- and return it.

    Resolved while the arguments are parsed, so a typo fails in the first second
    of the run rather than after the corpus has been tokenised and the baseline
    trained. Nothing here knows the name of any architecture: an arm is
    comparable against the baseline as soon as it exists as an importable
    nn.Module, with no edit to this file.
    """
    module_name, _, class_name = path.rpartition(".")
    module_name = module_name or "model"
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise argparse.ArgumentTypeError(f"model '{path}': cannot import '{module_name}' ({error})")
    resolved = getattr(module, class_name, None)
    if resolved is None:
        raise argparse.ArgumentTypeError(f"model '{path}': '{module_name}' has no '{class_name}'")
    if not (isinstance(resolved, type) and issubclass(resolved, torch.nn.Module)):
        raise argparse.ArgumentTypeError(f"model '{path}': '{class_name}' is not an nn.Module subclass")
    return resolved


class Variant(NamedTuple):
    """One arm of the comparison: what to build, and what to call it."""
    label: str
    model: str          # dotted path, kept for the report and summary.json
    cls: type
    overrides: dict     # ModelConfig fields
    training: dict      # TRAINING_KEYS, replacing the matching flags for this arm only


def parse_variant(text: str, default_model: str) -> Variant:
    if ":" not in text:
        raise argparse.ArgumentTypeError(
            f"variant '{text}' needs a name then a colon, e.g. 'wide:heads=16' or "
            "'flat:model=model2.GPTWide' (or 'base:' for the flags as they stand)")
    name, _, spec = text.partition(":")
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError(f"variant '{text}' has an empty name")
    overrides, training, model = parse_overrides(spec, default_model)
    model = model or default_model
    return Variant(name, model, resolve_model(model), overrides, training)


def variant_args(args: argparse.Namespace, variant: Variant) -> argparse.Namespace:
    """The run arguments as this arm sees them: the flags, with its training overrides on top."""
    return argparse.Namespace(**{**vars(args), **variant.training})


def describe(variant: Variant) -> str:
    settings = {**variant.overrides, **variant.training}
    return ", ".join(f"{key}={value}" for key, value in settings.items()) or "no overrides"


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #


def decoder_blocks(model: torch.nn.Module, label: str) -> list[torch.nn.Module]:
    blocks = getattr(model, "decoders", None)
    if blocks is None:
        raise RuntimeError(
            f"variant '{label}': {type(model).__name__} has no `decoders`. The per-layer "
            "diagnostics are the point of this script, so a model whose blocks cannot be "
            "enumerated cannot be compared here.")
    return list(blocks)


def sublayer_modules(model: torch.nn.Module, label: str,
                     hints: tuple[str, ...], what: str) -> list[torch.nn.Module]:
    """One named submodule per decoder block, found by attribute name.

    Two architectures being compared are under no obligation to agree on that
    name, and hardcoding whichever one they currently share would turn a rename
    in either into an empty attn/* or ffn/* series here -- which does not look
    like a bug, it looks like a real difference between the arms. Matching on
    hints covers the plausible names, and requiring exactly one match per block
    means a model this heuristic cannot read fails loudly instead of silently.

    Shared by both sublayers rather than written twice, so the two families of
    tags cannot drift apart in which models they can read.
    """
    found = []
    for layer, block in enumerate(decoder_blocks(model, label)):
        children = list(block.named_children())
        matches = [child for name, child in children
                   if any(hint in name.lower() for hint in hints)]
        if len(matches) != 1:
            names = ", ".join(name for name, _ in children) or "no children"
            raise RuntimeError(
                f"variant '{label}': block {layer} of {type(model).__name__} has "
                f"{len(matches)} submodules whose name looks like {what} "
                f"({names}). The diagnostics need exactly one; rename it to contain "
                f"one of {hints}, or drop the extra match.")
        found.append(matches[0])
    return found


def attention_modules(model: torch.nn.Module, label: str) -> list[torch.nn.Module]:
    return sublayer_modules(model, label, ATTENTION_HINTS, "attention")


def feedforward_modules(model: torch.nn.Module, label: str) -> list[torch.nn.Module]:
    return sublayer_modules(model, label, FEEDFORWARD_HINTS, "a feed-forward")


def layer_profile(diagnostics: dict[str, float], tag: str) -> list[float]:
    """Pull one tag's per-layer values back out of a resolved diagnostics dict."""
    prefix = f"{tag}/layer_"
    return [value for key, value in sorted(diagnostics.items()) if key.startswith(prefix)]


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def hash_tensor(hasher, tensor: torch.Tensor) -> None:
    """Fold a tensor's exact contents into a digest.

    Normalised to CPU int64 first so the digest is a property of the token ids
    alone -- it must not change when the same batches are preloaded to device or
    pinned, only when the ids themselves do.
    """
    hasher.update(tensor.detach().to("cpu", torch.int64).contiguous().numpy().tobytes())


class BatchSet:
    """A fixed list of (inputs, labels), with its token counts precomputed.

    Fixed, because every variant must see identical data in an identical order --
    the comparison should not include loader jitter. Precomputed, because the
    token counts are constants that the old version recounted on device at every
    evaluation, one `.item()`-equivalent per batch per eval.

    Masks are deliberately not held; see build_mask.
    """

    def __init__(self, items: list[tuple[torch.Tensor, torch.Tensor]], pad: int) -> None:
        self.items = items
        self.label_tokens = [int((labels != -100).sum()) for _, labels in items]
        self.input_tokens = [int((inputs != pad).sum()) for inputs, _ in items]
        self.total_labels = sum(self.label_tokens)
        self.total_inputs = sum(self.input_tokens)

    def __len__(self) -> int:
        return len(self.items)

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for item in self.items for t in item)

    def digest(self) -> str:
        """Order-sensitive digest of every token in the set.

        Deliberately NOT cached. A cached digest would certify the batches as
        they were built; recomputing it certifies the batches as they are now,
        which is the only version that can catch an in-place write.
        """
        hasher = hashlib.blake2b(digest_size=16)
        for index, (inputs, labels) in enumerate(self.items):
            hasher.update(index.to_bytes(4, "little"))
            hash_tensor(hasher, inputs)
            hash_tensor(hasher, labels)
        return hasher.hexdigest()

    def to(self, device: torch.device) -> "BatchSet":
        self.items = [tuple(t.to(device, non_blocking=True) for t in item) for item in self.items]
        return self

    def pin(self) -> "BatchSet":
        self.items = [tuple(t.pin_memory() for t in item) for item in self.items]
        return self


def materialise(dataset: TextStreamDataset, batch_size: int, sample_cap: int,
                batch_cap: int | None, seed: int, pad: int, desc: str) -> BatchSet:
    """Draw a fixed, reproducible list of batches from a capped index pool.

    TextStreamDataset memory-maps line offsets and reads each sample lazily, so
    capping is a matter of sampling indices rather than of how much gets loaded.
    (Its first use over a new corpus builds a cached .index/.meta.json; that
    one-time pass is over the whole file, every run after it is free.)

    `batch_cap` stops materialisation early. The schedule cycles the batch list
    (see DataPlan), so any batch past `steps` is tokenised and then never touched
    -- at the default caps that is a thousand samples of startup cost for
    nothing. Capping cannot change which data is used, only how much of it is
    built; the epoch count is still computed from the full pool so the
    overfitting warning keeps its meaning.
    """
    limit = min(sample_cap, len(dataset)) if sample_cap else len(dataset)
    sampler = SubsetRandomSampler(range(limit), generator=torch.Generator().manual_seed(seed))
    total = batch_cap if batch_cap is not None else limit // batch_size
    items = []
    loader = dataset.get_loader(batch_size, sampler=sampler)
    for inputs, labels, _ in tqdm(loader, total=total, desc=desc, leave=False):
        items.append((inputs, labels))
        if len(items) >= total:
            break
    return BatchSet(items, pad)


class DataPlan:
    """The exact data every variant sees, and the exact order it sees it in.

    Built once, before the first variant, and handed to all of them unchanged.
    Sharing the batches is not sufficient on its own -- the ORDER has to be
    shared too, so the step -> batch schedule is materialised here as a list
    instead of being re-derived inside each run from a modular index. One object
    owns both, so there is no arithmetic two variants could disagree about.

    `fingerprint` is what turns that from a claim into a guarantee. It is an
    order-sensitive digest of every token a variant will be shown -- the training
    batches in schedule order, the validation set in evaluation order, and the
    diagnostic batch -- and every variant recomputes it and checks it against the
    baseline's before it trains a single step. The batches live in shared, often
    device-resident tensors for the whole comparison, so a stray in-place write
    would quietly hand variant N different data from variant 1, and the result
    would still look like a clean A/B. Recomputing per variant catches that
    instead of assuming it away, and it costs one pass over the batch data.

    What this does NOT pin is the dropout mask. Every variant starts from the
    same seed, but different attention modules draw different numbers of random
    values, so the masks diverge after the first block that differs. The default
    --dropout 0 keeps the comparison strictly like-for-like.
    """

    def __init__(self, train: BatchSet, val: BatchSet, diag: torch.Tensor, steps: int) -> None:
        self.train = train
        self.val = val
        # A clone, not a view into val.items[0]: this tensor goes through every
        # variant's forward pass, and a view would leave the validation set one
        # stray in-place write away from corruption.
        self.diag = diag.clone()
        self.schedule = [step % len(train) for step in range(steps)]

    def fingerprint(self) -> str:
        hasher = hashlib.blake2b(digest_size=16)
        # The training stream is (batches, order); digesting the batches once and
        # the schedule separately identifies it exactly, without re-hashing a
        # cycled batch once per step it is replayed.
        hasher.update(self.train.digest().encode())
        hasher.update(",".join(map(str, self.schedule)).encode())
        hasher.update(self.val.digest().encode())
        hash_tensor(hasher, self.diag)
        return hasher.hexdigest()

    def upcoming(self, step: int, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(inputs, labels): the first `rows` rows of the batches scheduled from
        step+1 on -- training data the model has not been updated on yet. Past the
        end of the schedule it wraps to the start, which is data already trained on."""
        inputs, labels, index = [], [], step
        while sum(len(x) for x in inputs) < rows:
            batch = self.train.items[self.schedule[index % len(self.schedule)]]
            inputs.append(batch[0]); labels.append(batch[1])
            index += 1
        return torch.cat(inputs)[:rows], torch.cat(labels)[:rows]


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #

def diagnose(model: torch.nn.Module, data: DataPlan, pad: int, causal: torch.Tensor,
             gradient: GradientEstimator, step: int) -> dict[str, float]:
    """Every probe on the diagnostic (validation) batch, plus param/gsnr/* and
    optim/noise_scale on a fresh training batch: the next --gsnr-samples rows
    scheduled after `step`."""
    mask = build_mask(data.diag, pad, causal)
    inputs, labels = data.upcoming(step, gradient.batch_size)
    inputs, labels = inputs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
    gradient.measure(inputs, build_mask(inputs, pad, causal), labels)
    return {**diagnose_modules(model, data.diag, mask, data.diag != pad), **gradient.resolve()}


@torch.no_grad()
def validate(model: torch.nn.Module, batches: BatchSet, pad: int, causal: torch.Tensor,
             amp: bool, chunks: int = 1) -> float:
    """Token-weighted mean cross-entropy over the validation batches.

    Summing per-batch means and dividing by the batch count would weight every
    batch equally regardless of how many real tokens it holds. Documents are
    padded to seq_len, so a batch of short documents contributes far fewer tokens
    than a batch of long ones while counting the same -- which biases the number
    toward whatever the heavily-padded batches happen to say. Reducing by sum and
    dividing by the true token count gives the mean the loss curves imply.

    The running total stays on device; one host read at the end instead of one
    per batch. Each batch runs in `chunks` pieces (--grad-accum-steps), so
    validation never needs more memory than a training micro-batch.
    """
    was_training = model.training
    model.eval()
    total = torch.zeros((), dtype=torch.float32, device=DEVICE)
    for batch_inputs, batch_labels in batches.items:
        for inputs, labels in zip(batch_inputs.chunk(chunks), batch_labels.chunk(chunks)):
            inputs = inputs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE.type, enabled=amp):
                logits = model(inputs, build_mask(inputs, pad, causal))
            total += F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(),
                                     ignore_index=-100, reduction="sum")
    model.train(was_training)
    return total.item() / max(batches.total_labels, 1)


def aulc(curve: list[tuple[int, float, float]], axis: int, cutoff: float | None = None) -> float:
    """Area under the validation loss curve, normalised back to a mean loss.

    `final val` is one measurement at one step, and this script's own val set is
    sized where a 0.05 nat difference is at the edge of resolvable -- so at a few
    hundred steps an arm can take the last column on a draw of the validation
    set. This integrates every evaluation instead, by the trapezoidal rule over
    (x, val_loss), and divides by the span covered. Dividing is what makes it
    readable: the raw area is in nats*steps and compares to nothing, the mean is
    in nats and compares to the loss columns beside it.

    Two things it sees that the final loss cannot:

      * how FAST an arm got there. Two variants converging to the same place are
        a tie on the last point; the one that was lower the whole way has the
        lower area.
      * an unstable run. A curve that spikes and recovers ends wherever it ends
        -- the area carries the excursion.

    `axis` selects the x to integrate over: 0 for steps (learning per unit of
    data), 1 for elapsed seconds (learning per unit of compute). `cutoff`
    truncates there, interpolating the loss at exactly that x. That is what makes
    the seconds axis meaningful at all -- variants reach different elapsed times
    at the same step, so their areas are only comparable over a span all of them
    covered, and report() truncates at the largest such span.

    Deliberately reported ALONGSIDE the final loss and not instead of it. The
    area is weighted toward early training, where the loss is largest and falling
    fastest, so an arm that merely starts better can hold the lower AULC and
    still end up worse. The pair disagreeing is the finding, not a contradiction:
    it says the arms differ in convergence SPEED rather than in where they land.
    """
    points = [(float(point[axis]), point[2]) for point in curve]
    if cutoff is not None:
        within = [point for point in points if point[0] <= cutoff]
        # Interpolated at the cutoff rather than stopped at the last evaluation
        # before it. Evaluations land at a different elapsed time in every
        # variant, so truncating to whichever one happens to fall inside would
        # give each arm a slightly different span -- the exact thing a shared
        # cutoff exists to prevent. The next point is strictly past the cutoff
        # and this one is at or before it, so the gap below is never zero.
        if within and len(within) < len(points):
            (x0, y0), (x1, y1) = within[-1], points[len(within)]
            within.append((cutoff, y0 + (y1 - y0) * (cutoff - x0) / (x1 - x0)))
        points = within or points[:1]
    span = points[-1][0] - points[0][0]
    if span <= 0:
        # One evaluation, or a cutoff before the first: the mean over a single
        # point is that point, which is the right limit rather than a failure.
        return points[-1][1]
    area = sum(0.5 * (y0 + y1) * (x1 - x0)
               for (x0, y0), (x1, y1) in zip(points, points[1:]))
    return area / span


def hparams(variant, config: ModelConfig, args) -> dict:
    """The variant's settings, flattened to what add_hparams accepts.

    Only bool/int/float/str survive the HPARAMS tab, so anything structured is
    rendered to a string rather than dropped -- a row missing the field that
    distinguishes it from its neighbour is worse than a stringified one.

    Every ModelConfig field is included, not just the overridden ones: TensorBoard
    only lets you filter on a column that exists, and which field mattered is the
    thing the sweep is trying to find out.
    """
    flat = {"variant": variant.label, "model": variant.model}
    for key, value in config.to_dict().items():
        flat[key] = value if isinstance(value, (bool, int, float, str)) else str(value)
    for key in ("lr", "weight_decay", "grad_clip", "steps", "batch_size", "grad_accum_steps",
                "seq_len", "amp"):
        if hasattr(args, key):
            flat[key] = getattr(args, key)
    return flat


def scale_census(census: dict, micro_batches: int) -> dict:
    """A one-micro-batch FLOP census scaled to the optimiser step, which runs
    `micro_batches` of them. Per-position cost doesn't change."""
    if micro_batches == 1:
        return census
    scaled = {key: census[key] * micro_batches for key in ("forward", "backward", "total")}
    scaled["by_op"] = {op: value * micro_batches for op, value in census["by_op"].items()}
    return {**census, **scaled}


def build_optimiser(model: torch.nn.Module, args) -> torch.optim.AdamW:
    # fused AdamW keeps the whole update in one kernel; it is available only on
    # CUDA, and applies identically to every variant, so it does not tilt the
    # comparison it speeds up.
    fused = DEVICE.type == "cuda" and args.fused
    return torch.optim.AdamW(build_param_groups(model, args.weight_decay, lr=args.lr), lr=args.lr, weight_decay=args.weight_decay,
                             betas=(args.beta1, args.beta2), fused=fused)


def log_configs(writer: SummaryWriter, variant: Variant, config: ModelConfig, args,
                fingerprint: str) -> None:
    """This arm's configuration, as the fenced JSON text train.py logs.

    ModelConfig and Environment carry the tag and the format they carry in a
    training run, so the TEXT tab of a comparison run reads against a real one
    without translating anything -- the same reason the param/grad_rms/* buckets are
    shared rather than restated. ComparisonConfig is this script's answer to
    train.py's TrainingConfig: there is no TrainingConfig object here, the run
    knobs live on the parsed arguments. Variant is the one with no counterpart,
    and it is the important one -- a chart of two arms is unreadable later
    without a record of which model class and which overrides produced each.

    Written into every variant's own writer rather than once into a shared one.
    TensorBoard's TEXT tab is per-run, so a single shared writer would either
    hide the text from the runs it describes or hang a pseudo-run beside them --
    the fragmentation the add_scalars note in run() exists to avoid. Environment
    and ComparisonConfig therefore repeat per arm, which is what leaves each run
    directory independently readable.

    Emitted after the config is read back off the built model, so what lands is
    what the arm actually trained with rather than what was asked for.
    """
    writer.add_text("ModelConfig", fenced_json(config.to_dict()), 0)
    # `variants` holds resolved classes and `base_config` goes in whole beneath,
    # which is the same pair summary.json keeps out of its own args block.
    writer.add_text("ComparisonConfig", fenced_json(
        {**{key: value for key, value in vars(args).items()
            if key not in ("base_config", "variants")},
         "base_config": args.base_config}), 0)
    writer.add_text("Variant", fenced_json(
        {"label": variant.label, "model": variant.model, "overrides": variant.overrides,
         "training": variant.training, "data_fingerprint": fingerprint}), 0)
    writer.add_text("Environment", fenced_json(ENV), 0)


def run(variant: Variant, args, data: DataPlan, fingerprint: str,
        pad: int, causal: torch.Tensor, run_dir: str) -> dict:
    label, overrides = variant.label, variant.overrides
    # Everything below reads this arm's own training settings (lr, seed, ...) off
    # `args`, including the ComparisonConfig and hparams it logs.
    args = variant_args(args, variant)
    # Checked BEFORE anything is built, so a variant that would train on data the
    # baseline never saw fails immediately rather than after producing a full set
    # of plausible-looking curves that are not comparable to anything.
    observed = data.fingerprint()
    if observed != fingerprint:
        raise RuntimeError(
            f"variant '{label}' would not see the same data as the baseline: data fingerprint "
            f"{observed} != {fingerprint}. The shared batch tensors were written to in place.")
    train, val = data.train, data.val

    # One writer per variant, as sibling directories under a shared parent, with
    # IDENTICAL tag names. That is what puts the variants on the same chart:
    # TensorBoard overlays equal tags across runs and colours them by run. Using
    # add_scalars() with a variant-keyed dict would instead create one nested
    # pseudo-run per variant per tag, which fragments the run list and loses the
    # per-run smoothing and visibility toggles.
    writer = SummaryWriter(os.path.join(run_dir, label.replace("/", "-")))
    seed_everything(args.seed)

    # The arm's own config class, so an architecture's extra fields exist here
    # exactly when its model reads them. base_config only ever holds fields the
    # plain ModelConfig defines, so this never has to filter it.
    config = config_class(variant.cls)(**{**args.base_config, **overrides})
    # build() when the class offers one -- it owns weight tying, the init scheme and
    # LoRA, none of which this script should reimplement per architecture -- and the
    # plain constructor otherwise. The isinstance check catches the one way a build()
    # can lie: a staticmethod that hardcodes its own class, which would hand every
    # subclass arm a silently identical baseline model and a comparison of nothing.
    builder = getattr(variant.cls, "build", None)
    model = builder(config) if callable(builder) else variant.cls(config)
    if not isinstance(model, variant.cls):
        raise RuntimeError(
            f"variant '{label}': {variant.model}.build() returned a "
            f"{type(model).__name__}, not a {variant.cls.__name__}. A build() that "
            "hardcodes its class instead of using cls cannot be used to compare "
            "architectures -- make it a classmethod.")
    model = model.to(DEVICE)
    model.train()
    # __init__ may resolve derived config fields (a rank left at 0, say), so the
    # config that gets reported is read back off the model, not off the overrides
    # that were asked for.
    config = getattr(model, "config", config)
    log_configs(writer, variant, config, args, observed)
    parametrization = Parametrization.from_config(config)
    if parametrization:
        LOGGER.info(f"  {label}: {parametrization.describe(model)}")

    # Measured on the eager module and on a real training batch, so the FLOPs are
    # the ones a step actually costs at this shape. Before the compile below and
    # before the clock starts: it runs a forward and a backward of its own, which
    # would otherwise be billed to this arm's wall-clock. Counted on one
    # micro-batch -- the full batch may not fit, which is why accumulation is on --
    # and scaled to the step, which runs --grad-accum-steps of them.
    accum = args.grad_accum_steps
    probe = train.items[0][0].chunk(accum)[0].to(DEVICE, non_blocking=True)
    census = {"parameters": parameter_census(model),
              "flops_per_step": scale_census(flop_census(model, probe, build_mask(probe, pad, causal)),
                                             accum)}
    writer.add_text("ModelCensus", fenced_json(census), 0)
    flops_per_step = census["flops_per_step"]["total"]
    if not census["flops_per_step"]["attention_counted"]:
        LOGGER.warning(
            f"  {label}: no FLOP formula is registered for the attention kernel this "
            f"device dispatches to, so perf/tflops and the ModelCensus counts exclude "
            f"attention. The shortfall is larger for arms that attend more, so treat "
            f"the number as a floor rather than as a like-for-like ratio.")

    # Only the training step runs through the compiled wrapper. The diagnostics
    # keep using the eager module: they install forward hooks on the decoder
    # blocks, which on a compiled module cause graph breaks (or silently never
    # fire), and they sit outside the timed region anyway, so there is nothing to
    # gain and correctness to lose. Both share parameters.
    step_model = model
    if args.compile:
        if DEVICE.type != "cuda":
            LOGGER.warning(f"--compile is enabled but DEVICE is '{DEVICE.type}', not 'cuda' -- "
                           "inductor's Triton backend is far less mature off CUDA; expect "
                           "possible failures or no speedup.")
        step_model = torch.compile(model, mode=args.compile_mode)

    # Resolved once, up front, so a model whose blocks this script cannot read
    # fails before it trains for ten minutes and reports nothing. These feed the
    # parameter census below; the sublayer DIAGNOSTICS no longer come through
    # here, since attn/* and ffn/* are registered probes now (see model.py).
    attentions = attention_modules(model, label)
    feedforwards = feedforward_modules(model, label)

    unique = {id(p): p for p in model.parameters()}
    total_params = sum(p.numel() for p in unique.values())
    # By identity, not by name: two architectures agree on neither the attribute path
    # nor the module type, and deduplicating on id() keeps a tied or shared weight
    # from being counted twice.
    attn_ids = {id(p) for attention in attentions for p in attention.parameters()}
    attn_params = sum(p.numel() for pid, p in unique.items() if pid in attn_ids)

    optimiser = build_optimiser(model, args)
    scaler = torch.amp.GradScaler(device=DEVICE.type, enabled=args.amp)
    # linear warmup then cosine decay, hand-rolled so it stays well-defined at
    # the tiny step counts a smoke run uses
    warmup = max(1, int(args.warmup_frac * args.steps))

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_scale)

    auxiliary_loss = getattr(model, "auxiliary_loss", None)
    aux_sum = torch.zeros((), dtype=torch.float32, device=DEVICE)
    aux_seen = False

    def micro_step(inputs: torch.Tensor, labels: torch.Tensor,
                   labelled: torch.Tensor | None) -> torch.Tensor:
        """One forward/backward. `labelled` is the whole batch's labelled-token
        count when the batch is split, so the micro-batches' summed CE divided by it
        is the batch's mean CE; None means the batch runs whole, as it always did."""
        nonlocal aux_sum, aux_seen
        with torch.autocast(device_type=DEVICE.type, enabled=args.amp):
            logits = step_model(inputs, build_mask(inputs, pad, causal))
            if labelled is None:
                loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)
            else:
                loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(),
                                       ignore_index=-100, reduction="sum") / labelled
            aux = auxiliary_loss() if callable(auxiliary_loss) else None
        objective = loss
        if aux is not None:
            # The auxiliary loss is a mean over the micro-batch's positions, and the
            # micro-batches are equal-sized, so the batch's is their average.
            aux = aux / accum
            objective = loss + aux
            aux_sum += aux.detach()
            aux_seen = True
        scaler.scale(objective).backward()
        return loss.detach()

    def forward_backward(batch: tuple) -> torch.Tensor:
        """The batch's gradient, accumulated over --grad-accum-steps micro-batches,
        and its mean training loss."""
        inputs = batch[0].to(DEVICE, non_blocking=True)
        labels = batch[1].to(DEVICE, non_blocking=True)
        if accum == 1:
            return micro_step(inputs, labels, None)
        labelled = (labels != -100).sum().clamp(min=1)
        loss = torch.zeros((), dtype=torch.float32, device=DEVICE)
        for micro_inputs, micro_labels in zip(inputs.chunk(accum), labels.chunk(accum)):
            loss += micro_step(micro_inputs, micro_labels, labelled)
        return loss

    # Warm up kernels, the caching allocator, cuDNN autotuning and -- when
    # --compile is set -- the whole inductor compile, before the clock starts.
    # Otherwise the first timed steps bill one variant for setup the others
    # already paid, and compilation (tens of seconds) would swamp the
    # comparison entirely. No optimiser step, so the weights are untouched.
    # Every batch is the same shape (drop_last=True), so this compiles once.
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    warmup_started = time.perf_counter()
    for _ in range(min(args.warmup_steps, len(train))):
        forward_backward(train.items[0])
    model.zero_grad(set_to_none=True)
    aux_sum.zero_()
    sync()
    warmup_sec = time.perf_counter() - warmup_started
    if args.compile:
        LOGGER.info(f"  {label}: compile + warmup took {warmup_sec:.1f}s (excluded from timings)")

    gradient = GradientEstimator(model, args.gsnr_chunks, batch_size=args.gsnr_samples)
    initial = diagnose(model, data, pad, causal, gradient, 0)
    curve: list[tuple[int, float, float]] = []
    elapsed, window_start = 0.0, None
    loss_sum = torch.zeros((), dtype=torch.float32, device=DEVICE)
    loss_count, grad_totals, weight_totals, update_totals = 0, {}, {}, {}
    # Mirror loss_sum/loss_count: accumulated on device, resolved once per
    # evaluation, so per-step clipping telemetry adds no per-step sync.
    clip_stats = ClipStats(args.grad_clip)
    parameters: dict[str, float] = {}
    gap = float("nan")
    diag_index = 0

    # walltime is anchored so that every variant's first point sits at the same
    # instant; TensorBoard's RELATIVE x-axis then reads directly as seconds of
    # training compute, giving loss-vs-wall-clock overlaid for free. Eval time is
    # excluded, so the axis is honest about compute rather than about this script.
    anchor = time.time()

    # tqdm advances on the generator's next(), i.e. before the body runs, so the
    # bar's own work lands outside the timed window below and does not inflate
    # the wall-clock figures this script exists to compare.
    stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
    progress = tqdm(range(1, args.steps + 1), total=args.steps,
                    desc=f"\033[95m{stamp}\033[0m - \033[94mINFO\033[0m - "
                         f"\033[96m{LOGGER.name}\033[0m - \033[93m{label}")

    # Optimizer-bound hooks (e.g. buffers refreshed after every step) go on the
    # eager module, which shares parameters with the compiled wrapper.
    register_hooks = getattr(model, "register_hooks", None)
    if callable(register_hooks):
        register_hooks(optimiser)
    for step in progress:
        # The clock runs per evaluation window rather than per step. A device
        # sync around every step would serialise the CPU against the GPU roughly
        # `steps` times, which both slows the run down and inflates the very
        # number being measured; one sync per window costs the same accuracy at
        # a fraction of the stalls. Evaluation happens with the clock stopped, so
        # `elapsed` stays pure training compute either way.
        if window_start is None:
            sync()
            window_start = time.perf_counter()
        evaluating = step % args.eval_every == 0 or step == args.steps

        optimiser.zero_grad(set_to_none=True)
        loss = forward_backward(train.items[data.schedule[step - 1]])
        if args.amp:
            scaler.unscale_(optimiser)
        # Snapshotted where a training run snapshots: after unscale_, so the
        # numbers are true gradients rather than loss-scaled ones, and before
        # clipping, so they describe the gradient the step produced rather than
        # the one --grad-clip allowed through. Only on steps that will be logged:
        # once per evaluation here, once per --log-every window in training.
        if evaluating:
            grad_totals = gradient_norms(model)
            weight_totals = weight_norms(model)
            gain_totals = norm_gains(model)
            before_step = snapshot_parameters(model)
        # clip_grad_norm_ returns the pre-clip total norm it measured. It runs
        # every step regardless, so taking the return is free -- and it is the
        # only way to see how OFTEN clipping fires, which the every-evaluation
        # gradient snapshot above cannot show.
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        clip_stats.record(total_norm)
        scaler.step(optimiser)
        if evaluating:
            update_totals = update_norms(model, before_step)
            del before_step
        scaler.update()
        scheduler.step()
        # Accumulated on device: reading the loss every step would reintroduce
        # exactly the per-step sync the windowed clock above exists to avoid.
        loss_sum += loss
        loss_count += 1

        if evaluating:
            sync()
            elapsed += time.perf_counter() - window_start
            window_start = None

            val_loss = validate(model, val, pad, causal, args.amp, accum)
            train_loss = (loss_sum / max(loss_count, 1)).item()
            window_steps = max(loss_count, 1)
            loss_sum.zero_()
            loss_count = 0
            gap = val_loss - train_loss
            curve.append((step, elapsed, val_loss))
            walltime = anchor + elapsed

            writer.add_scalar("loss/val", val_loss, step, walltime=walltime)
            writer.add_scalar("loss/train", train_loss, step, walltime=walltime)
            writer.add_scalar("loss/gap", gap, step, walltime=walltime)
            if aux_seen:
                writer.add_scalar("loss/aux", (aux_sum / window_steps).item(), step, walltime=walltime)
                aux_sum.zero_()
            writer.add_scalar("optim/lr", scheduler.get_last_lr()[0], step, walltime=walltime)
            # Accumulated on device across the window, exactly like loss_sum above.
            # grad_raw is what --grad-clip acted against and clip_frac how often it
            # acted -- at clip_frac ~ 1 the effective learning rate is not the one on
            # optim/lr -- both over the steps AMP did not skip; skip_frac counts those.
            for tag, value in clip_stats.resolve().items():
                writer.add_scalar(tag, value, step, walltime=walltime)
            if args.amp:
                writer.add_scalar("optim/grad_scale", scaler.get_scale(), step, walltime=walltime)

            # param/* is the tree a training run writes, from the same code, so a
            # variant's trace reads against a real run's without translating anything.
            # param/rms_norm/* is the same decomposition of the weights themselves,
            # and exists so param/update_ratio/* can be formed: rms(step update) / rms(weight)
            # is the scale-free number that says whether a component is learning
            # too fast or has stopped, which neither half tells you alone.
            parameters = resolve_parameters(grad_totals, weight_totals, update_totals, gain_totals)
            for tag, value in parameters.items():
                writer.add_scalar(tag, value, step, walltime=walltime)
            # Cumulative averages over `elapsed`, so ms/step and elapsed seconds
            # would be this curve rescaled; the RELATIVE x-axis already shows the
            # latter, since walltime = anchor + elapsed.
            writer.add_scalar("perf/tokens_per_sec",
                              train.total_inputs / len(train) * step / max(elapsed, 1e-9),
                              step, walltime=walltime)
            # Achieved throughput, against which the device's peak is the yardstick.
            # tok/s says how fast an arm moves data; this says how much of the
            # machine it is using to do it, and the two come apart exactly where
            # the interesting answer is -- an arm can trail on tok/s because it
            # does more arithmetic per token, or because it is launch-bound and
            # leaving the device idle, and only this number tells them apart.
            writer.add_scalar("perf/tflops",
                              flops_per_step * step / max(elapsed, 1e-9) / 1e12,
                              step, walltime=walltime)
            # No peak-memory curve: the peak stats are reset once, before warmup,
            # and every batch has the same shape, so it would sit at its final
            # value from the first step. That value goes to summary.json and HPARAMS.

            collapse = None
            # Tracked over training, not just start/end: representation collapse
            # is a trajectory, and the depth profile is the thing to compare.
            if diag_index % args.diag_every == 0 or step == args.steps:
                diagnostics = diagnose(model, data, pad, causal, gradient, step)
                for tag, value in diagnostics.items():
                    writer.add_scalar(tag, value, step, walltime=walltime)
                collapse = diagnostics.get("stream/collapse/mean")
            diag_index += 1

            postfix = {"train": f"{train_loss:6.3f}", "val": f"{val_loss:6.3f}",
                       "sec": f"{elapsed:6.1f}"}
            if collapse is not None:
                postfix["collapse"] = f"{collapse:5.3f}"
            progress.set_postfix(postfix)

    progress.close()

    final = diagnose(model, data, pad, causal, gradient, args.steps)
    peak_mb = (torch.cuda.max_memory_allocated(DEVICE) / 1024 ** 2) if DEVICE.type == "cuda" else 0.0
    # Over steps, which every arm shares by construction, so this one is
    # comparable as it stands. The seconds-axis area is NOT computed here: it is
    # only meaningful against a budget every variant reached, and that is not
    # known until they have all run, so report() derives it from `curve`.
    aulc_steps = aulc(curve, 0)

    # HPARAMS: what a sweep is actually for. The text tags above render one
    # variant's config as a blob you can read; this renders every variant as a
    # row you can SORT by outcome and filter by setting, which is the difference
    # between reading k*spread*tau_rel charts and reading one table. run_name="."
    # writes into this variant's own directory -- the default mints a timestamped
    # subdirectory, which TensorBoard then shows as a phantom run.
    writer.add_hparams(
        hparams(variant, config, args),
        {"hparam/loss_val": curve[-1][2] if curve else float("nan"),
         "hparam/loss_aulc": aulc_steps,
         "hparam/tokens_per_sec": train.total_inputs / len(train) * args.steps / max(elapsed, 1e-9),
         "hparam/peak_mem_mb": peak_mb},
        run_name=".")

    writer.close()

    return {
        "label": label,
        "model": variant.model,
        "overrides": overrides,
        "training": variant.training,
        "config": config.to_dict(),
        "data_fingerprint": observed,
        "attn_params": attn_params,
        "total_params": total_params,
        "census": census,
        "tflops": flops_per_step * args.steps / max(elapsed, 1e-9) / 1e12,
        "curve": curve,
        "aulc": aulc_steps,
        "gap": gap,
        "sec": elapsed,
        "warmup_sec": warmup_sec,
        "peak_mb": peak_mb,
        "tokens_per_sec": train.total_inputs / len(train) * args.steps / max(elapsed, 1e-9),
        "collapse_start": layer_profile(initial, "stream/collapse"),
        "collapse_end": layer_profile(final, "stream/collapse"),
        "diagnostics": final,
        "param_norms": parameters,
    }


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def report(results: dict[str, dict], args, run_dir: str, fingerprint: str) -> None:
    # Both name columns are left-aligned, so each carries its own two-space gutter;
    # the numeric columns that follow are right-aligned and bring their own.
    width = max(max((len(label) for label in results), default=7), 7) + 2
    # The class each arm actually trained gets a column of its own, always -- also
    # when every arm shares one. A table of numbers that does not say what was
    # trained is a table that gets pasted somewhere and misread later.
    model_width = max(max((len(r["model"]) for r in results.values()), default=5), 5) + 2
    # Summed from the numeric column widths below rather than restated at each
    # separator: the three copies of this arithmetic had drifted 12 characters
    # short of the row they were meant to underline.
    columns = width + model_width + 13 + 12 + 11 + 9 + 12 + 9 + 9 + 14 + 8 + 8 + 10 + 10
    rule = "=" * columns
    base = args.base_config

    print("\n" + rule)
    print(f"Short-run comparison: {args.steps} steps, embed_dim={base['embed_dim']}, "
          f"heads={base['heads']}, n_decoders={base['n_decoders']}, seq_len={base['seq_len']}")
    print(rule)

    # The first variant is the reference. Absolute val loss at a few hundred
    # steps says almost nothing on its own; what the run can actually resolve is
    # the DIFFERENCE against a known-good baseline trained on the same batches
    # from the same seed, so that is what gets a column.
    baseline = results[next(iter(results))]
    # The wall-clock the SLOWEST variant needed is the only budget every variant
    # actually reached, so an iso-compute comparison has to be made there.
    budget = min(r["curve"][-1][1] for r in results.values())
    precision = 0 if budget >= 10 else 1

    print(f"\n{'variant':{width}s}{'model':{model_width}s}{'attn params':>13}{'params':>12}"
          f"{'final val':>11}{'d base':>9}{'val @ %.*fs' % (precision, budget):>12}"
          f"{'gap':>9}{'aulc':>9}{'aulc @ %.*fs' % (precision, budget):>14}{'sec':>8}"
          f"{'x base':>8}{'tok/s':>10}{'peak MB':>10}")
    print("-" * columns)
    for label, r in results.items():
        within = [point for point in r["curve"] if point[1] <= budget] or r["curve"][:1]
        delta = r["curve"][-1][2] - baseline["curve"][-1][2]
        speed = baseline["sec"] / max(r["sec"], 1e-9)
        print(f"{label:{width}s}{r['model']:{model_width}s}{r['attn_params']:>13}"
              f"{r['total_params']:>12}"
              f"{r['curve'][-1][2]:>11.4f}{delta:>+9.4f}{within[-1][2]:>12.4f}"
              f"{r['gap']:>9.4f}{r['aulc']:>9.4f}{aulc(r['curve'], 1, budget):>14.4f}"
              f"{r['sec']:>8.1f}{speed:>8.2f}{r['tokens_per_sec']:>10.0f}{r['peak_mb']:>10.0f}")
    print(f"\n  d base < 0 is better than {baseline['label']}; x base > 1 is faster than it.")
    print("  aulc is the mean val loss over the whole run, i.e. the area under the loss curve:")
    print("  lower means an arm was ahead THROUGHOUT, not only at the evaluation that happened")
    print(f"  to be last. 'aulc @' integrates against seconds rather than steps, cut at "
          f"{budget:.{precision}f}s so")
    print("  every arm is scored over a span it reached -- learning per unit of compute.")
    print("  Read both WITH final val, not instead of it: the area is weighted toward early")
    print("  training, so disagreement means the arms differ in convergence speed, not endpoint.")
    print("  gap is final val minus final train loss. Wider than the baseline's is an arm buying")
    print("  its win by fitting the batch list harder rather than by learning -- check it against")
    print("  'params' before crediting the architecture. The train side is a window mean taken in")
    print("  training mode, so compare gaps BETWEEN arms and watch loss/gap move; the absolute")
    print("  value reads low, and early in a run it can be negative.")
    print(f"  all variants verified against data fingerprint {fingerprint}: same batches,")
    print(f"  same order, same validation set.")
    if len({r["model"] for r in results.values()}) > 1:
        print("  the arms are different model CLASSES: the header describes the shared config")
        print("  base only, and 'params' is the capacity axis to read 'd base' against -- an")
        print("  architecture that wins while holding more parameters has not won yet.")

    print("\nper-layer token similarity after each block (mean pairwise cosine; -> 1 means collapsed)")
    print("-" * columns)
    for label, r in results.items():
        if not r["collapse_start"] and not r["collapse_end"]:
            print(f"{label:{width}s} no blocks (zero-block arm)")
            continue
        start = " ".join(f"{value:5.2f}" for value in r["collapse_start"])
        end = " ".join(f"{value:5.2f}" for value in r["collapse_end"])
        print(f"{label:{width}s} init [{start} ]   trained [{end} ]")

    print(rule)
    print(f"\ntensorboard --logdir {run_dir}")
    print("  loss/*, stream/*, attn/*, ffn/*, param/* and perf/* carry the same tag in every")
    print("  run, so each chart overlays them all. attn/* and ffn/* hold the same three measurements")
    print("  per sublayer, so reading them side by side says which branch drove the block.")
    print("  Switch the x-axis to RELATIVE for loss against seconds of training compute")
    print("  rather than steps.")
    print("  TEXT holds ModelConfig, ComparisonConfig, Variant, Environment and ModelCensus per")
    print("  run, so a chart reads back to the class, overrides, commit, parameter breakdown and")
    print("  measured FLOPs that produced it. perf/tflops is achieved throughput against the")
    print("  device's peak: read it beside tok/s to tell an arm that does more arithmetic per")
    print("  token apart from one that is leaving the device idle.")

    summary = os.path.join(run_dir, "summary.json")
    with open(summary, "w", encoding="utf-8") as handle:
        # `variants` holds resolved classes; it is re-emitted below as the strings it
        # was parsed from, which is what another run can be reproduced from.
        json.dump({"env": ENV,
                   "args": {k: v for k, v in vars(args).items()
                            if k not in ("base_config", "variants")},
                   "base_config": args.base_config,
                   "variants": [{"label": v.label, "model": v.model, "overrides": v.overrides,
                                 "training": v.training}
                                for v in args.variants],
                   "data_fingerprint": fingerprint,
                   "results": results}, handle, indent=2, default=str)
    print(f"\nmachine-readable summary: {summary}")


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--tokenizer", default="tokenizers/amharic-bpe-tokenizer-25k.model")
    parser.add_argument("--training-data", default="data/pretraining/train.jsonl")
    parser.add_argument("--validation-data", default="data/pretraining/val.jsonl")
    parser.add_argument("--variant", action="append", metavar="NAME:key=value,...",
                        help="A variant to train, as a name plus ModelConfig overrides, e.g. "
                             "'wide:heads=16'. Repeatable, and the FIRST one is the baseline the "
                             "rest are reported against. Any ModelConfig field is settable, so an "
                             "ablation needs no code change; 'model=<module.Class>' additionally "
                             "trains a DIFFERENT architecture in that arm, e.g. "
                             "'flat:model=model2.GPTWide'. Per-arm training settings ("
                             f"{', '.join(TRAINING_KEYS)}) are accepted too, e.g. "
                             "'hot:lr=0.002'. With none given the run trains only "
                             f"the baseline (default: {'; '.join(DEFAULT_VARIANTS)})")
    parser.add_argument("--model", default=DEFAULT_MODEL, metavar="module.Class",
                        help="Model class for variants that do not name one themselves. Any "
                             "importable nn.Module subclass taking a ModelConfig; a bare name "
                             f"is looked up in model.py (default: {DEFAULT_MODEL})")
    parser.add_argument("--config", default="", metavar="key=value,...",
                        help="ModelConfig overrides applied to EVERY variant, on top of the "
                             "flags below and underneath each variant's own overrides. Accepts "
                             "'model=' too, as an alias for --model")

    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Sequences per optimiser step (default: 8)")
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Split every --batch-size batch into this many micro-batches, run "
                             "one at a time and accumulated into one optimiser step. Must divide "
                             "--batch-size. Saves memory only: data, order and per-step numbers "
                             "are unchanged (default: 1)")
    parser.add_argument("--max-samples", type=int, default=10000,
                        help="Cap on training samples drawn from the corpus (0 = all)")
    parser.add_argument("--val-samples", type=int, default=512,
                        help="Validation set size in SAMPLES. Sizing it in batches "
                             "instead would silently rescale the val set whenever "
                             "--batch-size changed, so runs at different batch sizes "
                             "would not be measuring the same thing (default: 512)")
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader workers used while materialising the fixed batch "
                             "lists. Only affects startup; training reads from memory")

    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--n-decoders", type=int, default=3)
    parser.add_argument("--ff-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.98)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-frac", type=float, default=0.1,
                        help="Fraction of --steps spent in linear LR warmup (default: 0.1)")
    parser.add_argument("--warmup-steps", type=int, default=3,
                        help="Untimed forward/backward passes before the clock starts, to pay "
                             "for kernel autotuning and compilation once (default: 3)")
    parser.add_argument("--seed", type=int, default=4321)

    parser.add_argument("--diag-samples", type=int, default=8,
                        help="Sequences used for the per-layer diagnostics, taken from the head "
                             "of the first validation batch and so capped at --batch-size. Bounds "
                             "diagnostic memory independently of the training batch (default: 8)")
    parser.add_argument("--gsnr-samples", type=int, default=64,
                        help="Sequences per param/gsnr/* and optim/noise_scale measurement: the "
                             "next ones in the training schedule, split into --gsnr-chunks chunks "
                             "and run one chunk at a time, so memory follows the chunk size "
                             "(default: 64)")
    parser.add_argument("--gsnr-chunks", type=int, default=8,
                        help="Chunks each --gsnr-samples measurement is split into for "
                             "param/gsnr/* and optim/noise_scale; < 2 disables them. Capped at "
                             "--gsnr-samples (default: 8)")
    parser.add_argument("--diag-every", type=int, default=1,
                        help="Run the per-layer diagnostics every Nth evaluation. The final "
                             "step is always diagnosed (default: 1)")

    parser.add_argument("--tb-log-dir", type=str, default="logs",
                        help="TensorBoard root; each comparison gets a timestamped "
                             "subdirectory holding one run per variant")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Name for this comparison (default: attn-compare-<timestamp>)")

    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False,
                        help="Compile each variant with torch.compile. Compilation happens "
                             "during warmup and is excluded from the reported timings "
                             "(default: disabled)")
    parser.add_argument("--compile-mode", type=str, default="default",
                        choices=["default", "reduce-overhead", "max-autotune",
                                 "max-autotune-no-cudagraphs"],
                        help="torch.compile mode when --compile is set (default: 'default')")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                        help="Mixed precision (default: on when the device supports it, "
                             "matching train.py)")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="Allow TF32 matmuls on CUDA. Applies to every variant equally "
                             "(default: enabled)")
    parser.add_argument("--fused", action=argparse.BooleanOptionalAction, default=True,
                        help="Fused AdamW on CUDA (default: enabled)")
    parser.add_argument("--preload", choices=["auto", "on", "off"], default="auto",
                        help="Hold the fixed batch lists in device memory, removing the "
                             "host-to-device copy from every timed step. 'auto' preloads when "
                             "they fit under --preload-limit-mb (default: auto)")
    parser.add_argument("--preload-limit-mb", type=int, default=2048)

    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.grad_accum_steps < 1 or args.batch_size % args.grad_accum_steps:
        parser.error(f"--grad-accum-steps {args.grad_accum_steps} must be at least 1 and divide "
                     f"--batch-size {args.batch_size}")
    args.eval_every = max(1, min(args.eval_every, args.steps))
    if args.amp is None:
        args.amp = MIXED_PRECISION_ENABLED
    if args.amp and not MIXED_PRECISION_ENABLED:
        parser.error(f"--amp requested but autocast is unavailable on device '{DEVICE.type}'")

    # Precedence: flag defaults < --config < per-variant overrides. The flags
    # cover the fields a sweep changes constantly; --config reaches the rest.
    args.base_config = dict(embed_dim=args.embed_dim, heads=args.heads,
                            n_decoders=args.n_decoders, ff_dim=args.ff_dim,
                            seq_len=args.seq_len, dropout=args.dropout)
    try:
        # --config is typed against whichever architecture ends up the default,
        # since that is the one every variant inherits from unless it names its
        # own. A field only that architecture defines is therefore settable here
        # and lands in base_config for the arms that can read it.
        shared, shared_training, shared_model = parse_overrides(args.config, args.model)
        args.base_config.update(shared)
        # Training keys in --config are just another spelling of their flags.
        for key, value in shared_training.items():
            setattr(args, key, value)
        # --config model=... is the same knob as --model, so an explicit --model wins
        # and otherwise either spelling sets the default the variants inherit.
        args.model = args.model if args.model != DEFAULT_MODEL else (shared_model or args.model)
        args.variants = [parse_variant(v, args.model)
                         for v in (args.variant or DEFAULT_VARIANTS)]
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))

    names = [variant.label for variant in args.variants]
    if len(set(names)) != len(names):
        parser.error(f"duplicate variant names: {names}")
    return args


def main() -> None:
    args = parse_args()

    if DEVICE.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32

    tokenizer = spm.SentencePieceProcessor()
    tokenizer.LoadFromFile(args.tokenizer)
    args.base_config["vocab_size"] = tokenizer.vocab_size()

    train_data = TextStreamDataset(args.training_data, tokenizer, args.seq_len, args.workers)
    val_data = TextStreamDataset(args.validation_data, tokenizer, args.seq_len, args.workers)
    pad = train_data.pad_token

    pool = (min(args.max_samples, len(train_data)) if args.max_samples else len(train_data)) // args.batch_size
    if pool < 1:
        raise SystemExit(f"--max-samples {args.max_samples} yields no full batch at "
                         f"--batch-size {args.batch_size}")
    train = materialise(train_data, args.batch_size, args.max_samples, min(pool, args.steps),
                        args.seed, pad, "materialising train batches")
    val = materialise(val_data, args.batch_size, args.val_samples,
                      max(1, math.ceil(args.val_samples / args.batch_size)),
                      args.seed, pad, "materialising val batches")
    if not len(train) or not len(val):
        raise SystemExit("no batches materialised -- check --training-data / --validation-data")

    # Both lists are fixed and reused every step of every variant, so paying the
    # host-to-device copy once beats paying it steps * variants times. When they
    # do not fit, page-locked memory at least lets the per-step copy overlap.
    footprint = train.bytes() + val.bytes()
    preload = (args.preload == "on"
               or (args.preload == "auto" and footprint <= args.preload_limit_mb * 1024 ** 2))
    if DEVICE.type == "cuda":
        for batches in (train, val):
            batches.to(DEVICE) if preload else batches.pin()

    causal = get_causal_mask(args.seq_len).unsqueeze(0).to(DEVICE)   # (1, 1, SEQ_LEN, SEQ_LEN)
    data = DataPlan(train, val, val.items[0][0][:args.diag_samples].to(DEVICE, non_blocking=True),
                    args.steps)
    fingerprint = data.fingerprint()

    # steps * batch_size presentations drawn from a fixed pool of batches, so the
    # data is cycled. This ratio decides whether the run measures generalisation
    # or memorisation, and it is easy to set up by accident: --steps 4000 at
    # --batch-size 32 against --max-samples 10000 is 12.8 passes over the corpus,
    # deep enough into the overfitting regime that the higher-capacity variant
    # loses on val while matching on train.
    epochs = args.steps / pool
    LOGGER.info(f"{len(train)} train batches materialised of {pool} available "
                f"({args.max_samples or 'all'} sample cap, corpus has {len(train_data)}), "
                f"{len(val)} val batches, vocab {args.base_config['vocab_size']}")
    LOGGER.info(f"validation: {len(val) * args.batch_size} samples, {val.total_labels} scored "
                f"tokens -- differences much below ~0.05 nats are not resolvable at this size")
    LOGGER.info(f"{args.steps} steps x batch {args.batch_size} = {args.steps * args.batch_size} "
                f"presentations over {pool * args.batch_size} samples -> {epochs:.1f} epochs")
    if args.grad_accum_steps > 1:
        LOGGER.info(f"gradient accumulation: {args.grad_accum_steps} micro-batches of "
                    f"{args.batch_size // args.grad_accum_steps} per step")
    if epochs > 3:
        LOGGER.warning(f"{epochs:.1f} passes over the same data -- every variant will "
                       "overfit, which flatters whichever has less effective capacity. "
                       "Raise --max-samples or lower --steps to compare generalisation, "
                       "or watch loss/gap to see which arm gets there first.")
    LOGGER.info(f"device {DEVICE} "
                f"({torch.cuda.get_device_name(DEVICE) if DEVICE.type == 'cuda' else 'cpu'}), "
                f"mixed precision {'on' if args.amp else 'off'}, "
                f"compile {args.compile_mode if args.compile else 'off'}, "
                f"batches {'preloaded' if preload else 'streamed'} ({footprint / 1024 ** 2:.0f} MiB)")
    described = []
    for variant in args.variants:
        described.append(f"{variant.label} = {variant.model} ({describe(variant)})")
    LOGGER.info(f"variants: {'; '.join(described)}")
    if len(args.variants) == 1:
        LOGGER.warning("only one variant -- this trains a baseline and compares it to itself. "
                       "Add arms with --variant NAME:field=value or "
                       "--variant NAME:model=module.Class (repeatable); "
                       f"settable fields: {', '.join(sorted(ModelConfig().to_dict()))}")
    LOGGER.info(f"data fingerprint {fingerprint} -- {len(data.schedule)} scheduled steps over "
                f"{len(train)} batches; every variant re-checks this before training")

    run_dir = os.path.join(args.tb_log_dir,
                           args.run_name or f"attn-compare-{datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(run_dir, exist_ok=True)

    results = {}
    for variant in args.variants:
        results[variant.label] = run(variant, args, data, fingerprint, pad, causal, run_dir)

    report(results, args, run_dir, fingerprint)


if __name__ == "__main__":
    main()

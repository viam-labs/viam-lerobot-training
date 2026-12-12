"""Curated lerobot-train defaults per policy, and the merge that builds the final flag list.

Order of precedence, lowest first: fixed flags, curated defaults, --pretrained / --steps /
--batch_size, then --extra. Flags are a dict keyed by flag name, so a later source replaces an
earlier one instead of passing the flag twice (draccus would take the last, but logs and
train_metadata.json should show one value).
"""

from __future__ import annotations

import logging

logger = logging.getLogger("lerobot-training")

DATASET_REPO_ID = "viam/dataset"  # the converter and lerobot-train must agree on it

# Every run holds out episodes and reports eval_loss: Viam charts it next to the train loss.
# eval_steps is the eval interval in steps (lerobot_train: `step % cfg.eval_steps == 0`).
FIXED = {
    "--policy.push_to_hub": "false",
    "--trackio.enable": "true",  # constructs the logger model.launch swaps for ViamLogger
    "--dataset.eval_split": "0.1",
    "--eval_steps": "1000",
    "--log_freq": "100",
    "--checkpoint_format": "safetensors",  # package.py copies safetensors; never DCP shards
}

_COSMOS3 = {
    "--policy.load_action_modules": "false",  # base action modules are untrained (cosmos3.mdx:75)
    "--policy.gradient_checkpointing": "true",
    "--accelerator.mixed_precision": "bf16",
    "--eval_steps": "5000",  # full fine-tune: see pi0
}

# evo1 is deliberately not curated: its docs (evo1.mdx) are a two-stage recipe (stage1 from
# --policy.type=evo1, then stage2 from the stage1 output) with no released LeRobot-format base
# checkpoint. Use policy=evo1 plus --extra for it.
# VLA bases use --policy.type + --policy.pretrained_path, never --policy.path: path keeps the base's
# input_features (e.g. smolvla camera1..3), pretrained_path takes them from the dataset
# (pi05.mdx:233-239). pretrained_path starts from class defaults, so the fields where a base's
# config.json differs from them (architecture / preprocessing) are pinned explicitly below.
CURATED: dict[str, dict[str, str]] = {
    # Every ACT parameter gets a gradient, so DDP's per-step unused-parameter search is wasted work:
    # 6% more samples/s on 2 GPUs, same eval loss. A policy with unused parameters fails loudly at step 1.
    "act": {"--policy.type": "act", "--accelerator.ddp.find_unused_parameters": "false"},
    "diffusion": {"--policy.type": "diffusion"},
    "smolvla": {
        "--policy.type": "smolvla",
        "--policy.pretrained_path": "lerobot/smolvla_base",
        "--policy.pad_language_to": "max_length",  # smolvla_base stores max_length; class default is longest
        # smolvla_base stores true; it builds the VLM in bfloat16 (smolvlm_with_expert.py:91-95). false would build
        # an fp32 VLM. The SmolVLM2 download it triggers is pre-cached in the training image (container/Dockerfile).
        "--policy.load_vlm_weights": "true",
    },
    # Full fine-tunes write big checkpoints, and checkpoint=best saves at every eval: evaluate less often.
    "pi0": {"--policy.type": "pi0", "--policy.pretrained_path": "lerobot/pi0_base", "--eval_steps": "5000"},
    # LoRA: a full pi05 fine-tune does not fit one 40 GB GPU. package.py merges the adapter.
    # r=32 with the default lora_alpha (8) scales the adapter by 0.25 and trains ~2.7M params at the full
    # fine-tune lr; alpha=r and the LoRA lr (10x the base 2.5e-5) fix that
    # (decay_lr raised from 2.5e-6 to 2.5e-5).
    # chunk_size/n_action_steps 20 is 2 s at 10 Hz, our ACT horizon (LeRobot's LIBERO recipe is 50/10).
    "pi05": {
        "--policy.type": "pi05",
        "--policy.pretrained_path": "lerobot/pi05_base",
        "--peft.method_type": "LORA",
        "--peft.r": "32",
        "--peft.lora_alpha": "32",
        "--policy.optimizer_lr": "2.5e-4",
        "--policy.scheduler_decay_lr": "2.5e-5",
        "--policy.chunk_size": "20",
        "--policy.n_action_steps": "20",
        # The config defaults to float32 with checkpointing off: a LoRA run then OOMs a 40 GB A100 even at
        # batch 16 per device. LeRobot's own pi05 recipe sets both (pi05.mdx).
        "--policy.dtype": "bfloat16",
        "--policy.gradient_checkpointing": "true",
    },
    # Nano is 16.5B params: 80 GB GPUs (LoRA at batch 4 needs 64 GB). train_flags warns.
    "cosmos3": {"--policy.type": "cosmos3_nano", "--policy.pretrained_path": "lerobot/Cosmos3-Nano", **_COSMOS3},
    # LoRA (cosmos3.mdx recipe): a full fine-tune measures 47 GB at batch 32 on 80 GB, over our 40 GB.
    # use_state is off by default, so an absolute-pose policy would never see the state. A dict flag
    # replaces the whole default mapping, so all three keys are given (VISUAL/ACTION as the defaults).
    # chunk_size must be a multiple of the VAE temporal compression (4).
    # Doc recipe items not adopted: EMA (--ema.type=power --ema.sigma_rel=0.1: packaging would need to
    # package pretrained_model_ema/) and --tf32=false.
    "cosmos3_edge": {
        "--policy.type": "cosmos3_edge",
        "--policy.pretrained_path": "lerobot/Cosmos3-Edge",
        **_COSMOS3,
        "--peft.method_type": "LORA",
        "--peft.r": "16",
        "--peft.lora_alpha": "32",
        "--policy.optimizer_lr": "5e-4",
        "--policy.optimizer_weight_decay": "0",
        "--policy.use_state": "true",
        "--policy.normalization_mapping": '{"VISUAL":"IDENTITY","STATE":"QUANTILES","ACTION":"QUANTILES"}',
        "--policy.num_inference_steps": "10",
        "--policy.chunk_size": "16",
        "--policy.n_action_steps": "16",
    },
    # GR00T N1.7: the base (nvidia/GR00T-N1.7-3B) is --policy.base_model_path, which defaults to it, not
    # pretrained_path (a raw NVIDIA checkpoint has no LeRobot `type`). LeRobot's defaults freeze the LLM and
    # vision tower and tune projector + action head, the Isaac-GR00T fine-tune recipe. GR00T normalizes
    # state/action itself (q01/q99 per embodiment). Native horizon 40 (4 s at 10 Hz); chunk_size crops it.
    "groot": {
        "--policy.type": "groot",
        "--policy.chunk_size": "16",
        "--policy.n_action_steps": "16",
        # The default keeps all 3B parameters in float32 (the native recipe, for 80 GB GPUs): the first
        # optimizer step then OOMs a 40 GB A100 at 37 GB. bfloat16 parameters halve weights, grads and Adam state.
        "--policy.dtype": "bfloat16",
        "--steps": "20000",
        "--eval_steps": "5000",  # full fine-tune of a 3B model: see pi0
    },
}

COSMOS3 = ("cosmos3", "cosmos3_edge")

# Denoising / flow-matching losses: sampled at random noise levels, a weak model-selection signal.
GENERATIVE = {"diffusion", "smolvla", "pi0", "pi05", "cosmos3", "cosmos3_edge", "groot"}

BASE_FLAGS = ("--policy.path", "--policy.pretrained_path")


def _as_dict(flags: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    key = None
    for f in flags:
        if f.startswith("--"):
            key, eq, value = f.partition("=")
            out[key] = value if eq else None  # a bare `--foo` stays bare unless a value follows
        elif key is not None and out[key] is None:
            out[key] = f  # `--k v`
        else:
            out[f] = None
    return out


def _value(flags: list[str], key: str) -> str | None:
    """A flag's value in a rendered list (_as_dict already folded `--k v` into `--k=v`)."""
    for f in flags:
        if f.startswith(key + "="):
            return f.partition("=")[2]
    return None


def train_flags(args, *, dataset_root, output_dir, warn=True) -> list[str]:
    flags = {
        **FIXED,
        "--dataset.repo_id": DATASET_REPO_ID,
        "--dataset.root": str(dataset_root),
        "--output_dir": str(output_dir),
        **CURATED.get(args.policy, {"--policy.type": args.policy}),
    }
    if args.pretrained:
        base = next((k for k in BASE_FLAGS if k in flags), "--policy.pretrained_path")
        flags[base] = args.pretrained
    if args.steps is not None:
        flags["--steps"] = str(args.steps)
        if "--eval_steps" in CURATED.get(args.policy, {}):  # a short run still logs eval loss
            flags["--eval_steps"] = str(min(int(flags["--eval_steps"]), max(1, args.steps // 5)))
    if args.batch_size is not None:
        flags["--batch_size"] = str(args.batch_size)
    extra = _as_dict(args.extra)
    flags.update(extra)
    if args.policy in COSMOS3:
        # The LR decays to zero at scheduler_decay_steps (default 16k) after a 500-step warmup, but LeRobot's
        # default run is 100k steps: tie both to the effective steps (--steps, or from extra), and default
        # steps to the doc's LoRA recipe length (cosmos3.mdx:305).
        if "--steps" not in flags:
            flags["--steps"] = "16000"
            if warn:
                logger.info("cosmos3: no steps given, defaulting to --steps=16000 (the doc's LoRA recipe)")
        steps = int(flags["--steps"])
        if "--policy.scheduler_decay_steps" not in extra:
            flags["--policy.scheduler_decay_steps"] = str(steps)
        if "--policy.scheduler_warmup_steps" not in extra:
            flags["--policy.scheduler_warmup_steps"] = str(min(500, steps // 10))
    if warn and args.policy == "cosmos3":
        logger.warning("cosmos3 (Nano) needs 80 GB GPUs; use cosmos3_edge on 40 GB")
    out = [k if v is None else f"{k}={v}" for k, v in flags.items()]
    if warn and args.early_stop_patience > 0 and args.policy in GENERATIVE:
        logger.warning("early stopping on eval loss is a weak signal for %s: its loss is sampled at random noise "
                       "levels or timesteps, and its minimum can come very early; judge by rollouts", args.policy)
    if args.checkpoint == "best" or args.early_stop_patience > 0:
        # Eval picks the checkpoint, so save wherever it evaluates (eval runs first, then save).
        evals = _value(out, "--eval_steps")
        saves = _value(out, "--save_freq")
        if saves is None and evals is not None:
            out.append(f"--save_freq={evals}")
        elif saves is not None and evals is not None and evals.isdigit() and saves.isdigit() \
                and int(saves) > 0 and int(evals) % int(saves) and warn:
            logger.warning("--eval_steps=%s is not a multiple of --save_freq=%s: the best checkpoint can only "
                           "come from steps that have both a save and an eval", evals, saves)
    return out

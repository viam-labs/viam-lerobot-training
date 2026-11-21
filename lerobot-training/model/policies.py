"""Curated lerobot-train defaults per policy, and the merge that builds the final flag list.

Order of precedence, lowest first: fixed flags, curated defaults, --pretrained / --steps /
--batch_size, then --extra. Flags are a dict keyed by flag name, so a later source replaces an
earlier one instead of passing the flag twice (draccus would take the last, but logs and
train_metadata.json should show one value).
"""

from __future__ import annotations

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
}

# evo1 is deliberately not curated: its docs (evo1.mdx) are a two-stage recipe (stage1 from
# --policy.type=evo1, then stage2 from the stage1 output) with no released LeRobot-format base
# checkpoint. Use policy=evo1 plus --extra for it.
# VLA bases use --policy.type + --policy.pretrained_path, never --policy.path: path keeps the base's
# input_features (e.g. smolvla camera1..3), pretrained_path takes them from the dataset
# (pi05.mdx:233-239). pretrained_path starts from class defaults, so the fields where a base's
# config.json differs from them (architecture / preprocessing) are pinned explicitly below.
CURATED: dict[str, dict[str, str]] = {
    "act": {"--policy.type": "act"},
    "diffusion": {"--policy.type": "diffusion"},
    "smolvla": {
        "--policy.type": "smolvla",
        "--policy.pretrained_path": "lerobot/smolvla_base",
        "--policy.pad_language_to": "max_length",  # smolvla_base stores max_length; class default is longest
        # smolvla_base stores true; it builds the VLM in bfloat16 (smolvlm_with_expert.py:91-95). false would build
        # an fp32 VLM. The SmolVLM2 download it triggers is pre-cached in the training image (container/Dockerfile).
        "--policy.load_vlm_weights": "true",
    },
    "pi0": {"--policy.type": "pi0", "--policy.pretrained_path": "lerobot/pi0_base"},
    # LoRA: a full pi05 fine-tune does not fit one 40 GB GPU. package.py merges the adapter.
    "pi05": {
        "--policy.type": "pi05",
        "--policy.pretrained_path": "lerobot/pi05_base",
        "--peft.method_type": "LORA",
        "--peft.r": "32",
    },
    "cosmos3": {"--policy.type": "cosmos3_nano", "--policy.pretrained_path": "lerobot/Cosmos3-Nano", **_COSMOS3},
    "cosmos3_edge": {"--policy.type": "cosmos3_edge", "--policy.pretrained_path": "lerobot/Cosmos3-Edge", **_COSMOS3},
}

BASE_FLAGS = ("--policy.path", "--policy.pretrained_path")


def _as_dict(flags: list[str]) -> dict[str, str | None]:
    """`--k=v` and `--k v` both give {--k: v}; a bare `--foo` stays bare. The space form matters because
    `viam train submit --args` rejects `=` inside a value, so extra="'--policy.chunk_size 20'" is the only way
    to pass a value through the CLI."""
    out, last = {}, None
    for f in flags:
        if not f.startswith("--") and last is not None and out[last] is None:
            out[last], last = f, None  # the value of the preceding bare flag
            continue
        key, eq, value = f.partition("=")
        out[key], last = (value if eq else None), (None if eq else key)
    return out


def train_flags(args, *, dataset_root, output_dir) -> list[str]:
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
    if args.batch_size is not None:
        flags["--batch_size"] = str(args.batch_size)
    flags.update(_as_dict(args.extra))
    return [k if v is None else f"{k}={v}" for k, v in flags.items()]

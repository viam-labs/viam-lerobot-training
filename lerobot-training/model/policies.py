"""Curated lerobot-train defaults per policy, and the merge that builds the final flag list.

Order of precedence, lowest first: fixed flags, curated defaults, --pretrained / --steps /
--batch_size, then --extra. Flags are a dict keyed by flag name, so a later source replaces an
earlier one instead of passing the flag twice (draccus would take the last, but logs and
train_metadata.json should show one value).
"""

from __future__ import annotations

import json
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

_COSMOS3_EDGE = {
    "--policy.type": "cosmos3_edge",
    "--policy.pretrained_path": "lerobot/Cosmos3-Edge",
    **_COSMOS3,
    "--policy.use_state": "true",
    "--policy.normalization_mapping": '{"VISUAL":"IDENTITY","STATE":"QUANTILES","ACTION":"QUANTILES"}',
    "--policy.num_inference_steps": "10",
    "--policy.chunk_size": "16",
    "--policy.n_action_steps": "16",
}

# lerobot/xvla-base's florence_config, verbatim. XVLAConfig defaults it to {}, which cannot build the Florence-2
# backbone at all; pretrained_path starts from class defaults, so the xvla preset passes this as a JSON flag.
XVLA_FLORENCE_CONFIG = {
    "model_type": "florence2", "bos_token_id": 0, "eos_token_id": 2, "ignore_index": -100, "pad_token_id": 1,
    "projection_dim": 1024,
    "text_config": {
        "vocab_size": 51289, "activation_dropout": 0.1, "activation_function": "gelu", "add_bias_logits": False,
        "add_final_layer_norm": False, "attention_dropout": 0.1, "bos_token_id": 0, "classif_dropout": 0.1,
        "classifier_dropout": 0.0, "d_model": 1024, "decoder_attention_heads": 16, "decoder_ffn_dim": 4096,
        "decoder_layerdrop": 0.0, "decoder_layers": 12, "decoder_start_token_id": 2, "dropout": 0.1,
        "early_stopping": True, "encoder_attention_heads": 16, "encoder_ffn_dim": 4096, "encoder_layerdrop": 0.0,
        "encoder_layers": 12, "eos_token_id": 2, "forced_eos_token_id": 2, "forced_bos_token_id": 0,
        "gradient_checkpointing": False, "init_std": 0.02, "is_encoder_decoder": True,
        "label2id": {"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 2}, "max_position_embeddings": 4096,
        "no_repeat_ngram_size": 3, "normalize_before": False, "num_hidden_layers": 12, "pad_token_id": 1,
        "scale_embedding": False, "num_beams": 3,
    },
    "vision_config": {
        "model_type": "davit", "drop_path_rate": 0.1, "patch_size": [7, 3, 3, 3], "patch_stride": [4, 2, 2, 2],
        "patch_padding": [3, 1, 1, 1], "patch_prenorm": [False, True, True, True], "enable_checkpoint": False,
        "dim_embed": [256, 512, 1024, 2048], "num_heads": [8, 16, 32, 64], "num_groups": [8, 16, 32, 64],
        "depths": [1, 1, 9, 1], "window_size": 12, "projection_dim": 1024,
        "visual_temporal_embedding": {"type": "COSINE", "max_temporal_embeddings": 100},
        "image_pos_embed": {"type": "learned_abs_2d", "max_pos_embeddings": 50},
        "image_feature_source": ["spatial_avg_pool", "temporal_avg_pool"],
    },
    "vocab_size": 51289, "torch_dtype": "float32", "is_encoder_decoder": True,
}

# LoRA targets for pi05, close to openpi's gemma_2b_lora + gemma_300m_lora: attention and
# feed-forward in both Gemmas, the vision tower, its projector and the action/time projections (70.8M params at r=32;
# openpi trains the vision tower in full instead). PEFT full-matches it against module names.
PI_LORA_TARGETS = (r"(.*[.](language_model|gemma_expert)[.].*[.](self_attn[.](q|k|v|o)_proj|mlp[.](gate|up|down)_proj)"
                   r"|.*[.]vision_tower[.].*[.](self_attn[.](q|k|v|out)_proj|mlp[.]fc[12])"
                   r"|.*[.]multi_modal_projector[.]linear"
                   r"|model[.](action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))")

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
    # r=32 with the default lora_alpha (8) scales the adapter by 0.25 at the full fine-tune lr; alpha=r and
    # the LoRA lr (10x the base 2.5e-5) fix that (decay_lr raised from 2.5e-6 to 2.5e-5).
    # LeRobot's default targets (the expert's q/v and the projections, 2.7M params) underfit: on 308 sim demos,
    # held-out loss 0.0090 and 1/20 live successes, against 0.0053 and 15/20 with PI_LORA_TARGETS.
    # chunk_size/n_action_steps 20 is 2 s at 10 Hz, our ACT horizon (LeRobot's LIBERO recipe is 50/10).
    "pi05": {
        "--policy.type": "pi05",
        "--policy.pretrained_path": "lerobot/pi05_base",
        "--peft.method_type": "LORA",
        "--peft.r": "32",
        "--peft.lora_alpha": "32",
        "--peft.target_modules": PI_LORA_TARGETS,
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
    # Doc recipe items not adopted by default: EMA (--ema.type=power --ema.sigma_rel=0.1 via extra;
    # package() then ships pretrained_model_ema/) and --tf32=false.
    "cosmos3_edge": {
        **_COSMOS3_EDGE,
        "--peft.method_type": "LORA",
        "--peft.r": "16",
        "--peft.lora_alpha": "32",
        "--policy.optimizer_lr": "5e-4",
        "--policy.optimizer_weight_decay": "0",
    },
    # Full fine-tune (the generation pathway, train_gen_stream_only), the recipe the published LIBERO
    # checkpoints use, with its 5e-5 LR. float32 weights + grads + Adam state are ~42 GB per GPU under
    # DDP, over a 40 GB A100; bfloat16 parameters fit (~25 GB), at the cost of rounding away the
    # smallest updates.
    "cosmos3_edge_full": {**_COSMOS3_EDGE, "--policy.dtype": "bfloat16"},
    # The same full fine-tune with float32 master weights (the native recipe): FSDP2 shards weights, grads
    # and Adam state over the job's 2 GPUs (~27 GB each), bf16 compute and reduction. FSDP replaces
    # --accelerator.mixed_precision (cosmos3.mdx). dp_shard must equal the GPU count.
    "cosmos3_edge_full_fp32": {
        **{k: v for k, v in _COSMOS3_EDGE.items() if k != "--accelerator.mixed_precision"},
        "--parallelism.dp_shard": "2",
        "--accelerator.fsdp.mixed_precision_policy.param_dtype": "bfloat16",
        "--accelerator.fsdp.mixed_precision_policy.reduce_dtype": "bfloat16",
        "--accelerator.fsdp.mixed_precision_policy.cast_forward_inputs": "false",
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
    # X-VLA 0.9B (Florence-2 + soft-prompted flow-matching transformer), LeRobot's fine-tune recipe (xvla.mdx):
    # bf16, everything trained (the class defaults already unfreeze the VLM, transformer and soft prompts),
    # 20000 steps. The scheduler shrinks its 30k decay to the run length itself.
    "xvla": {
        "--policy.type": "xvla",
        "--policy.pretrained_path": "lerobot/xvla-base",
        "--policy.florence_config": json.dumps(XVLA_FLORENCE_CONFIG, separators=(",", ":")),
        # ee6d hard-codes a channel order, metres (XYZ_SCALE) and BCE grippers; our ee actions are mm positions.
        # auto is MSE over the real dims, padded to max_action_dim 20 (so the action head keeps the base's shape).
        "--policy.action_mode": "auto",
        "--policy.max_state_dim": "20",  # the base's proprio width: 32 (class default) fails the strict weight load
        # Views are stacked, so every camera must share a shape: the model resizes and pads each to 224x224 (left
        # and top, as the base was trained), so the converter's GR00T image_pad is not needed.
        "--policy.resize_imgs_with_padding": "[224,224]",
        "--policy.num_image_views": "3",
        # Language padding length (pad_language_to=max_length), not a weight shape. The base stores 1024, but the
        # padded text joins ~50 tokens per camera and the action chunk in a sequence capped at max_len_seq 512:
        # 1024 cannot fit. Short task strings need far less; 64 is the class default.
        "--policy.tokenizer_max_length": "64",
        "--policy.chunk_size": "30",  # the base's horizon (class default 32)
        "--policy.n_action_steps": "30",
        # The base normalizes actions only. Our state is mm positions too, so it gets MEAN_STD as well. A dict flag
        # replaces the whole mapping; VISUAL stays IDENTITY because the xvla processor applies ImageNet stats itself.
        "--policy.normalization_mapping": '{"VISUAL":"IDENTITY","STATE":"MEAN_STD","ACTION":"MEAN_STD"}',
        # float32 by default; bf16 per the docs, so a full fine-tune fits a 40 GB A100.
        "--policy.dtype": "bfloat16",
        "--steps": "20000",
        "--eval_steps": "5000",  # full fine-tune: see pi0
    },
}

COSMOS3 = ("cosmos3", "cosmos3_edge", "cosmos3_edge_full", "cosmos3_edge_full_fp32")

# Denoising / flow-matching losses: sampled at random noise levels, a weak model-selection signal.
GENERATIVE = {"diffusion", "smolvla", "pi0", "pi05", "groot", "xvla", *COSMOS3}

BASE_FLAGS = ("--policy.path", "--policy.pretrained_path")


def as_dict(flags: list[str]) -> dict[str, str | None]:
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
    """A flag's value in a rendered list (as_dict already folded `--k v` into `--k=v`)."""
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
    if args.relative_actions:
        # The grippers stay absolute, by their channel names: LeRobot's default, "gripper", misses one named `claw`.
        flags["--policy.use_relative_actions"] = "true"
        flags["--policy.relative_exclude_joints"] = json.dumps(
            [f"{g}.{args.gripper_key}" for g in args.grippers], separators=(",", ":"))
    extra = as_dict(args.extra)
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

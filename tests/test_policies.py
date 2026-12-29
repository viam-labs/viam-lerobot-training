from types import SimpleNamespace

import pytest

from model.policies import COSMOS3, CURATED, train_flags


def args(**kw):
    base = dict(policy="act", pretrained=None, steps=None, batch_size=None, extra=[],
                checkpoint="best", early_stop_patience=0, relative_actions=False, grippers=[], gripper_key="position")
    return SimpleNamespace(**{**base, **kw})


def flag(flags, key):
    hits = [f.split("=", 1)[1] for f in flags if f.split("=", 1)[0] == key]
    assert len(hits) <= 1, f"{key} appears {len(hits)} times"
    return hits[0] if hits else None


def test_fixed_flags_are_always_present():
    f = train_flags(args(), dataset_root="/d", output_dir="/o")
    assert flag(f, "--dataset.repo_id") == "viam/dataset"
    assert flag(f, "--dataset.root") == "/d"
    assert flag(f, "--output_dir") == "/o"
    assert flag(f, "--policy.push_to_hub") == "false"
    assert flag(f, "--trackio.enable") == "true"
    assert flag(f, "--eval_steps") is not None and flag(f, "--dataset.eval_split") is not None


def test_extra_wins_over_curated_and_common_args():
    f = train_flags(args(policy="smolvla", steps=10, extra=["--steps=99", "--policy.chunk_size=30"]),
                    dataset_root="/d", output_dir="/o")
    assert flag(f, "--steps") == "99"
    assert flag(f, "--policy.chunk_size") == "30"
    assert flag(f, "--policy.pretrained_path") == "lerobot/smolvla_base"


def test_pretrained_replaces_the_curated_base_whichever_flag_it_uses():
    assert flag(train_flags(args(policy="smolvla", pretrained="me/ckpt"), dataset_root="/d", output_dir="/o"),
                "--policy.pretrained_path") == "me/ckpt"
    assert flag(train_flags(args(policy="cosmos3", pretrained="me/c3"), dataset_root="/d", output_dir="/o"),
                "--policy.pretrained_path") == "me/c3"


def test_uncurated_pretrained_adds_pretrained_path_and_keeps_type():
    f = train_flags(args(policy="evo1", pretrained="me/x"), dataset_root="/d", output_dir="/o")
    assert flag(f, "--policy.type") == "evo1"
    assert flag(f, "--policy.pretrained_path") == "me/x"
    assert flag(f, "--policy.path") is None


def test_no_curated_entry_uses_policy_path():
    assert all("--policy.path" not in entry for entry in CURATED.values())


def test_smolvla_pins_load_vlm_weights_true():
    """true builds the VLM in bfloat16 (smolvlm_with_expert.py:91-95); false would build an fp32 VLM."""
    assert CURATED["smolvla"]["--policy.load_vlm_weights"] == "true"


def test_bare_extra_flag_stays_bare():
    f = train_flags(args(extra=["--resume", "--steps=5"]), dataset_root="/d", output_dir="/o")
    assert "--resume" in f and "--resume=" not in f


def test_uncurated_type_passes_through():
    f = train_flags(args(policy="evo1"), dataset_root="/d", output_dir="/o")
    assert flag(f, "--policy.type") == "evo1"


def test_cosmos3_entries_follow_lerobot_docs():
    for name, kind in (("cosmos3", "cosmos3_nano"), ("cosmos3_edge", "cosmos3_edge")):
        f = CURATED[name]
        assert f["--policy.type"] == kind
        assert f["--policy.load_action_modules"] == "false"
        assert f["--accelerator.mixed_precision"] == "bf16"


@pytest.mark.parametrize("policy", ["cosmos3", "cosmos3_edge"])
def test_cosmos3_steps_decay_and_warmup_follow_effective_steps(policy):
    def run(**kw):
        return train_flags(args(policy=policy, **kw), dataset_root="/d", output_dir="/o")

    for f, steps in ((run(steps=3000), "3000"), (run(extra=["--steps=4000"]), "4000"), (run(), "16000")):
        assert flag(f, "--steps") == flag(f, "--policy.scheduler_decay_steps") == steps
    assert flag(run(steps=3000), "--policy.scheduler_warmup_steps") == "300"
    assert flag(run(steps=100000), "--policy.scheduler_warmup_steps") == "500"
    assert flag(run(), "--policy.scheduler_warmup_steps") == "500"
    f = run(steps=3000, extra=["--policy.scheduler_decay_steps=2000", "--policy.scheduler_warmup_steps=7"])
    assert flag(f, "--policy.scheduler_decay_steps") == "2000" and flag(f, "--policy.scheduler_warmup_steps") == "7"
    f = train_flags(args(policy="pi05", steps=3000), dataset_root="/d", output_dir="/o")
    assert flag(f, "--policy.scheduler_decay_steps") is None


def test_nano_warns_about_gpu_memory_edge_does_not(caplog):
    train_flags(args(policy="cosmos3"), dataset_root="/d", output_dir="/o")
    assert "needs 80 GB GPUs; use cosmos3_edge on 40 GB" in caplog.text
    caplog.clear()
    train_flags(args(policy="cosmos3_edge"), dataset_root="/d", output_dir="/o")
    assert "80 GB" not in caplog.text


def test_pi05_and_edge_recipes():
    p = CURATED["pi05"]
    assert (p["--peft.lora_alpha"], p["--policy.optimizer_lr"], p["--policy.scheduler_decay_lr"]) == ("32", "2.5e-4", "2.5e-5")
    assert p["--policy.chunk_size"] == p["--policy.n_action_steps"] == "20"
    e = CURATED["cosmos3_edge"]
    assert e["--peft.method_type"] == "LORA" and e["--policy.use_state"] == "true"
    assert int(e["--policy.chunk_size"]) % 4 == 0 and e["--policy.n_action_steps"] == e["--policy.chunk_size"]
    f = CURATED["cosmos3_edge_full"]  # the same recipe without LoRA, in bfloat16 to fit 40 GB
    assert not any(k.startswith("--peft.") for k in f) and "--policy.optimizer_lr" not in f
    assert f["--policy.dtype"] == "bfloat16" and f["--policy.use_state"] == e["--policy.use_state"]
    f32 = CURATED["cosmos3_edge_full_fp32"]  # float32 masters sharded by FSDP2, which replaces mixed_precision
    assert "--policy.dtype" not in f32 and "--accelerator.mixed_precision" not in f32
    assert f32["--parallelism.dp_shard"] == "2" and not any(k.startswith("--peft.") for k in f32)


@pytest.mark.lerobot
@pytest.mark.parametrize("policy", CURATED)
def test_every_flag_parses_with_lerobots_config(policy):
    import draccus
    import lerobot.policies  # noqa: F401  registers the policy config choices
    from lerobot.configs.train import TrainPipelineConfig

    argv = train_flags(args(policy=policy), dataset_root="/d", output_dir="/o")
    cfg = draccus.parse(config_class=TrainPipelineConfig, args=argv)
    if policy == "cosmos3_edge":
        from lerobot.configs.types import NormalizationMode as N
        assert cfg.policy.normalization_mapping == {"VISUAL": N.IDENTITY, "STATE": N.QUANTILES, "ACTION": N.QUANTILES}
        assert cfg.policy.use_state and cfg.peft.lora_alpha == 32 and cfg.policy.chunk_size == 16
    if policy == "cosmos3_edge_full_fp32":
        import torch

        assert cfg.policy.dtype == torch.float32 and cfg.parallelism.dp_shard == 2
        assert cfg.accelerator.fsdp.mixed_precision_policy.param_dtype in ("bfloat16", torch.bfloat16)
    if policy == "pi05":
        assert cfg.peft.target_modules == CURATED[policy]["--peft.target_modules"], "one regex, not mangled"
    if policy == "groot":
        assert cfg.policy.base_model_path == "nvidia/GR00T-N1.7-3B" and cfg.policy.chunk_size == 16
        import torch

        assert cfg.policy.dtype == torch.bfloat16
        assert not cfg.policy.tune_llm and not cfg.policy.tune_visual and cfg.steps == 20000
    if policy == "xvla":
        import torch
        from lerobot.configs.types import NormalizationMode as N
        from model.policies import XVLA_FLORENCE_CONFIG

        x = cfg.policy
        assert (x.type, str(x.pretrained_path), x.num_image_views) == ("xvla", "lerobot/xvla-base", 3)
        assert x.florence_config == XVLA_FLORENCE_CONFIG and x.get_florence_config().vision_config.projection_dim == 1024
        f = x.florence_config  # the base's architecture fields, which the class defaults get wrong
        assert f["vision_config"]["dim_embed"] == [256, 512, 1024, 2048]
        assert f["text_config"]["d_model"] == 1024 and f["text_config"]["encoder_layers"] == 12
        assert x.dtype == torch.bfloat16 and x.action_mode == "auto" and x.resize_imgs_with_padding == (224, 224)
        assert x.normalization_mapping == {"VISUAL": N.IDENTITY, "STATE": N.MEAN_STD, "ACTION": N.MEAN_STD}
        assert (x.max_state_dim, x.tokenizer_max_length, x.chunk_size, cfg.steps) == (20, 64, 30, 20000)
        assert x.n_action_steps <= x.chunk_size
    assert cfg.dataset.eval_split == 0.1 and cfg.eval_steps == cfg.save_freq == (5000 if policy in ("pi0", "groot", "xvla", *COSMOS3) else 1000)


def test_save_freq_follows_eval_steps_for_best():
    f = train_flags(args(), dataset_root="/d", output_dir="/o")
    assert flag(f, "--save_freq") == flag(f, "--eval_steps") == "1000"
    f = train_flags(args(extra=["--eval_steps=500"]), dataset_root="/d", output_dir="/o")
    assert flag(f, "--save_freq") == "500"
    f = train_flags(args(extra=["--eval_steps", "250"]), dataset_root="/d", output_dir="/o")
    assert "--save_freq=250" in f and flag(f, "--eval_steps") == "250"


def test_explicit_save_freq_is_kept_and_warned_when_evals_lack_a_save(caplog):
    f = train_flags(args(extra=["--save_freq=1500"]), dataset_root="/d", output_dir="/o")
    assert flag(f, "--save_freq") == "1500" and "not a multiple" in caplog.text
    caplog.clear()
    train_flags(args(extra=["--save_freq=2000"]), dataset_root="/d", output_dir="/o")  # every other eval has a save
    assert "not a multiple" in caplog.text
    caplog.clear()
    train_flags(args(extra=["--save_freq=500"]), dataset_root="/d", output_dir="/o")  # every eval has a save
    train_flags(args(extra=["--save_freq=1500"]), dataset_root="/d", output_dir="/o", warn=False)
    assert "not a multiple" not in caplog.text


@pytest.mark.parametrize("policy, steps", [("pi0", "5000"), ("cosmos3", "5000"), ("cosmos3_edge", "5000"), ("groot", "5000"), ("xvla", "5000"),
                                           ("pi05", "1000"), ("act", "1000")])
def test_full_finetunes_eval_and_save_less_often(policy, steps):
    f = train_flags(args(policy=policy), dataset_root="/d", output_dir="/o")
    assert flag(f, "--eval_steps") == flag(f, "--save_freq") == steps
    f = train_flags(args(policy=policy, extra=["--eval_steps=200"]), dataset_root="/d", output_dir="/o")
    assert flag(f, "--save_freq") == "200"


def test_last_without_patience_leaves_save_freq_to_lerobot():
    f = train_flags(args(checkpoint="last"), dataset_root="/d", output_dir="/o")
    assert flag(f, "--save_freq") is None
    f = train_flags(args(checkpoint="last", early_stop_patience=3), dataset_root="/d", output_dir="/o")
    assert flag(f, "--save_freq") == "1000"


def test_short_runs_cap_the_curated_eval_steps():
    f = train_flags(args(policy="pi0", steps=2000), dataset_root="/d", output_dir="/o")
    assert flag(f, "--eval_steps") == flag(f, "--save_freq") == "400"
    f = train_flags(args(policy="pi0", steps=3), dataset_root="/d", output_dir="/o")
    assert flag(f, "--eval_steps") == "1"
    f = train_flags(args(policy="pi0", steps=100000), dataset_root="/d", output_dir="/o")
    assert flag(f, "--eval_steps") == "5000"
    f = train_flags(args(policy="pi0", steps=2000, extra=["--eval_steps=900"]), dataset_root="/d", output_dir="/o")
    assert flag(f, "--eval_steps") == "900"


def test_generative_policy_with_patience_warns_that_eval_loss_is_weak(caplog):
    train_flags(args(policy="diffusion", checkpoint="last", early_stop_patience=3), dataset_root="/d", output_dir="/o")
    assert "weak signal" in caplog.text
    caplog.clear()
    train_flags(args(policy="act", early_stop_patience=3), dataset_root="/d", output_dir="/o")
    train_flags(args(policy="some_new_policy", early_stop_patience=3), dataset_root="/d", output_dir="/o")
    train_flags(args(policy="diffusion", checkpoint="last"), dataset_root="/d", output_dir="/o")
    assert "weak signal" not in caplog.text


def test_last_with_no_patience_keeps_lerobots_save_cadence_for_generative_policies():
    f = train_flags(args(policy="smolvla", checkpoint="last"), dataset_root="/d", output_dir="/o")
    assert flag(f, "--save_freq") is None


def test_act_skips_ddp_unused_parameter_search():
    assert flag(train_flags(args(), dataset_root="/d", output_dir="/o"),
                "--accelerator.ddp.find_unused_parameters") == "false"
    f = train_flags(args(extra=["--accelerator.ddp.find_unused_parameters=true"]), dataset_root="/d", output_dir="/o")
    assert flag(f, "--accelerator.ddp.find_unused_parameters") == "true"


def test_extra_overrides_the_lora_targets():
    f = train_flags(args(policy="pi05", extra=["--peft.target_modules=(a|b)"]), dataset_root="/d", output_dir="/o")
    assert flag(f, "--peft.target_modules") == "(a|b)"


@pytest.mark.lerobot
def test_lora_hits_both_gemmas_the_vision_tower_and_the_projections():
    """PEFT full-matches a string target_modules against module names. Built on meta: no weights."""
    import re

    import torch
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

    with torch.device("meta"):  # the torch module alone: the policy around it moves it to a real device
        model = PI05Pytorch(PI05Config(device="cpu"))
    modules = {f"model.{n}": m for n, m in model.named_modules()}  # as PEFT sees them, wrapping the policy
    target = CURATED["pi05"]["--peft.target_modules"]
    hit = {n for n in modules if re.fullmatch(target, n)}

    root = "model.paligemma_with_expert"
    paligemma = f"{root}.paligemma.model"
    [vision] = [n for n in modules if re.fullmatch(rf"{re.escape(paligemma)}\.vision_tower\..*encoder\.layers", n)]
    gemma = [f"self_attn.{p}_proj" for p in "qkvo"] + [f"mlp.{p}_proj" for p in ("gate", "up", "down")]
    siglip = [f"self_attn.{p}_proj" for p in ("q", "k", "v", "out")] + ["mlp.fc1", "mlp.fc2"]
    expected = {f"model.{n}" for n in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")}
    expected.add(f"{paligemma}.multi_modal_projector.linear")
    for layers, depth, leaves in ((f"{paligemma}.language_model.layers", 18, gemma),
                                  (f"{root}.gemma_expert.model.layers", 18, gemma),
                                  (vision, 27, siglip)):
        assert len(modules[layers]) == depth
        expected |= {f"{layers}.{i}.{leaf}" for i in range(depth) for leaf in leaves}

    assert hit == expected  # so no lm_head, norm, embedding or patch embedding
    rank = int(CURATED["pi05"]["--peft.r"])
    assert sum(rank * (modules[n].in_features + modules[n].out_features) for n in hit) == 70_775_808


def test_relative_actions_keep_exactly_the_grippers_channels_absolute():
    f = train_flags(args(policy="pi05", relative_actions=True, grippers=["claw"]), dataset_root="/d", output_dir="/o")
    assert flag(f, "--policy.use_relative_actions") == "true"
    assert flag(f, "--policy.relative_exclude_joints") == '["claw.position"]'
    f = train_flags(args(policy="pi0", relative_actions=True, grippers=["left", "right"], gripper_key="pos"),
                    dataset_root="/d", output_dir="/o")
    assert flag(f, "--policy.relative_exclude_joints") == '["left.pos","right.pos"]'


def test_relative_actions_without_a_gripper_exclude_nothing():
    """LeRobot's own default, ["gripper"], must not stay."""
    f = train_flags(args(policy="pi05", relative_actions=True), dataset_root="/d", output_dir="/o")
    assert flag(f, "--policy.relative_exclude_joints") == "[]"


def test_no_relative_flags_when_off():
    f = train_flags(args(policy="pi05", grippers=["claw"]), dataset_root="/d", output_dir="/o")
    assert not any("relative" in x for x in f)

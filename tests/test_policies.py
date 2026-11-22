from types import SimpleNamespace

import pytest

from model.policies import CURATED, train_flags


def args(**kw):
    base = dict(policy="act", pretrained=None, steps=None, batch_size=None, extra=[],
                checkpoint="best", early_stop_patience=0)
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
    f = train_flags(args(policy="xvla", pretrained="me/x"), dataset_root="/d", output_dir="/o")
    assert flag(f, "--policy.type") == "xvla"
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
    f = train_flags(args(policy="xvla"), dataset_root="/d", output_dir="/o")
    assert flag(f, "--policy.type") == "xvla"


def test_cosmos3_entries_follow_lerobot_docs():
    for name, kind in (("cosmos3", "cosmos3_nano"), ("cosmos3_edge", "cosmos3_edge")):
        f = CURATED[name]
        assert f["--policy.type"] == kind
        assert f["--policy.load_action_modules"] == "false"
        assert f["--accelerator.mixed_precision"] == "bf16"


@pytest.mark.lerobot
@pytest.mark.parametrize("policy", CURATED)
def test_every_flag_parses_with_lerobots_config(policy):
    import draccus
    import lerobot.policies  # noqa: F401  registers the policy config choices
    from lerobot.configs.train import TrainPipelineConfig

    argv = train_flags(args(policy=policy), dataset_root="/d", output_dir="/o")
    cfg = draccus.parse(config_class=TrainPipelineConfig, args=argv)
    assert cfg.dataset.eval_split == 0.1 and cfg.eval_steps == cfg.save_freq == (5000 if policy in ("pi0", "cosmos3", "cosmos3_edge") else 1000)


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


@pytest.mark.parametrize("policy, steps", [("pi0", "5000"), ("cosmos3", "5000"), ("cosmos3_edge", "5000"),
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

import json

import pytest
import torch

from model.package import cast_if_all_fp32, package


def make_run(tmp_path, *, peft=False):
    step = tmp_path / "run" / "checkpoints" / "000004"
    pm = step / "pretrained_model"; pm.mkdir(parents=True)
    (pm / "config.json").write_text(json.dumps({"type": "act"}))
    (pm / ("adapter_model.safetensors" if peft else "model.safetensors")).write_bytes(b"w")
    if peft:
        (pm / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "base"}))
    (pm / "policy_preprocessor.json").write_text("{}")
    (pm / "train_config.json").write_text("{}"); (pm / "README.md").write_text("x")
    (step / "training_state").mkdir(); (step / "training_state" / "optimizer_state.safetensors").write_bytes(b"x")
    (tmp_path / "run" / "checkpoints" / "last").symlink_to("000004")
    ds = tmp_path / "ds" / "meta"; ds.mkdir(parents=True)
    (ds / "info.json").write_text(json.dumps({"fps": 10}))
    return tmp_path / "run", tmp_path / "ds"


def test_packages_last_checkpoint_and_info_json(tmp_path):
    run, ds = make_run(tmp_path)
    out = tmp_path / "out"; out.mkdir()
    package(run, ds, out)
    assert {p.name for p in out.iterdir()} >= {"config.json", "model.safetensors", "policy_preprocessor.json", "meta"}
    assert json.loads((out / "meta" / "info.json").read_text()) == {"fps": 10}
    assert not any("training_state" in str(p) or "optimizer" in p.name for p in out.rglob("*"))
    assert not any(p.is_symlink() for p in out.rglob("*"))
    assert not (out / "train_config.json").exists() and not (out / "README.md").exists()


def test_packages_the_checkpoint_at_a_step(tmp_path):
    run, ds = make_run(tmp_path)
    old = run / "checkpoints" / "000002"
    (old / "pretrained_model").mkdir(parents=True)
    (old / "pretrained_model" / "model.safetensors").write_bytes(b"old")
    out = tmp_path / "out"; out.mkdir()
    assert package(run, ds, out, step=2) == 2
    assert (out / "model.safetensors").read_bytes() == b"old"
    out2 = tmp_path / "out2"; out2.mkdir()
    assert package(run, ds, out2) == 4 and (out2 / "model.safetensors").read_bytes() == b"w"


def test_missing_step_fails_clearly(tmp_path):
    run, ds = make_run(tmp_path)
    out = tmp_path / "out"; out.mkdir()
    with pytest.raises(SystemExit, match="step 3"):
        package(run, ds, out, step=3)


def test_missing_info_json_fails_before_packaging(tmp_path):
    run, ds = make_run(tmp_path, peft=True)
    (ds / "meta" / "info.json").unlink()
    out = tmp_path / "out"; out.mkdir()
    with pytest.raises(SystemExit, match="no meta/info.json"):
        package(run, ds, out)
    assert not any(out.iterdir())


def test_peft_checkpoint_is_merged(tmp_path, monkeypatch):
    run, ds = make_run(tmp_path, peft=True)
    out = tmp_path / "out"; out.mkdir()
    merged = []
    monkeypatch.setattr("model.package.merge_adapter", lambda src, dst: merged.append((src, dst)))
    package(run, ds, out)
    assert merged and merged[0][0].name == "pretrained_model"
    assert not (out / "adapter_model.safetensors").exists()


def test_ema_run_packages_the_ema_weights(tmp_path, monkeypatch):
    run, ds = make_run(tmp_path)
    ema = run / "checkpoints" / "000004" / "pretrained_model_ema"; ema.mkdir()
    (ema / "config.json").write_text(json.dumps({"type": "act"})); (ema / "model.safetensors").write_bytes(b"ema")
    out = tmp_path / "out"; out.mkdir()
    package(run, ds, out)
    assert (out / "model.safetensors").read_bytes() == b"ema"
    run2, ds2 = make_run(tmp_path / "p", peft=True)  # a PEFT run merges the EMA adapter
    ema2 = run2 / "checkpoints" / "000004" / "pretrained_model_ema"; ema2.mkdir()
    (ema2 / "adapter_config.json").write_text("{}")
    merged = []
    monkeypatch.setattr("model.package.merge_adapter", lambda src, dst: merged.append(src))
    out2 = tmp_path / "out2"; out2.mkdir()
    package(run2, ds2, out2)
    assert merged == [ema2]


def test_missing_last_checkpoint_fails_clearly(tmp_path):
    run, ds = make_run(tmp_path)
    (run / "checkpoints" / "last").unlink()
    out = tmp_path / "out"; out.mkdir()
    with pytest.raises(SystemExit, match=str(run)):
        package(run, ds, out)


@pytest.mark.lerobot
def test_peft_run_is_merged_into_a_loadable_plain_checkpoint(tmp_path):
    from test_launch import convert, launch

    ds = convert(tmp_path)
    shrink = ["--policy.push_to_hub=false", "--policy.device=cpu",
              "--policy.pretrained_backbone_weights=null", "--policy.dim_model=64",
              "--policy.n_encoder_layers=1", "--policy.chunk_size=10", "--policy.n_action_steps=10",
              "--dataset.repo_id=viam/dataset", f"--dataset.root={ds}", "--batch_size=2",
              "--num_workers=0", "--log_freq=1"]
    run1 = tmp_path / "run1"
    r = launch(["--policy.type=act", *shrink, f"--output_dir={run1}", "--steps=2", "--save_freq=2"],
               tmp_path / "m1.jsonl")
    assert r.returncode == 0, r.stderr[-4000:]
    run2 = tmp_path / "run2"
    r = launch(["--policy.type=act", f"--policy.pretrained_path={run1 / 'checkpoints/last/pretrained_model'}",
                "--peft.method_type=LORA", "--peft.r=4", '--peft.target_modules=["linear1","linear2"]',
                *shrink, f"--output_dir={run2}", "--steps=2", "--save_freq=2"], tmp_path / "m2.jsonl")
    assert r.returncode == 0, r.stderr[-4000:]
    assert (run2 / "checkpoints/last/pretrained_model/adapter_config.json").exists()

    pm = run2 / "checkpoints/last/pretrained_model"  # what pi05/cosmos3 add beside the adapter
    (pm / "tokenizer").mkdir()
    (pm / "tokenizer" / "tokenizer.json").write_text("{}")
    (pm / "policy_extra_artifact.bin").write_bytes(b"x")
    out = tmp_path / "out"; out.mkdir()
    package(run2, ds, out)
    assert (out / "tokenizer" / "tokenizer.json").is_file() and (out / "policy_extra_artifact.bin").is_file()
    assert (out / "policy_preprocessor.json").is_file()
    assert not (out / "adapter_config.json").exists() and not (out / "train_config.json").exists()
    assert not (out / "README.md").exists()
    cfg_json = json.loads((out / "config.json").read_text())
    assert cfg_json["use_peft"] is False and cfg_json["dtype"] == "bfloat16"
    from safetensors import safe_open
    with safe_open(out / "model.safetensors", "pt") as f:
        assert {f.get_slice(k).get_dtype() for k in f.keys()} == {"BF16"}
    assert (out / "model.safetensors").exists()
    assert not list(out.glob("adapter_*"))

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    cfg = PreTrainedConfig.from_pretrained(out)
    got = get_policy_class(cfg.type).from_pretrained(out, config=cfg)
    base = get_policy_class("act").from_pretrained(run1 / "checkpoints/last/pretrained_model")
    k = next(n for n, _ in got.named_parameters() if "linear1.weight" in n)
    assert not torch.equal(dict(base.named_parameters())[k], dict(got.named_parameters())[k])


def test_blanket_bf16_cast_is_skipped_when_the_policy_keeps_a_module_fp32():
    m = torch.nn.ModuleDict({"vision": torch.nn.Linear(2, 2), "text": torch.nn.Linear(2, 2).to(torch.bfloat16)})
    cast_if_all_fp32(m)
    assert m["vision"].weight.dtype == torch.float32 and m["text"].weight.dtype == torch.bfloat16
    plain = torch.nn.Linear(2, 2)
    cast_if_all_fp32(plain)
    assert plain.weight.dtype == torch.bfloat16


def test_package_filter_only_applies_at_the_top_level(tmp_path):
    from model.package import _copy_artifacts
    pm, out = tmp_path / "pm", tmp_path / "out"
    (pm / "tokenizer").mkdir(parents=True)
    for f in ("config.json", "adapter_config.json", "policy_preprocessor.json", "tokenizer/config.json"):
        (pm / f).write_text("x")
    _copy_artifacts(pm, out)
    assert (out / "tokenizer" / "config.json").is_file() and (out / "policy_preprocessor.json").is_file()
    assert not (out / "config.json").exists() and not (out / "adapter_config.json").exists()

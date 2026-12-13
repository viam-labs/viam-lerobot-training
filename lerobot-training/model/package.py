"""Turn a lerobot-train output dir into the model version viam-labs:vla:policy loads."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def package(run_dir: Path, dataset_root: Path, out: Path, step: int | None = None) -> int:
    """Package checkpoints/last, or the checkpoint saved at `step`. Returns the packaged step."""
    info = dataset_root / "meta" / "info.json"
    if not info.exists():  # fail before a possibly long merge
        raise SystemExit(f"{dataset_root}: no meta/info.json (the converter writes it)")
    ckpts = run_dir / "checkpoints"
    if step is None:
        src = ckpts / "last"
        if not src.exists():
            raise SystemExit(f"{run_dir}: lerobot-train saved no checkpoint (no checkpoints/last)")
    else:  # the dir name is zero-padded to the run's width, so match by number
        src = next((d for d in ckpts.glob("*") if d.name.isdigit() and int(d.name) == step), None)
        if src is None or not (src / "pretrained_model").is_dir():
            raise SystemExit(f"{run_dir}: no checkpoint saved at step {step} (checkpoints/{step:06d})")
    # `last` is a symlink to the final NNNNNN/; resolve it so nothing in the model version is a link.
    src = src.resolve()
    # An --ema.type run saves the averaged weights beside the raw ones; they are the ones to deploy.
    pretrained = src / "pretrained_model_ema"
    if not pretrained.is_dir():
        pretrained = src / "pretrained_model"
    if (pretrained / "adapter_config.json").exists():
        merge_adapter(pretrained, out)
    else:
        # symlinks=False copies targets; the module never reads train_config.json (which leaks
        # the training machine's paths) or the README.
        shutil.copytree(pretrained, out, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("train_config.json", "README.md"))
    (out / "meta").mkdir(exist_ok=True)
    shutil.copy2(info, out / "meta" / "info.json")
    return int(src.name)


def cast_if_all_fp32(model) -> None:
    """A policy that ignores config.dtype (ACT) is all fp32 here; one that honours it is already
    bf16 bar the modules it keeps fp32 on purpose (pi05 vision tower), which a cast would undo."""
    import torch

    floats = [p for p in model.parameters() if p.is_floating_point()]
    if all(p.dtype == torch.float32 for p in floats):
        model.to(torch.bfloat16)


def merge_adapter(pretrained: Path, out: Path) -> None:
    """PEFT runs save only the adapter (lerobot common/train_utils.py save_pretrained_model);
    the module loads with policy_cls.from_pretrained, which applies none. Load the base the
    way make_policy does (policies/factory.py, load_existing_adapter branch), merge, and save
    a plain checkpoint."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    from peft import PeftModel

    import torch

    cfg = PreTrainedConfig.from_pretrained(pretrained)  # the fine-tune's own features/chunking
    cfg.dtype = torch.bfloat16  # pi05/cosmos3 build (and keep their fp32 modules) per config.dtype; saves bf16
    acfg = json.loads((pretrained / "adapter_config.json").read_text())
    kw = {"revision": acfg["revision"]} if acfg.get("revision") else {}  # same Hub commit as training
    policy = get_policy_class(cfg.type).from_pretrained(acfg["base_model_name_or_path"], config=cfg, **kw)
    merged = PeftModel.from_pretrained(policy, str(pretrained)).merge_and_unload()
    # The fine-tune's config says use_peft=True (set by wrap_with_peft); left on, a loader
    # would look for an adapter that is no longer there.
    merged.config.use_peft = False
    cast_if_all_fp32(merged)
    merged.save_pretrained(out)
    _copy_artifacts(pretrained, out)


def _copy_artifacts(pretrained: Path, out: Path) -> None:
    """Everything beside the adapter is a processor artifact (policy_*processor*.json, their stats,
    and the tokenizer/ dir pi05 and cosmos3 declare): copy it all except what the adapter or the
    merged save owns (same exclusions as the non-PEFT path), at the top level only."""
    top = shutil.ignore_patterns("adapter_*", "config.json", "model*.safetensors", "train_config.json", "README.md")

    def skip(d, names):  # tokenizer/ may hold its own config.json
        return top(d, names) if Path(d) == pretrained else []

    shutil.copytree(pretrained, out, dirs_exist_ok=True, ignore=skip)

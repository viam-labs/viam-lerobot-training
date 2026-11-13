"""Turn a lerobot-train output dir into the model version viam-labs:vla:policy loads."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def package(run_dir: Path, dataset_root: Path, out: Path) -> None:
    last = run_dir / "checkpoints" / "last"
    if not last.exists():
        raise SystemExit(f"{run_dir}: lerobot-train saved no checkpoint (no checkpoints/last)")
    # `last` is a symlink to the final NNNNNN/; resolve it so nothing in the model version is a link.
    pretrained = last.resolve() / "pretrained_model"
    if (pretrained / "adapter_config.json").exists():
        merge_adapter(pretrained, out)
    else:
        shutil.copytree(pretrained, out, dirs_exist_ok=True)  # symlinks=False copies targets
    (out / "meta").mkdir(exist_ok=True)
    shutil.copy2(dataset_root / "meta" / "info.json", out / "meta" / "info.json")


def merge_adapter(pretrained: Path, out: Path) -> None:
    """PEFT runs save only the adapter (lerobot common/train_utils.py save_pretrained_model);
    the module loads with policy_cls.from_pretrained, which applies none. Load the base the
    way make_policy does (policies/factory.py, load_existing_adapter branch), merge, and save
    a plain checkpoint."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    from peft import PeftModel

    cfg = PreTrainedConfig.from_pretrained(pretrained)  # the fine-tune's own features/chunking
    base = json.loads((pretrained / "adapter_config.json").read_text())["base_model_name_or_path"]
    policy = get_policy_class(cfg.type).from_pretrained(base, config=cfg)
    merged = PeftModel.from_pretrained(policy, str(pretrained)).merge_and_unload()
    # The fine-tune's config says use_peft=True (set by wrap_with_peft); left on, a loader
    # would look for an adapter that is no longer there.
    merged.config.use_peft = False
    merged.save_pretrained(out)
    for f in pretrained.iterdir():  # processors and their stats live beside the adapter
        if f.name.startswith(("policy_preprocessor", "policy_postprocessor")):
            shutil.copy2(f, out / f.name)

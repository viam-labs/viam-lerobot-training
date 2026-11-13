"""Turn a lerobot-train output dir into the model version viam-labs:vla:policy loads."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def package(run_dir: Path, dataset_root: Path, out: Path) -> None:
    info = dataset_root / "meta" / "info.json"
    if not info.exists():  # fail before a possibly long merge
        raise SystemExit(f"{dataset_root}: no meta/info.json (the converter writes it)")
    last = run_dir / "checkpoints" / "last"
    if not last.exists():
        raise SystemExit(f"{run_dir}: lerobot-train saved no checkpoint (no checkpoints/last)")
    # `last` is a symlink to the final NNNNNN/; resolve it so nothing in the model version is a link.
    pretrained = last.resolve() / "pretrained_model"
    if (pretrained / "adapter_config.json").exists():
        merge_adapter(pretrained, out)
    else:
        # symlinks=False copies targets; the module never reads train_config.json (which leaks
        # the training machine's paths) or the README.
        shutil.copytree(pretrained, out, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("train_config.json", "README.md"))
    (out / "meta").mkdir(exist_ok=True)
    shutil.copy2(info, out / "meta" / "info.json")


def merge_adapter(pretrained: Path, out: Path) -> None:
    """PEFT runs save only the adapter (lerobot common/train_utils.py save_pretrained_model);
    the module loads with policy_cls.from_pretrained, which applies none. Load the base the
    way make_policy does (policies/factory.py, load_existing_adapter branch), merge, and save
    a plain checkpoint."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    from peft import PeftModel

    cfg = PreTrainedConfig.from_pretrained(pretrained)  # the fine-tune's own features/chunking
    acfg = json.loads((pretrained / "adapter_config.json").read_text())
    kw = {"revision": acfg["revision"]} if acfg.get("revision") else {}  # same Hub commit as training
    policy = get_policy_class(cfg.type).from_pretrained(acfg["base_model_name_or_path"], config=cfg, **kw)
    merged = PeftModel.from_pretrained(policy, str(pretrained)).merge_and_unload()
    # The fine-tune's config says use_peft=True (set by wrap_with_peft); left on, a loader
    # would look for an adapter that is no longer there.
    merged.config.use_peft = False
    merged.save_pretrained(out)
    for f in pretrained.iterdir():  # processors and their stats live beside the adapter
        if f.name.startswith(("policy_preprocessor", "policy_postprocessor")):
            shutil.copy2(f, out / f.name)

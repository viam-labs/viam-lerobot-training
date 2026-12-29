"""--relative_actions: the stats written into a converted dataset, and LeRobot's processors around them."""

import json
import shutil

import numpy as np
import pytest

from export_fixture import ARM, build_export
from model import relative
from model.package import package
from model.policies import train_flags
from test_policies import args

pytestmark = pytest.mark.lerobot

CHUNK = 5
# The gripper is deliberately not called "gripper", LeRobot's default exclusion.
NAMES = [f"{ARM}.joint_{i}" for i in range(6)] + ["claw.position"]
MASK = np.array([1.0] * 6 + [0.0])


def read_data(root):
    """The data shards as one frame, in dataset order."""
    import pandas as pd
    import pyarrow.parquet as pq

    files = sorted((root / "data").glob("*/*.parquet"))
    return pd.concat([pq.read_table(f).to_pandas() for f in files]).sort_values("index").reset_index(drop=True)


def flags_for(policy="pi05", **kw):
    kw = {"grippers": ["claw"], "relative_actions": True, **kw}
    return train_flags(args(policy=policy, **kw), dataset_root="/d", output_dir="/o")


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """A converted dataset with a gripper."""
    from viam_sequence_to_lerobot.convert import ConversionConfig, convert

    tmp = tmp_path_factory.mktemp("relative")
    export = build_export(tmp, ["cam"], gripper="claw", tasks=["pick", "open"])
    convert(ConversionConfig(export_dir=export, output_root=tmp / "dataset", repo_id="local/relative",
                             camera_components=("cam",), arm_components=(ARM,), grippers=("claw",), vcodec="h264"))
    return tmp / "dataset"


@pytest.fixture
def root(converted, tmp_path):
    return shutil.copytree(converted, tmp_path / "dataset")


def stats_of(root):
    return json.loads((root / "meta" / "stats.json").read_text())


def chunks(root, chunk):
    """Every whole in-episode chunk as offsets from its first frame's state (gripper absolute)."""
    data = read_data(root)
    out = []
    for _, episode in data.groupby("episode_index"):
        state = np.stack(episode["observation.state"].to_numpy())
        action = np.stack(episode["action"].to_numpy())
        out += [action[t:t + chunk] - state[t] * MASK for t in range(len(episode) - chunk + 1)]
    return np.concatenate(out)


@pytest.mark.parametrize("extra, chunk", [([f"--policy.chunk_size={CHUNK}"], CHUNK), (["--policy.chunk_size", "3"], 3)])
def test_action_stats_are_the_offsets(root, extra, chunk):
    before = stats_of(root)
    relative.write_action_stats(root, flags_for(extra=extra))
    after = stats_of(root)
    expected = chunks(root, chunk)
    got = {k: np.array(v) for k, v in after["action"].items()}
    np.testing.assert_allclose(got["min"], expected.min(0), atol=1e-5)
    np.testing.assert_allclose(got["max"], expected.max(0), atol=1e-5)
    np.testing.assert_allclose(got["mean"], expected.mean(0), atol=1e-5)
    np.testing.assert_allclose(got["std"], expected.std(0), atol=1e-3)
    assert got["count"].tolist() == [len(expected)]
    # LeRobot estimates quantiles from a histogram, coarse on this few frames: bound them by nearby exact ones.
    for key, low, high in (("q01", 0.0, 0.05), ("q99", 0.95, 1.0)):
        assert (got[key] >= np.quantile(expected, low, axis=0) - 0.01).all(), key
        assert (got[key] <= np.quantile(expected, high, axis=0) + 0.01).all(), key
    assert expected[:, -1].max() > 10 > expected[:, 0].max(), "the gripper stayed absolute, the joints did not"
    assert {k: v for k, v in after.items() if k != "action"} == {k: v for k, v in before.items() if k != "action"}


def test_the_dataset_still_loads(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    relative.write_action_stats(root, flags_for(extra=[f"--policy.chunk_size={CHUNK}"]))
    dataset = LeRobotDataset("local/relative", root=root)
    np.testing.assert_allclose(dataset.meta.stats["action"]["min"], chunks(root, CHUNK).min(0), atol=1e-5)


def test_chunk_size_falls_back_to_the_policys_default(root):
    """pi0's preset sets none; LeRobot's is 50, longer than these 19-frame episodes."""
    assert not any(f.startswith("--policy.chunk_size") for f in flags_for("pi0"))
    with pytest.raises(SystemExit, match="chunk size of 50"):
        relative.write_action_stats(root, flags_for("pi0"))


def test_a_joint_the_exclusion_would_catch_is_refused(root):
    """LeRobot matches by substring, ignoring case: "Arm.joint_1" is inside "follower-arm.joint_1"."""
    before = stats_of(root)
    with pytest.raises(SystemExit, match="follower-arm.joint_1"):
        relative.write_action_stats(root, flags_for(grippers=["claw", "Arm"], gripper_key="joint_1"))
    assert stats_of(root) == before


# --- LeRobot's processors, built the way lerobot-train builds them ---


@pytest.fixture
def stub_tokenizer(monkeypatch):
    """pi05's tokenizer is a gated Hugging Face download, and its tokens don't matter to these tests."""
    import torch
    from lerobot.processor import tokenizer_processor

    class Stub:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            return cls()

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)
            (path / "tokenizer_config.json").write_text("{}")

        def __call__(self, text, *, max_length, **kwargs):
            shape = (len(text), max_length)
            return {"input_ids": torch.zeros(shape, dtype=torch.long),
                    "attention_mask": torch.ones(shape, dtype=torch.long)}

    monkeypatch.setattr(tokenizer_processor, "AutoTokenizer", Stub)


def policy_config(policy, root, flags):
    """The --policy.* flags parsed as LeRobot parses them, plus what make_policy takes from the dataset."""
    import dataclasses

    import draccus
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies import factory  # noqa: F401 - registers the policy configs
    from lerobot.utils.feature_utils import dataset_to_policy_features

    keys = ("type", "chunk_size", "n_action_steps", "use_relative_actions", "relative_exclude_joints")
    argv = [f for f in flags if f.partition("=")[0] in [f"--policy.{k}" for k in keys]]
    argv.append("--policy.device=cpu")
    wrapper = dataclasses.make_dataclass("Flags", [("policy", PreTrainedConfig)])
    cfg = draccus.parse(wrapper, args=argv).policy
    meta = LeRobotDatasetMetadata("local/relative", root=root)
    features = dataset_to_policy_features(meta.features)
    cfg.output_features = {k: v for k, v in features.items() if k == "action"}
    cfg.input_features = {k: v for k, v in features.items() if k != "action"}
    cfg.action_feature_names = list(meta.features["action"]["names"])
    return cfg, meta


def train_processors(cfg, meta, tmp_path):
    """As lerobot_train.py does for pi05: it loads the base checkpoint's saved pipelines (here: ones saved with
    relative actions off, like lerobot/pi05_base's) with overrides."""
    import dataclasses

    from lerobot.policies.factory import make_pre_post_processors

    base = tmp_path / "base"
    off = dataclasses.replace(cfg, use_relative_actions=False, relative_exclude_joints=["gripper"],
                              action_feature_names=None)
    for pipeline in make_pre_post_processors(off):
        pipeline.save_pretrained(base)
    return make_pre_post_processors(
        cfg, pretrained_path=str(base), dataset_stats=meta.stats,
        preprocessor_overrides={
            "normalizer_processor": {"stats": meta.stats,
                                     "features": {**cfg.input_features, **cfg.output_features},
                                     "norm_map": cfg.normalization_mapping},
            "relative_actions_processor": {"enabled": True, "exclude_joints": cfg.relative_exclude_joints,
                                           "action_names": cfg.action_feature_names},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {"stats": meta.stats, "features": cfg.output_features,
                                       "norm_map": cfg.normalization_mapping},
            "absolute_actions_processor": {"enabled": True},
        })


def sample(root):
    """One batched observation and its absolute action chunk."""
    import torch

    data = read_data(root)
    state = torch.tensor(np.stack(data["observation.state"].to_numpy()[7:8]))
    action = torch.tensor(np.stack(data["action"].to_numpy()[7:7 + CHUNK]))[None]
    return state, action


def round_trip(pre, post, root):
    import torch

    state, action = sample(root)
    batch = {"observation.state": state, "action": action, "task": ["pick"],
             "observation.images.cam": torch.zeros(1, 3, 64, 64)}
    target = pre(batch)["action"]
    return target, post(target), state.numpy(), action.numpy()


def test_processors_train_on_offsets_and_the_package_returns_positions(root, tmp_path, stub_tokenizer):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.processor import RelativeActionsProcessorStep

    flags = flags_for(extra=[f"--policy.chunk_size={CHUNK}", f"--policy.n_action_steps={CHUNK}"])
    relative.write_action_stats(root, flags)
    cfg, meta = policy_config("pi05", root, flags)
    pre, post = train_processors(cfg, meta, tmp_path)

    [step] = [s for s in pre.steps if isinstance(s, RelativeActionsProcessorStep)]
    assert step.enabled and step._build_mask(len(NAMES)) == MASK.astype(bool).tolist()
    target, back, state, action = round_trip(pre, post, root)
    q01, q99 = (np.array(meta.stats["action"][k]) for k in ("q01", "q99"))
    offsets = (target.numpy() + 1) / 2 * (q99 - q01) + q01  # QUANTILES undone
    np.testing.assert_allclose(offsets, action - state[:, None] * MASK, atol=1e-4)
    np.testing.assert_allclose(back.numpy(), action, atol=1e-4)

    # Save as lerobot-train does, package, and load as viam-labs:vla:policy does.
    saved = tmp_path / "run" / "checkpoints" / "000001" / "pretrained_model"
    pre.save_pretrained(saved)
    post.save_pretrained(saved)
    (saved.parent.parent / "last").symlink_to("000001")
    package(tmp_path / "run", root, tmp_path / "out")
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(tmp_path / "out"))
    _, back, _, action = round_trip(pre, post, root)
    np.testing.assert_allclose(back.numpy(), action, atol=1e-4)


def test_lerobot_train_takes_nothing_about_relative_actions_from_the_base(tmp_path, monkeypatch):
    """The pre-flight relies on it: with --policy.type the config is class defaults plus flags, so only the
    base's saved processors can turn relative actions on unasked."""
    import draccus
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies import factory  # noqa: F401 - registers the policy configs

    (tmp_path / "config.json").write_text(json.dumps({"type": "pi05", "use_relative_actions": True}))
    argv = train_flags(args(policy="pi05", pretrained=str(tmp_path)), dataset_root="/d", output_dir=tmp_path / "run")
    argv = [f for f in argv if f.startswith(("--policy.", "--peft.", "--dataset.", "--output_dir"))]
    monkeypatch.setattr("sys.argv", ["lerobot-train", *argv])
    cfg = draccus.parse(TrainPipelineConfig, args=argv)
    cfg.validate()
    assert str(cfg.policy.pretrained_path) == str(tmp_path) and cfg.policy.use_relative_actions is False


def test_the_preflight_reads_a_preprocessor_as_lerobot_saves_it(root, tmp_path, stub_tokenizer):
    from lerobot.policies.factory import make_pre_post_processors

    from model import training
    from model.args import parse_args

    cfg, _ = policy_config("pi05", root, flags_for("pi05"))
    pre, _ = make_pre_post_processors(cfg)
    pre.save_pretrained(tmp_path / "base")
    (tmp_path / "base" / "config.json").write_text(json.dumps({"type": "pi05", "chunk_size": 50}))
    argv = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s", "--model_output_directory=o",
            "--arm=a", "--cameras=c", "--policy=pi05", f"--pretrained={tmp_path / 'base'}"]
    with pytest.raises(SystemExit, match="--relative_actions=true"):
        training.check_checkpoint(parse_args(argv))

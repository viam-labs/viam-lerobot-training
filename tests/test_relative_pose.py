import numpy as np
import pytest

from model import relative_pose


def test_relative_target_wrap_and_rotation():
    poses = np.array([[0., 1., -179.], [0., 2., 179.]])
    poses[:, 2] = np.deg2rad(poses[:, 2])
    local = relative_pose.relative(np.array([0, 0, np.deg2rad(179)]), poses)
    np.testing.assert_allclose(local[:, 2], np.deg2rad([2, 0]), atol=1e-6)
    local = relative_pose.relative(np.array([0, 0, np.pi/2]), poses)
    np.testing.assert_allclose(local[:, :2], [[1, 0], [2, 0]], atol=1e-6)


@pytest.mark.lerobot
@pytest.mark.parametrize("joints", [2, 24])
def test_pose_windows_use_lerobot_split_and_exclude_padding(tmp_path, monkeypatch, joints):
    import torch
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    features = {k: {"dtype": "float32", "shape": (n,), "names": [str(i) for i in range(n)]}
                for k, n in (("observation.state", joints+2), ("action", joints+3), ("base_origin", 3))}
    root = tmp_path / "ds"
    ds = LeRobotDataset.create(repo_id="viam/dataset", root=root, fps=10, features=features)
    # LeRobot stores an unordered set of tasks per episode. Force "lift" first in the
    # metadata while the first frames have different instructions.
    save = ds.meta.save_episode

    def ordered_tasks(index, length, tasks, *args, **kwargs):
        return save(index, length, sorted(tasks), *args, **kwargs)

    monkeypatch.setattr(ds.meta, "save_episode", ordered_tasks)
    for step, task in [(.1, "reach left"), (.2, "reach right"), (.5, "reach left")]:
        poses = np.array([[5+i*step, 2, 0] for i in range(5)], dtype=np.float32)
        for i in range(4):
            ds.add_frame({"task": task if i < 2 else "lift", "action": np.r_[np.ones(joints, dtype=np.float32), poses[i+1]],
                          "base_origin": poses[i], "observation.state": np.full(joints+2, step, dtype=np.float32)})
        ds.save_episode()
    ds.finalize()
    cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id="viam/dataset", root=str(root), eval_split=.1),
                              policy=PI05Config(device="cpu", chunk_size=3, n_action_steps=3))
    train, evaluation = relative_pose.make_train_eval_datasets(cfg)
    assert train.episodes == [0, 1] and evaluation.episodes == [2]
    for dataset in (train, evaluation):
        stats = dataset.meta.stats["action"]
        assert stats["max"][-3] == pytest.approx(.6, abs=1e-6)
        # Four starts at offset 0, three at 1, two at 2. Repeated padding is excluded.
        assert stats["mean"][-3] == pytest.approx(.15 * (4 + 3*2 + 2*3) / 9, abs=1e-6)
    batch = next(iter(torch.utils.data.DataLoader(train, batch_size=3)))
    assert "base_origin" not in batch
    np.testing.assert_allclose(batch["action"][0, :, -3], [.1, .2, .3], atol=1e-6)
    np.testing.assert_allclose(batch["action"][2, :, -3], [.1, .2, .2], atol=1e-6)
    assert torch.all(batch["action"][:, :, :-3] == 1)
    assert evaluation[0]["action"][2, -3] == pytest.approx(1.5)
    assert "base_origin" not in evaluation[0]

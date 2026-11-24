import pytest

pytestmark = pytest.mark.lerobot


def test_weighter_gets_unwrapped_policy(monkeypatch):
    from model import launch

    seen = []
    monkeypatch.setattr(launch, "_make_sample_weighter", lambda config, policy, *a, **k: seen.append(policy))
    inner = object()
    wrapped = type("DDP", (), {"module": inner})()
    launch.sample_weighting.make_sample_weighter("cfg", wrapped, "cuda")
    launch.sample_weighting.make_sample_weighter("cfg", inner, "cuda")
    assert seen == [inner, inner]

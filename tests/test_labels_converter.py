from model import training


def test_installs_only_when_commit_differs(monkeypatch):
    calls = []
    monkeypatch.setattr(training.subprocess, "run", lambda cmd, check: calls.append(cmd))
    monkeypatch.setattr(training, "versions", lambda: {"viam-sequence-to-lerobot": "0.1.0+3215dc0ff91e"})
    training.ensure_labels_converter()
    assert len(calls) == 1 and "--no-deps" in calls[0] and calls[0][-1].endswith(training.LABELS_CONVERTER_COMMIT)
    monkeypatch.setattr(training, "versions", lambda: {"viam-sequence-to-lerobot": "0.1.0+" + training.LABELS_CONVERTER_COMMIT[:12]})
    training.ensure_labels_converter()
    assert len(calls) == 1

import json
import subprocess
import sys
import textwrap

import pytest

import os

from model.earlystop import EarlyStop, best_saved, prune, watch


def ev(step, loss):
    return {"step": step, "mode": "eval", "eval_loss": loss}


def test_tracks_best_and_resets_on_improvement():
    es = EarlyStop(patience=2)
    assert not es.update([ev(10, 1.0), ev(20, 0.5), {"step": 25, "mode": "train", "loss": 9}, ev(30, 0.6)])
    assert (es.best_step, es.best_loss, es.stale) == (20, 0.5, 1)
    assert not es.update([ev(40, 0.4)]) and (es.best_step, es.stale) == (40, 0)


def test_patience_exhaustion_stops_and_records_the_step():
    es = EarlyStop(patience=2)
    assert not es.update([ev(10, 1.0), ev(20, 1.1)])
    assert es.update([ev(30, 1.2)])
    assert (es.best_step, es.last_step) == (10, 30)


def test_min_delta_requires_a_real_improvement():
    es = EarlyStop(patience=2, min_delta=0.1)
    assert es.update([ev(10, 1.0), ev(20, 0.95), ev(30, 0.91)])  # neither beat 1.0 - 0.1
    assert es.best_step == 10


def test_patience_zero_never_stops_but_still_tracks_best():
    es = EarlyStop()
    assert not es.update([ev(s, 1.0 + s) for s in range(1, 50)])
    assert es.best_step == 1


def test_nan_eval_counts_as_no_improvement():
    es = EarlyStop(patience=1)
    assert es.update([ev(10, 1.0), ev(20, float("nan"))]) and es.best_step == 10


def make_ckpt(ckpts, step, complete=True):
    d = ckpts / f"{step:06d}"
    (d / "pretrained_model").mkdir(parents=True)
    if complete:
        (d / "training_state").mkdir()
    return d


def test_prune_keeps_best_newest_and_incomplete(tmp_path):
    ck = tmp_path / "checkpoints"
    for s in (1000, 2000, 3000, 4000):
        make_ckpt(ck, s)
    make_ckpt(ck, 5000, complete=False)  # being written: newer than last
    (ck / "last").symlink_to("004000")
    prune(ck, {2000})
    assert sorted(p.name for p in ck.iterdir()) == ["002000", "004000", "005000", "last"]
    assert (ck / "last").resolve().name == "004000"


def test_prune_survives_lerobots_unlink_then_symlink(tmp_path):
    ck = tmp_path / "checkpoints"
    make_ckpt(ck, 1000); make_ckpt(ck, 2000)
    (ck / "last").symlink_to("002000")
    (ck / "last").unlink()  # the window between lerobot's unlink and symlink
    prune(ck, set())  # must not raise, must not delete
    assert (ck / "001000").exists()
    (ck / "last").symlink_to("002000")
    prune(ck, set())
    assert not (ck / "001000").exists() and (ck / "002000").exists()
    assert os.readlink(ck / "last") == "002000"


def test_best_saved_prefers_the_best_step_then_the_lowest_loss_with_a_save(tmp_path):
    ck = tmp_path / "checkpoints"
    for s in (10, 40):
        make_ckpt(ck, s)
    make_ckpt(ck, 20, complete=False)
    es = EarlyStop(); es.update([ev(10, 0.9), ev(20, 0.7), ev(30, 0.5), ev(40, 0.8)])
    assert es.best_step == 30 and best_saved(es, ck) == 40  # 20 is incomplete, 30 was never saved
    make_ckpt(ck, 30)
    assert best_saved(es, ck) == 30
    assert best_saved(EarlyStop(), ck) is None


def test_prune_does_nothing_without_a_last_link(tmp_path):
    ck = tmp_path / "checkpoints"
    make_ckpt(ck, 1000)
    prune(ck, set())
    assert (ck / "001000").exists()


FAKE_CHILD = textwrap.dedent('''
    import json, os, sys, time
    metrics, run = sys.argv[1], sys.argv[2]
    ck = os.path.join(run, "checkpoints"); os.makedirs(ck)
    for step, loss in [(10, 1.0), (20, 0.5), (30, 0.7), (40, 0.8), (50, 0.9)]:
        with open(metrics, "a") as f:  # eval first, then save, as lerobot does
            f.write(json.dumps({"step": step, "mode": "eval", "eval_loss": loss}) + "\\n")
        d = os.path.join(ck, f"{step:06d}")
        os.makedirs(d + "/pretrained_model"); os.makedirs(d + "/training_state")
        open(d + "/pretrained_model/model.safetensors", "w").write(str(step))
        tmp = os.path.join(ck, "last.tmp"); os.symlink(f"{step:06d}", tmp); os.replace(tmp, os.path.join(ck, "last"))
        time.sleep(0.3)
    time.sleep(60)
''')


def test_watch_stops_a_real_child_and_keeps_the_best(tmp_path):
    metrics, run = tmp_path / "m.jsonl", tmp_path / "run"
    proc = subprocess.Popen([sys.executable, "-c", FAKE_CHILD, str(metrics), str(run)], start_new_session=True)
    es = EarlyStop(patience=2)
    stop_step, best_ckpt = watch(proc, metrics, run / "checkpoints", es, poll=0.05, grace=5)
    assert proc.poll() is not None and proc.returncode != 0
    assert (stop_step, es.best_step, best_ckpt) == (40, 20, 20)
    left = sorted(p.name for p in (run / "checkpoints").iterdir() if p.name.isdigit())
    assert "000020" in left and "000010" not in left  # best kept, old one pruned
    assert (run / "checkpoints" / "last").resolve().name in left


def test_watch_returns_when_the_child_exits_by_itself(tmp_path):
    metrics = tmp_path / "m.jsonl"
    code = f"import json; open({str(metrics)!r}, 'w').write(json.dumps({ev(5, 1.0)!r}) + chr(10))"
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    es = EarlyStop(patience=3)
    assert watch(proc, metrics, tmp_path / "checkpoints", es, poll=0.05) == (None, None)
    assert es.best_step == 5 and proc.returncode == 0


def test_watch_survives_a_failing_poll(tmp_path, monkeypatch):
    monkeypatch.setattr("model.earlystop.prune", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    assert watch(proc, tmp_path / "m.jsonl", tmp_path / "checkpoints", EarlyStop(), poll=0.05) == (None, None)

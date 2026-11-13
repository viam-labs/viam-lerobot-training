import json
import math

import numpy as np

from model.metrics import ViamLogger, model_metrics, read_rows, summarize


def test_logger_appends_one_json_row_per_call(tmp_path, monkeypatch):
    path = tmp_path / "m.jsonl"
    monkeypatch.setenv("VIAM_METRICS_PATH", str(path))
    log = ViamLogger(cfg=None)
    log.log_dict({"loss": 0.5, "lr": 1e-4}, 100)
    log.log_dict({"eval_loss": 0.7}, step=100, mode="eval")
    log.log_policy("x"); log.log_video("v", 1); log.finish()
    rows = read_rows(path)
    assert rows == [{"step": 100, "mode": "train", "loss": 0.5, "lr": 1e-4},
                    {"step": 100, "mode": "eval", "eval_loss": 0.7}]


def test_logger_converts_numpy_and_drops_bool_and_nested(tmp_path, monkeypatch):
    path = tmp_path / "m.jsonl"
    monkeypatch.setenv("VIAM_METRICS_PATH", str(path))
    ViamLogger(None).log_dict({"loss": np.float32(0.5), "n": np.int64(3), "ok": True,
                               "overall": {"a": 1}, "s": "x"}, 1)
    assert read_rows(path) == [{"step": 1, "mode": "train", "loss": 0.5, "n": 3}]


def test_nan_round_trips_through_the_file(tmp_path, monkeypatch):
    path = tmp_path / "m.jsonl"
    monkeypatch.setenv("VIAM_METRICS_PATH", str(path))
    ViamLogger(None).log_dict({"loss": math.nan}, 1)
    assert math.isnan(read_rows(path)[0]["loss"])


def test_model_metrics_is_lists_of_finite_values():
    rows = [{"step": 1, "mode": "train", "loss": 1.0, "grad_norm": math.nan, "lr": 1e-4},
            {"step": 2, "mode": "train", "loss": 0.5, "lr": 1e-4},
            {"step": 2, "mode": "eval", "eval_loss": 0.8}]
    m = model_metrics(rows)
    assert m["loss"] == [1.0, 0.5] and m["eval_loss"] == [0.8] and "grad_norm" not in m
    json.dumps(m, allow_nan=False)  # Viam's parser fails on NaN


def test_summary_reports_final_and_best():
    rows = [{"step": 1, "mode": "train", "loss": 1.0, "epochs": 0.5},
            {"step": 2, "mode": "train", "loss": 0.4, "epochs": 1.0},
            {"step": 2, "mode": "eval", "eval_loss": 0.6}]
    s = summarize(rows)
    assert s == {"steps": 2, "epochs": 1.0, "final_loss": 0.4, "best_loss": 0.4,
                 "final_eval_loss": 0.6, "best_eval_loss": 0.6}


def test_missing_metrics_file_reads_as_no_rows(tmp_path):
    assert read_rows(tmp_path / "absent.jsonl") == []


def test_truncated_last_line_is_skipped(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"step": 1, "mode": "train", "loss": 1.0}\n{"step": 2, "mo')
    assert read_rows(p) == [{"step": 1, "mode": "train", "loss": 1.0}]


def test_summary_of_no_rows_does_not_crash():
    assert summarize([])["steps"] == 0


def test_summary_ignores_non_finite_losses():
    rows = [{"step": 1, "mode": "train", "loss": 1.0},
            {"step": 2, "mode": "train", "loss": math.nan},
            {"step": 3, "mode": "train", "loss": 0.4},
            {"step": 4, "mode": "train", "loss": math.nan},
            {"step": 3, "mode": "eval", "eval_loss": 0.6},
            {"step": 4, "mode": "eval", "eval_loss": math.inf}]
    s = summarize(rows)
    assert (s["best_loss"], s["final_loss"]) == (0.4, 0.4)
    assert (s["best_eval_loss"], s["final_eval_loss"]) == (0.6, 0.6)
    json.dumps(s, allow_nan=False)


def test_summary_of_all_nan_is_none():
    rows = [{"step": 1, "mode": "train", "loss": math.nan},
            {"step": 1, "mode": "eval", "eval_loss": math.nan}]
    s = summarize(rows)
    assert s["best_loss"] is s["final_loss"] is s["best_eval_loss"] is s["final_eval_loss"] is None
    json.dumps(s, allow_nan=False)

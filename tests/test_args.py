import pytest

from model.args import parse_args

BASE = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s",
        "--model_output_directory=o", "--arm=xarm", "--cameras='a b'"]


def test_defaults():
    a = parse_args(BASE)
    assert a.arm == "xarm" and a.cameras == ["a", "b"] and a.grippers == []
    assert a.policy == "act" and a.extra == [] and a.fps == 10
    assert a.pretrained is None and a.steps is None and a.batch_size is None
    assert a.action_space == "joints"
    assert a.checkpoint == "best" and a.early_stop_patience == 0 and a.early_stop_min_delta == 0.0


def test_extra_is_split_and_unquoted():
    a = parse_args(BASE + ["--extra='--policy.chunk_size=50 --save_freq=100'"])
    assert a.extra == ["--policy.chunk_size=50", "--save_freq=100"]


def test_one_gripper_is_accepted():
    assert parse_args(BASE + ["--grippers=g"]).grippers == ["g"]


def test_ee_action_space_is_accepted():
    assert parse_args(BASE + ["--action_space=ee"]).action_space == "ee"


@pytest.mark.parametrize("bad, msg", [
    (["--arm='l r'"], "one arm"),
    (["--grippers='g1 g2'"], "at most one gripper"),
    (["--action_source=xarm"], "must differ"),
    (["--action_source=leader", "--grippers=g"], "arm-only"),
    (["--action_space=ee", "--action_source=leader"], "next_state"),
    (["--action_space=delta-ee"], "invalid choice"),
    (["--polciy=act"], "unrecognized"),
    (["--extra=--save_checkpoint=false"], "save_checkpoint"),
])
def test_bad_args_exit_2(bad, msg, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(BASE + bad)
    assert e.value.code == 2 and msg in capsys.readouterr().err


def test_quotes_survive_and_padding_is_stripped():
    assert parse_args(BASE + ["--task='say \"hi\"'"]).task == 'say "hi"'
    assert parse_args(BASE[:-2] + ["--arm=' xarm '", "--cameras=a"]).arm == "xarm"
    a = parse_args(BASE + ["--extra='--policy.foo=\"a b\" --steps=2'"])
    assert a.extra == ["--policy.foo=a b", "--steps=2"]


def test_save_checkpoint_space_form_refused(capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(BASE + ["--extra='--save_checkpoint false'"])
    assert e.value.code == 2 and "save_checkpoint" in capsys.readouterr().err


def test_early_stop_args():
    a = parse_args(BASE + ["--checkpoint=last", "--early_stop_patience=3", "--early_stop_min_delta=0.01"])
    assert (a.checkpoint, a.early_stop_patience, a.early_stop_min_delta) == ("last", 3, 0.01)


@pytest.mark.parametrize("bad", ["--early_stop_patience=-1", "--checkpoint=middle"])
def test_bad_early_stop_args_exit_2(bad):
    with pytest.raises(SystemExit) as e:
        parse_args(BASE + [bad])
    assert e.value.code == 2


@pytest.mark.parametrize("policy, want", [("act", "best"), ("diffusion", "last"), ("smolvla", "last"),
                                          ("pi0", "last"), ("pi05", "last"), ("cosmos3", "last"),
                                          ("cosmos3_edge", "last"), ("some_new_policy", "last")])
def test_checkpoint_default_depends_on_the_policy(policy, want):
    assert parse_args(BASE + [f"--policy={policy}"]).checkpoint == want


def test_explicit_checkpoint_wins_over_the_policy_default():
    assert parse_args(BASE + ["--policy=act", "--checkpoint=last"]).checkpoint == "last"
    assert parse_args(BASE + ["--policy=diffusion", "--checkpoint=best"]).checkpoint == "best"


def test_label_args():
    a = parse_args(BASE + ["--labels", "viam:o/l@1", "--label_mode", "rabc", "--policy=pi05"])
    assert a.labels == "viam:o/l@1" and a.label_mode == "rabc"
    assert parse_args(BASE).labels is None and parse_args(BASE).label_mode is None


def test_label_mode_needs_labels():
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--label_mode", "recap"])


def test_labels_needs_label_mode():
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--labels", "viam:o/l@1"])


def test_labels_reject_sample_weighting_extra():
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--labels=viam:o/l@1", "--label_mode=rabc", "--extra='--sample_weighting.type=rabc'"])


def test_rabc_needs_reduction_policy():
    base = BASE + ["--labels=viam:o/l@1"]
    with pytest.raises(SystemExit):
        parse_args(base + ["--label_mode=rabc", "--policy=act"])
    assert parse_args(base + ["--label_mode=rabc", "--policy=pi05"]).policy == "pi05"
    assert parse_args(base + ["--label_mode=recap", "--policy=act"]).label_mode == "recap"

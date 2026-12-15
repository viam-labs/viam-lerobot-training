import pytest

from model.args import parse_args

BASE = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s",
        "--model_output_directory=o", "--arm=xarm", "--cameras='a b'"]


def test_defaults():
    a = parse_args(BASE)
    assert a.arms == ["xarm"] and a.cameras == ["a", "b"] and a.grippers == []
    assert a.policy == "act" and a.extra == [] and a.fps == 10
    assert a.pretrained is None and a.steps is None and a.batch_size is None
    assert a.action_space == "joints"
    assert a.checkpoint == "best" and a.early_stop_patience == 0 and a.early_stop_min_delta == 0.0


def test_extra_is_split_and_unquoted():
    a = parse_args(BASE + ["--extra='--policy.chunk_size=50 --save_freq=100'"])
    assert a.extra == ["--policy.chunk_size=50", "--save_freq=100"]


def test_one_gripper_is_accepted():
    assert parse_args(BASE + ["--grippers=g"]).grippers == ["g"]


def test_gripper_endpoints_parse_and_must_differ():
    a = parse_args([*BASE, "--grippers=follower-gripper", "--gripper_open=100", "--gripper_closed=0"])
    assert (a.gripper_open, a.gripper_closed) == (100.0, 0.0)
    assert parse_args(BASE).gripper_open is None
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--grippers=g", "--gripper_open=5", "--gripper_closed=5"])
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--grippers=g", "--gripper_open=100"])  # both or neither
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--gripper_open=100", "--gripper_closed=0"])  # needs --grippers


def test_ee_action_space_is_accepted():
    assert parse_args(BASE + ["--action_space=ee"]).action_space == "ee"


@pytest.mark.parametrize("bad, msg", [
    (["--grippers='g1 g2'"], "one per arm"),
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
    assert parse_args(BASE[:-2] + ["--arm=' xarm '", "--cameras=a"]).arms == ["xarm"]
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


def test_arms_take_several_with_a_gripper_each():
    a = parse_args(BASE[:-2] + ["--arms='left-arm right-arm'", "--grippers='lg rg'", "--cameras=a",
                            "--action_space=ee"])
    assert a.arms == ["left-arm", "right-arm"] and a.grippers == ["lg", "rg"] and a.action_space == "ee"


@pytest.mark.parametrize("bad, msg", [
    (["--arms='l r'", "--action_source=leader"], "one arm"),
    (["--arms=''"], "at least one arm"),
    (["--arms='l r'", "--grippers='g g'"], "distinct"),
    (["--arms='l l'"], "distinct"),
])
def test_bad_arms_exit_2(bad, msg, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(BASE[:-2] + ["--cameras=a"] + bad)
    assert e.value.code == 2 and msg in capsys.readouterr().err


SENSOR = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s", "--model_output_directory=o",
          "--cameras=top-cam", "--sensor=push-state", "--state_keys='pusher goal'",
          "--state_names='pusher_x pusher_y goal_x goal_y'", "--action_key=decision", "--action_names='mode dx dy'"]


def test_a_sensor_replaces_the_arms():
    a = parse_args(SENSOR + ["--min_frames=1"])
    assert (a.arms, a.sensor, a.state_keys, a.action_key, a.min_frames) == ([], "push-state", ["pusher", "goal"],
                                                                             "decision", 1)
    assert a.state_names == ["pusher_x", "pusher_y", "goal_x", "goal_y"] and a.action_names == ["mode", "dx", "dy"]
    assert parse_args(BASE).min_frames == 10 and parse_args(BASE).sensor is None


@pytest.mark.parametrize("bad, msg", [
    (["--arms=xarm"], "replaces the arm"),
    (["--action_space=ee"], "replaces the arm"),
    (["--action_key="], "needs --state_keys"),
    (["--cameras='a b'"], "one camera"),
    (["--cameras=push-state"], "distinct"),
])
def test_bad_sensor_args_exit_2(bad, msg, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(SENSOR + bad)
    assert e.value.code == 2 and msg in capsys.readouterr().err


def test_sensor_keys_need_a_sensor_and_arms_are_still_required_without_one(capsys):
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--state_keys=pusher"])
    assert "need --sensor" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse_args(BASE[:-2] + ["--cameras=a"])
    assert "at least one arm" in capsys.readouterr().err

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


LABELS = ["--labels=viam:org/blocks-labels@1", "--label_mode=language"]


def refused(argv, msg, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(argv)
    assert e.value.code == 2 and msg in capsys.readouterr().err


def test_labels_and_mode_parse():
    a = parse_args([*BASE, "--policy=pi05", *LABELS])
    assert (a.labels, a.label_mode, a.checkpoint) == ("viam:org/blocks-labels@1", "language", "last")
    a = parse_args(BASE)
    assert a.labels is None and a.label_mode is None


@pytest.mark.parametrize("bad, msg", [
    (LABELS[:1], "go together"),
    (LABELS[1:], "go together"),
    (["--labels=org/blocks-labels@1", LABELS[1]], "viam:<org_id>/<model_name>@<version>"),
    (["--labels=viam:org/blocks-labels", LABELS[1]], "viam:<org_id>/<model_name>@<version>"),
    (["--labels=", LABELS[1]], "viam:<org_id>/<model_name>@<version>"),
    ([LABELS[0], "--label_mode=recap"], "invalid choice"),
])
def test_bad_labels_args_exit_2(bad, msg, capsys):
    refused([*BASE, "--policy=pi05", *bad], msg, capsys)


@pytest.mark.parametrize("policy", ["pi05", "pi0", "smolvla"])
def test_policies_that_take_labels(policy):
    assert parse_args([*BASE, f"--policy={policy}", *LABELS]).labels


@pytest.mark.parametrize("policy", ["act", "diffusion", "groot", "xvla", "cosmos3_edge", "evo1"])
def test_other_policies_refuse_labels(policy, capsys):
    refused([*BASE, f"--policy={policy}", *LABELS], f"not {policy}", capsys)


@pytest.mark.parametrize("extra", ["--dataset.streaming=true", "--dataset.streaming true", "--dataset.streaming",
                                   "--dataset.streaming=false --dataset.streaming=True"])
def test_labels_refuse_a_streaming_dataset(extra, capsys):
    refused([*BASE, "--policy=pi05", *LABELS, f"--extra='{extra}'"], "dataset.streaming", capsys)


def test_streaming_stays_allowed_without_labels_or_when_off():
    assert parse_args([*BASE, "--extra=--dataset.streaming=true"]).extra
    assert parse_args([*BASE, "--policy=pi05", *LABELS, "--extra=--dataset.streaming=false"]).extra


def test_labels_refuse_several_arms_in_ee_space(capsys):
    several = [*BASE[:-2], "--cameras=a", "--arms='l r'", "--policy=pi05"]
    refused([*several, "--action_space=ee", *LABELS], "several --arms", capsys)
    assert parse_args([*several, *LABELS])  # several arms by joints convert fine
    assert parse_args([*several, "--action_space=ee"])  # and without labels nothing changes
    assert parse_args([*BASE, "--policy=pi05", "--action_space=ee", *LABELS])


@pytest.mark.parametrize("extra", ["--policy.path=me/ckpt", "--policy.path me/ckpt"])
def test_extra_policy_path_is_refused(extra, capsys):
    refused([*BASE, "--policy=smolvla", f"--extra='{extra}'"], "--pretrained", capsys)


JOINT_GRIPPER = ["--policy=pi05", "--grippers=claw"]


def test_relative_actions_is_off_by_default_and_takes_true_or_false():
    assert parse_args(BASE).relative_actions is False
    for value, expected in (("true", True), ("false", False), ("'True'", True), ('"false"', False)):
        assert parse_args([*BASE, *JOINT_GRIPPER, f"--relative_actions={value}"]).relative_actions is expected
    assert parse_args([*BASE, "--relative_actions=false"]).relative_actions is False  # any policy, when off


@pytest.mark.parametrize("policy", ["pi0", "pi05"])
def test_relative_actions_policies(policy):
    assert parse_args([*BASE, f"--policy={policy}", "--relative_actions=true"]).relative_actions


@pytest.mark.parametrize("bad, msg", [
    (["--relative_actions=yes"], "true or false"),
    (["--relative_actions=true"], "pi0, pi05"),  # act
    (["--policy=smolvla", "--relative_actions=true"], "pi0, pi05"),
    (["--policy=pi05", "--action_space=ee", "--relative_actions=true"], "rotation"),
    (["--policy=pi05", "--extra=--policy.use_relative_actions=true"], "--relative_actions=true"),
    (["--policy=pi05", "--extra=--policy.use_relative_actions True"], "--relative_actions=true"),
    (["--policy=pi05", "--relative_actions=false", "--extra=--policy.use_relative_actions"], "--relative_actions=true"),
    (["--policy=pi05", "--relative_actions=true", "--extra=--policy.use_relative_actions=false"],
     "may not set --policy.use_relative_actions"),
    (["--policy=pi05", "--relative_actions=true", "--extra=--policy.relative_exclude_joints=[]"],
     "may not set --policy.relative_exclude_joints"),
])
def test_relative_actions_refusals(bad, msg, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(BASE + bad)
    assert e.value.code == 2 and msg in capsys.readouterr().err


def test_extra_may_still_say_relative_actions_are_off():
    parse_args([*BASE, "--policy=pi05", "--extra=--policy.use_relative_actions=false"])


@pytest.mark.parametrize("flag", ["--state_noise_std=0.2", "--state_dropout=0.25"])
def test_relative_actions_refuse_a_perturbed_state(flag, capsys):
    """state_aug changes observation.state before LeRobot subtracts it, so the targets would change with it."""
    refused([*BASE, "--policy=pi05", "--relative_actions=true", flag], "observation.state", capsys)
    assert parse_args([*BASE, "--policy=pi05", flag])
    assert parse_args([*BASE, "--policy=pi05", "--relative_actions=true", flag.split("=")[0] + "=0"])

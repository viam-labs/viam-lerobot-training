"""Steps after a command's end stay out of the loss, and out of the model's input."""

import inspect

import pytest
import torch

from model import command_loss, commands
from model.args import parse_args
from test_commands import BASE
from test_training import LABEL_ARGS

CHUNK, DIM = 20, 3
# Sample 0's command ends after 5 steps, sample 1's runs past the chunk.
PAD = torch.arange(CHUNK) >= torch.tensor([[5], [CHUNK]])


def classes():
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    return {"pi05": PI05Policy, "pi0": PI0Policy, "smolvla": SmolVLAPolicy}


@pytest.fixture
def policy_classes(monkeypatch):
    """The policy classes, with whatever install() wraps put back afterwards."""
    found = classes()
    for cls in found.values():
        monkeypatch.setattr(cls, "forward", cls.forward)
    monkeypatch.delenv(commands.ENV, raising=False)
    return found


def install(monkeypatch):
    monkeypatch.setenv(commands.ENV, "a table")
    command_loss.install()


def tiny(name, monkeypatch):
    """A real π0 or π0.5 small enough for the CPU. LeRobot has no small variant, so shrink what it builds."""
    import importlib

    from lerobot.configs.types import FeatureType, PolicyFeature

    modeling = importlib.import_module(f"lerobot.policies.{name}.modeling_{name}")
    config_class = getattr(importlib.import_module(f"lerobot.policies.{name}.configuration_{name}"),
                           f"{name.upper()}Config")
    monkeypatch.setattr(modeling, "get_gemma_config", lambda variant: modeling.GemmaConfig(
        width=16, depth=1, mlp_dim=32, num_heads=8, num_kv_heads=1, head_dim=8))  # 8 heads are hardcoded
    paligemma = modeling.PaliGemmaForConditionalGenerationWithPiGemma

    def small(config):
        vision = config.vision_config
        vision.hidden_size, vision.intermediate_size, vision.num_hidden_layers = 16, 32, 1
        vision.num_attention_heads, vision.projection_dim, vision.patch_size = 2, 16, 14
        return paligemma(config=config)

    monkeypatch.setattr(modeling, "PaliGemmaForConditionalGenerationWithPiGemma", small)
    torch.manual_seed(0)
    config = config_class(
        device="cpu", dtype=torch.float32, chunk_size=CHUNK, n_action_steps=CHUNK, image_resolution=(28, 28),
        max_state_dim=8, max_action_dim=8, gradient_checkpointing=False,
        input_features={"observation.images.cam": PolicyFeature(FeatureType.VISUAL, (3, 28, 28)),
                        "observation.state": PolicyFeature(FeatureType.STATE, (DIM,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (DIM,))})
    policy = getattr(modeling, f"{name.upper()}Policy")(config)
    noise = torch.randn(2, CHUNK, 8)
    policy.model.sample_noise = lambda shape, device: noise[:shape[0]]
    policy.model.sample_time = lambda bsize, device: torch.tensor([0.3, 0.7])[:bsize]
    return policy


def batch(pad=PAD):
    generator = torch.Generator().manual_seed(1)
    return {"observation.images.cam": torch.rand(2, 3, 28, 28, generator=generator),
            "observation.state": torch.rand(2, DIM, generator=generator),
            "observation.language.tokens": torch.tensor([[2, 5, 9], [2, 7, 4]]),
            "observation.language.attention_mask": torch.ones(2, 3, dtype=torch.bool),
            "action": torch.rand(2, CHUNK, DIM, generator=generator), "action_is_pad": pad.clone()}


def held(data, last):
    """`data` with sample 0's targets repeating step `last` after it."""
    action = data["action"].clone()
    action[0, last + 1:] = action[0, last]
    return {**data, "action": action}


def changed(data, sample, step):
    action = data["action"].clone()
    action[sample, step] += 3.0
    return {**data, "action": action}


def backward(policy, data, **kw):
    policy.zero_grad(set_to_none=True)
    loss, info = policy(data, **kw)
    loss.sum().backward()
    return loss.detach(), {n: p.grad.clone() for n, p in policy.named_parameters() if p.grad is not None}, info


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def per_step(policy, data):
    """LeRobot's loss for every step, as its own forward gets it from the inner model."""
    seen = []
    inner = policy.model.forward

    def record(*a, **kw):
        seen.append(inner(*a, **kw).detach())
        return seen[-1]

    policy.model.forward = record
    try:
        inspect.unwrap(type(policy).forward)(policy, data)
    finally:
        del policy.model.forward
    return seen[0][:, :, :DIM]


# --- the loss ---------------------------------------------------------------------------------------------------

@pytest.mark.lerobot
@pytest.mark.parametrize("name", ["pi05", "pi0"])
def test_steps_past_the_end_change_neither_loss_nor_gradient(policy_classes, monkeypatch, name):
    policy = tiny(name, monkeypatch)
    install(monkeypatch)
    data = batch()
    loss, grads, _ = backward(policy, data)
    assert grads and any(g.abs().sum() > 0 for g in grads.values())
    for step in (5, CHUNK - 1):
        other, other_grads, _ = backward(policy, changed(data, 0, step))
        assert torch.equal(other, loss) and same(other_grads, grads)
    other, other_grads, _ = backward(policy, changed(data, 0, 4))
    assert not torch.equal(other, loss) and not same(other_grads, grads)
    assert "forward" not in vars(policy.model), "the inner model is left as it was"


@pytest.mark.lerobot
@pytest.mark.parametrize("name", ["pi05", "pi0"])
def test_a_batch_with_nothing_masked_has_lerobots_own_loss(policy_classes, monkeypatch, name):
    policy = tiny(name, monkeypatch)
    data = batch(torch.zeros(2, CHUNK, dtype=torch.bool))
    before = {r: backward(policy, data, reduction=r) for r in ("mean", "none")}
    install(monkeypatch)
    for reduction, (loss, grads, info) in before.items():
        other, other_grads, other_info = backward(policy, data, reduction=reduction)
        assert torch.equal(other, loss) and same(other_grads, grads) and other_info == info


@pytest.mark.lerobot
@pytest.mark.parametrize("name", ["pi05", "pi0"])
def test_the_mean_is_over_counted_steps(policy_classes, monkeypatch, name):
    policy = tiny(name, monkeypatch)
    install(monkeypatch)
    data = batch(torch.arange(CHUNK) >= torch.tensor([[1], [CHUNK]]))
    steps = per_step(policy, held(data, 0))
    counted = torch.cat([steps[0, :1], steps[1]])
    loss, info = policy(data)
    assert loss.item() == pytest.approx(counted.mean().item(), rel=1e-5), "1 valid step weighs 1 step, not 20"
    assert info["loss_per_dim"] == pytest.approx(counted.mean(dim=0).tolist(), rel=1e-5)


@pytest.mark.lerobot
@pytest.mark.parametrize("name", ["pi05", "pi0"])
def test_no_reduction_gives_each_samples_mean_over_its_counted_steps(policy_classes, monkeypatch, name):
    policy = tiny(name, monkeypatch)
    install(monkeypatch)
    data = batch()
    steps = per_step(policy, held(data, 4))
    loss, info = policy(data, reduction="none")
    assert loss.shape == (2,)
    assert loss.tolist() == pytest.approx([steps[0, :5].mean().item(), steps[1].mean().item()], rel=1e-5)
    assert info["loss"] == pytest.approx(loss.mean().item())


@pytest.mark.lerobot
def test_the_wrapper_applies_under_a_lora_adapter(policy_classes, monkeypatch):
    from peft import LoraConfig, get_peft_model

    policy = tiny("pi05", monkeypatch)
    install(monkeypatch)  # before or after wrapping: the class is patched
    peft = get_peft_model(policy, LoraConfig(target_modules=["action_out_proj"]))
    data = batch()
    assert torch.equal(peft.forward(data)[0], peft.forward(changed(data, 0, 7))[0])


@pytest.mark.lerobot
def test_the_callers_batch_is_left_alone(policy_classes, monkeypatch):
    policy = tiny("pi05", monkeypatch)
    install(monkeypatch)
    data = batch()
    before = {k: (v, v.clone()) for k, v in data.items()}
    policy(data)
    assert data.keys() == before.keys()
    for key, (tensor, value) in before.items():
        assert data[key] is tensor and torch.equal(tensor, value), key


@pytest.mark.lerobot
def test_lerobots_pi05_loss_still_ignores_action_is_pad(policy_classes, monkeypatch):
    """If an upgrade starts masking, command_loss would mask twice: this is how we notice."""
    policy = tiny("pi05", monkeypatch)
    data = batch()
    unmasked = batch(torch.zeros(2, CHUNK, dtype=torch.bool))
    assert torch.equal(policy(data)[0], policy(unmasked)[0])
    assert not torch.equal(policy(data)[0], policy(changed(data, 0, 7))[0])


class SmolVLAStub:
    """What SmolVLAPolicy.forward reads of its policy, with a model whose every step sees every action."""

    def __init__(self):
        self.config = type("Config", (), {"adapt_to_pi_aloha": False, "max_action_dim": 32,
                                          "action_feature": type("Feature", (), {"shape": (DIM,)})(),
                                          "compile_model": False})()
        self.model = torch.nn.Module()
        self.model.forward = lambda *a: (a[5] - a[5].mean(dim=1, keepdim=True)) ** 2
        self.prepare_images = lambda batch: (None, None)
        self.prepare_state = lambda batch: None
        self.prepare_action = lambda batch: batch["action"]


@pytest.mark.lerobot
def test_smolvla_keeps_its_own_mask_and_loses_the_leak(policy_classes, monkeypatch):
    original = policy_classes["smolvla"].forward
    data = batch()
    stub = SmolVLAStub()
    assert not torch.equal(original(stub, data)[0], original(stub, changed(data, 0, 7))[0])
    install(monkeypatch)
    forward = policy_classes["smolvla"].forward
    for reduction in ("mean", "none"):
        assert torch.equal(forward(stub, data, reduction=reduction)[0],
                           forward(stub, changed(data, 0, 7), reduction=reduction)[0])
    assert torch.equal(forward(stub, data)[0], original(stub, held(data, 4))[0])
    assert torch.equal(data["action"], batch()["action"])


# --- install and the job ----------------------------------------------------------------------------------------

@pytest.mark.lerobot
def test_install_is_a_noop_without_the_env(policy_classes):
    before = {name: cls.forward for name, cls in policy_classes.items()}
    command_loss.install()
    assert {name: cls.forward for name, cls in policy_classes.items()} == before


def no_inner_model(self, batch, reduction="mean"):
    return self.compute_loss(batch, reduction)


def no_reduction(self, batch):
    return self.model.forward(self.prepare_action(batch))


@pytest.mark.lerobot
@pytest.mark.parametrize("name, forward", [("pi05", no_inner_model), ("pi0", no_reduction),
                                           ("smolvla", no_inner_model), ("smolvla", no_reduction)])
def test_install_stops_if_forward_lost_what_it_relies_on(policy_classes, monkeypatch, name, forward):
    monkeypatch.setattr(policy_classes[name], "forward", forward)
    with pytest.raises(AttributeError, match=f"{policy_classes[name].__name__}.forward"):
        install(monkeypatch)


def no_prepare_action(self, batch, reduction: str = "mean"):
    return self.model.forward(batch["action"])


def masks_itself(self, batch, reduction: str = "mean"):
    return self.model.forward(self.prepare_action(batch)) * ~batch["action_is_pad"].unsqueeze(-1)


@pytest.mark.lerobot
@pytest.mark.parametrize("name", ["pi05", "pi0"])
@pytest.mark.parametrize("forward, message", [(no_prepare_action, "no longer has.*prepare_action"),
                                              (masks_itself, "now reads 'action_is_pad'")])
def test_install_stops_if_pi_forward_changed_under_the_mask(policy_classes, monkeypatch, name, forward, message):
    monkeypatch.setattr(policy_classes[name], "forward", forward)
    with pytest.raises(AttributeError, match=f"{policy_classes[name].__name__}.forward {message}"):
        install(monkeypatch)


@pytest.mark.lerobot
@pytest.mark.parametrize("name, setting", [("pi05", dict(compile_model=True)), ("pi05", dict(rtc_training_max_delay=3)),
                                           ("pi0", dict(compile_model=True))])
def test_the_wrapper_refuses_settings_it_cannot_mask(policy_classes, monkeypatch, name, setting):
    policy = tiny(name, monkeypatch)
    install(monkeypatch)
    for key, value in setting.items():
        setattr(policy.config, key, value)
    with pytest.raises(RuntimeError, match=next(iter(setting))):
        policy(batch())


COMMANDS = ["--policy=pi05", *LABEL_ARGS, "--label_command_fraction=0.5"]


@pytest.mark.parametrize("extra", ["--policy.compile_model=true", "--policy.compile_model true",
                                   "--policy.compile_model", "--policy.rtc_training_max_delay=4"])
def test_the_job_refuses_what_the_mask_cannot_cover(extra, capsys):
    with pytest.raises(SystemExit) as stopped:
        parse_args([*BASE, *COMMANDS, f"--extra='{extra}'"])
    assert stopped.value.code == 2 and extra.split()[0].split("=")[0] in capsys.readouterr().err


def test_those_settings_are_fine_off_or_without_commands():
    parse_args([*BASE, *COMMANDS, "--extra='--policy.compile_model=false --policy.rtc_training_max_delay=0'"])
    parse_args([*BASE, "--policy=pi05", "--extra='--policy.compile_model=true --policy.rtc_training_max_delay=4'"])

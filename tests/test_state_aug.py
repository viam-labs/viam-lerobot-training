import torch

from model.state_aug import perturb

MEAN, STD = torch.tensor([500.0, 0.0, 1.0]), torch.tensor([50.0, 100.0, 0.5])
S = torch.tensor([600.0, -50.0, 0.0])


def test_off_is_identity():
    assert torch.equal(perturb(S, MEAN, STD, 0.0, 0.0), S)


def test_dropout_one_gives_mean():
    assert torch.equal(perturb(S, MEAN, STD, 0.2, 1.0), MEAN)


def test_noise_scales_with_each_std():
    g = torch.Generator().manual_seed(0)
    d = torch.stack([perturb(S, MEAN, STD, 0.2, 0.0, g) - S for _ in range(4000)])
    assert torch.allclose(d.std(0), STD * 0.2, rtol=0.1)
    assert torch.allclose(d.mean(0), torch.zeros(3), atol=1.0)

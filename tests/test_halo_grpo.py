"""Offline verification of RLR3 advantages and the Explicit GR step."""

from functools import partial
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from halo_grpo import (
    CHANNELS,
    _replace_advantages,
    _score_split,
    check_gr_settings,
    explicit_gr_backward,
    fp32_adapter_parameters,
    group_advantages,
)


def reward(fmt=0.0, ground=0.0, semantic=0.0, abstain=0.0, format_ok=1, essential_ok=1):
    return dict(zip(CHANNELS, (fmt, ground, semantic, abstain), strict=True),
                M_format=format_ok, M_essential=essential_ok)


def test_group_advantages_average_active_channels_and_keep_failed_rows_nonpositive():
    group = [reward(fmt=1, semantic=0, essential_ok=0), reward(fmt=0, semantic=1)]
    assert group_advantages(group) == [-0.5, 0.0]
    assert group_advantages(group, average=False) == [-1.0, 0.0]
    assert group_advantages([reward(semantic=-1, format_ok=0), reward(semantic=1, essential_ok=0)]) == [-1.0, 0.0]
    assert group_advantages([reward(), reward()]) == [0.0, 0.0]


def test_group_advantages_clips_both_tails_and_rejects_missing_channel():
    assert group_advantages([reward(ground=10), reward(), reward(), reward()])[0] == 1.0
    assert group_advantages([reward(ground=-10), reward(), reward(), reward()])[0] == -1.0
    with pytest.raises(ValueError, match="finite channels"):
        group_advantages([reward(), {"M_format": 1, "M_essential": 1}])
    with pytest.raises(ValueError, match="binary masks"):
        group_advantages([reward(format_ok=2), reward()])
    with pytest.raises(ValueError, match="at least two"):
        group_advantages([reward()])


def test_halo_tokenized_group_alignment():
    from datasets import Dataset

    original = Dataset.from_list([
        {"completions": ["a", "b"], "reward_components": [reward(ground=1), reward(ground=0)]},
        {"completions": ["c", "d"], "reward_components": [reward(ground=0), reward(ground=1)]},
    ])
    expanded = Dataset.from_dict({"group_id": [0, 0, 1, 1], "group_size": [2, 2, 2, 2],
                                  "advantage": [2.0, 2.0, 2.0, 2.0]})
    scores = _score_split(original)
    assert list(_replace_advantages(expanded, scores)["advantage"]) == [1.0, -1.0, -1.0, 1.0]
    with pytest.raises(ValueError, match="misaligned"):
        _replace_advantages(expanded.select([2, 3, 0, 1]), scores)
    with pytest.raises(ValueError, match="requires recorded reward_components"):
        _score_split(original.remove_columns("reward_components"))


@pytest.mark.parametrize("invalid", [(0.1, 1e-3, 1e-3), (0.0, -1, 1e-3), (0.0, 1e-3, 0)])
def test_gr_rejects_invalid_hyperparameters(invalid):
    with pytest.raises(ValueError, match="kl_beta=0.0"):
        check_gr_settings(*invalid)


def test_explicit_gr_quadratic_and_exception_restoration():
    torch = pytest.importorskip("torch")

    model = torch.nn.Module()
    model.lora_A = torch.nn.Parameter(torch.tensor([2.0, -1.0], dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="FP32"):
        fp32_adapter_parameters(model)
    parameters = fp32_adapter_parameters(model, restore=True)
    param = parameters[0]
    initial = param.detach().clone()
    diagonal = torch.tensor([2.0, 3.0])
    baseline = diagonal * initial

    def quadratic():
        return (0.5 * diagonal * param.square()).sum()

    loss = explicit_gr_backward(quadratic, parameters)
    assert loss.item() == 5.5
    assert param.grad.dtype == torch.float32
    torch.testing.assert_close(param.grad, baseline + 1e-3 * diagonal * baseline, atol=2e-6, rtol=0)
    assert torch.equal(param, initial)
    param.grad = None

    def bad_second_pass():
        if not torch.equal(param, initial):
            raise RuntimeError("perturbed forward failed")
        return quadratic()

    backward = partial(explicit_gr_backward, parameters=parameters)
    with pytest.raises(RuntimeError, match="perturbed forward failed"):
        backward(bad_second_pass)
    assert torch.equal(param, initial)
    assert param.grad is None

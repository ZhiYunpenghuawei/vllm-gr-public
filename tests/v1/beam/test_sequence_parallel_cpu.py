# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from vllm_gr.v1.beam.sequence_parallel import install_sequence_parallel

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


class _AddRMSNorm(torch.nn.Module):  # type: ignore[misc]
    def forward(
        self, hidden: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual.add_(hidden)
        hidden.copy_(residual * torch.rsqrt(residual.square().mean(dim=1, keepdim=True) + 1e-6))
        return hidden, residual


def _layer() -> SimpleNamespace:
    return SimpleNamespace(
        self_attn=SimpleNamespace(
            o_proj=SimpleNamespace(tp_size=4, bias=None, reduce_results=True)
        ),
        post_attention_layernorm=_AddRMSNorm(),
        input_layernorm=_AddRMSNorm(),
        mlp=SimpleNamespace(down_proj=SimpleNamespace(tp_size=4, bias=None, reduce_results=True)),
    )


def test_sequence_parallel_restores_rows_after_local_norm() -> None:
    # Reuse one installation across an uneven Prefill, a single live row and
    # a full Decode. Check both sides of the collectives on every rank.
    for rank in range(4):
        group = Mock(world_size=4, rank_in_group=rank)
        layer = _layer()
        model = SimpleNamespace(model=SimpleNamespace(layers=[layer], norm=_AddRMSNorm()))
        norm = layer.post_attention_layernorm
        cleanup = install_sequence_parallel(model, group)
        with cleanup:
            assert not layer.self_attn.o_proj.reduce_results
            with pytest.raises(ValueError, match="owning its reduction"):
                install_sequence_parallel(model, group)
            for rows in (1025, 1, 1024):
                group.reset_mock()
                parts = torch.arange(4 * rows * 3, dtype=torch.float32).view(4, rows, 3)
                residual = torch.arange(rows * 3, dtype=torch.float32).view(rows, 3)
                original = residual.clone()
                reference = _AddRMSNorm()(parts.sum(0), residual.clone())
                pad = (-rows) % 4
                reduced = F.pad(parts.sum(0), (0, 0, 0, pad))
                if rows == 1:
                    group.all_reduce.return_value = parts.sum(0)
                    actual = norm(parts[rank], residual)
                    group.all_reduce.assert_called_once()
                    group.reduce_scatter.assert_not_called()
                    torch.testing.assert_close(actual, reference)
                    continue
                packed = F.pad(reference[0], (0, 0, 0, pad))
                group.reduce_scatter.return_value = reduced.chunk(4)[rank].clone()
                group.all_gather.return_value = packed
                actual = norm(parts[rank], residual)
                group.reduce_scatter.assert_called_once()
                group.all_gather.assert_called_once()
                scatter = group.reduce_scatter.call_args
                gather = group.all_gather.call_args
                assert scatter.kwargs == gather.kwargs == {"dim": 0}
                torch.testing.assert_close(scatter.args[0], F.pad(parts[rank], (0, 0, 0, pad)))
                torch.testing.assert_close(gather.args[0], packed.chunk(4)[rank])
                torch.testing.assert_close(residual, original)
                torch.testing.assert_close(actual[0], reference[0])
                torch.testing.assert_close(
                    actual[1], F.pad(reference[1], (0, 0, 0, pad)).chunk(4)[rank]
                )
                assert all(tensor.is_contiguous() for tensor in actual)
                # The next norm consumes just this rank's residual, without
                # a second gather or reslicing it by global row index.
                group.reduce_scatter.return_value = reduced.chunk(4)[rank].clone()
                model.model.norm(parts[rank], actual[1])
                assert group.all_gather.call_count == 2
        cleanup.close()
        assert layer.self_attn.o_proj.reduce_results and "forward" not in vars(norm)
        assert layer.mlp.down_proj.reduce_results and "forward" not in vars(model.model.norm)


def test_sequence_parallel_rolls_back_on_incompatible_layer() -> None:
    first, second = _layer(), _layer()
    norm = first.post_attention_layernorm
    original = norm.forward
    norm.forward = original
    second.self_attn.o_proj.bias = torch.ones(3)
    model = SimpleNamespace(model=SimpleNamespace(layers=[first, second]))
    with pytest.raises(ValueError, match="bias-free"):
        install_sequence_parallel(model, SimpleNamespace(world_size=4, rank_in_group=1))
    assert norm.forward is original and first.self_attn.o_proj.reduce_results
    assert "forward" not in vars(second.post_attention_layernorm)

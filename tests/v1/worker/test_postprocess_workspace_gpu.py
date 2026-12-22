# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared CUDA workspace initialization, storage identity and load accounting."""

import os
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.gr_config import table_constraint, worker_config
from vllm_gr.v1.worker.cuda import gpu_postprocess_workspace as workspace_support

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


# ---------------------------------------------------------------------------
# Persistent postprocess workspace load hook
# ---------------------------------------------------------------------------


def test_postprocess_workspace_load_wrapper_initializes_after_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []

    def original(runner: Any, marker: Any) -> str:
        calls.append(("load", marker))
        return "loaded"

    def initialize(runner: Any) -> None:
        calls.append(("workspace", runner))

    monkeypatch.setattr(workspace_support, "initialize_beam_postprocess_workspaces", initialize)
    wrapped = workspace_support.make_load_model_with_beam_postprocess_workspace(original)
    runner = SimpleNamespace()

    assert wrapped(runner, "weights") == "loaded"
    assert calls == [("load", "weights"), ("workspace", runner)]
    assert workspace_support.make_load_model_with_beam_postprocess_workspace(wrapped) is wrapped


def test_postprocess_workspace_load_wrapper_accounts_device_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_pool = SimpleNamespace(device_memory_bytes=37)

    def original(runner: Any) -> str:
        # Native load_model recomputes this value on every model load.
        runner.model_memory_usage = 100
        return "loaded"

    monkeypatch.setattr(
        workspace_support,
        "initialize_beam_postprocess_workspaces",
        lambda runner: workspace_pool,
    )

    wrapped = workspace_support.make_load_model_with_beam_postprocess_workspace(original)
    runner = SimpleNamespace()

    assert wrapped(runner) == "loaded"
    assert runner.model_memory_usage == 137
    # Reusing an existing pool after reload must be accounted once relative
    # to the freshly measured model memory, rather than accumulated twice.
    assert wrapped(runner) == "loaded"
    assert runner.model_memory_usage == 137


def test_postprocess_workspace_initializer_is_noop_off_cuda() -> None:
    runner = SimpleNamespace(device=torch.device("cpu"))
    assert workspace_support.initialize_beam_postprocess_workspaces(runner) is None
    assert not hasattr(runner, "_beam_postprocess_workspaces")


@pytest.mark.parametrize("failure", ["load", "workspace"])  # type: ignore[misc]
def test_load_wrapper_propagates_failure_without_accounting(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from unittest.mock import Mock

    error = RuntimeError(failure)
    initialize = Mock(side_effect=error if failure == "workspace" else None)
    monkeypatch.setattr(workspace_support, "initialize_beam_postprocess_workspaces", initialize)

    def original(runner: Any) -> None:
        if failure == "load":
            raise error

    runner = SimpleNamespace(model_memory_usage=100)
    wrapped = workspace_support.make_load_model_with_beam_postprocess_workspace(original)
    with pytest.raises(RuntimeError) as caught:
        wrapped(runner)
    assert caught.value is error
    assert runner.model_memory_usage == 100
    assert initialize.call_count == (failure == "workspace")


@pytest.mark.parametrize("enable_radix_topk", [False, True])  # type: ignore[misc]
def test_postprocess_workspace_initializer_matches_v1_capacity_and_reuses_storage(
    monkeypatch: pytest.MonkeyPatch, enable_radix_topk: bool
) -> None:
    from unittest.mock import Mock

    from vllm_gr.config import SUPPORTED_BEAM_BATCH_SIZES, GRConfig
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
        BeamPostprocessWorkspaceKey,
    )

    capacity = max(SUPPORTED_BEAM_BATCH_SIZES)
    key = BeamPostprocessWorkspaceKey(4, 4, torch.float16)
    workspace = SimpleNamespace(
        key=key,
        max_batch=capacity,
        max_decode_steps=3,
        device_memory_bytes=0,
        radix_scratch=object() if enable_radix_topk else None,
    )
    allocate = Mock(return_value=workspace)
    monkeypatch.setattr(BeamPostprocessWorkspace, "allocate", allocate)
    runner = SimpleNamespace(
        device=torch.device("cuda"),
        model_config=SimpleNamespace(dtype=torch.float16),
        vllm_config=worker_config(
            GRConfig(
                beam_worker_decision=True,
                beam_max_width=4,
                beam_max_decode_steps=3,
                enable_radix_topk=enable_radix_topk,
            )
        ),
    )

    pool = workspace_support.initialize_beam_postprocess_workspaces(runner)
    assert pool.require(key) is workspace
    allocate.assert_called_once_with(
        max_batch=capacity,
        beam_width=4,
        top_k=4,
        max_decode_steps=3,
        device=runner.device,
        logits_dtype=torch.float16,
        enable_radix_topk=enable_radix_topk,
    )
    runner._beam_context = SimpleNamespace(max_batch=capacity)
    assert workspace_support.initialize_beam_postprocess_workspaces(runner) is pool
    assert allocate.call_count == 1

    runner._beam_context.max_batch = capacity - 1
    with pytest.raises(RuntimeError, match="geometry changed"):
        workspace_support.initialize_beam_postprocess_workspaces(runner)
    assert allocate.call_count == 1


def _flash_runner(
    *,
    constrained: bool = False,
    auto_group: bool = False,
    beam_width: int = 64,
    width_schedule: tuple[int, ...] | None = None,
    candidate_schedule: tuple[int, ...] | None = None,
    max_num_seqs: int = 8,
    max_decode_steps: int = 3,
    head_dtype: torch.dtype | None = None,
    **deployment: Any,
) -> Any:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        DeploymentOptions,
    )

    deployment_options = deployment
    if width_schedule is not None:
        deployment_options["beam_width"] = width_schedule
    if candidate_schedule is not None:
        deployment_options["candidate_width"] = candidate_schedule
    config = GRConfig(
        beam_worker_decision=True,
        beam_max_width=beam_width,
        beam_max_decode_steps=max_decode_steps,
        enable_radix_topk="auto" if auto_group else False,
        constraint=(
            table_constraint(max_top_k=beam_width)
            if constrained
            else ConstraintConfig(mode=ConstraintMode.NONE)
        ),
        deployment=DeploymentOptions(**deployment_options),
    )
    return SimpleNamespace(
        device=torch.device("cuda"),
        model=SimpleNamespace(lm_head=SimpleNamespace()),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            head_dtype=head_dtype,
            get_vocab_size=lambda: 176256,
        ),
        vllm_config=worker_config(
            config, SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
        ),
    )


@pytest.mark.parametrize("batches,keep", [((1,), "auto"), ((1, 2), 8)])  # type: ignore[misc]
def test_load_counts_contiguous_head_before_decode_budget(
    monkeypatch: pytest.MonkeyPatch, batches: tuple[int, ...], keep: str | int
) -> None:
    from vllm_gr.v1.worker.cuda import (
        decode_selection,
        gpu_beam_stage_runner,
        head_projection,
    )

    runner = _flash_runner(beam_width=512, beam_batch_sizes=batches, topk_keep=keep)
    weight = torch.empty((176384, 2048), dtype=torch.bfloat16, device="meta")
    for module in (head_projection, gpu_beam_stage_runner):
        monkeypatch.setattr(module, "unconstrained_head_weight", lambda worker: weight)
    event = Mock()
    monkeypatch.setattr(gpu_beam_stage_runner, "CUDAEvent", event)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    calibrate = Mock(return_value={})
    monkeypatch.setattr(decode_selection, "calibrate_workspace", calibrate)
    cls = workspace_support.BeamPostprocessWorkspace
    workspace = cls.allocate(
        max_batch=8,
        beam_width=512,
        top_k=512,
        max_decode_steps=3,
        device="meta",
        logits_dtype=torch.bfloat16,
    )
    base_bytes = workspace.device_memory_bytes
    monkeypatch.setattr(cls, "allocate", Mock(return_value=workspace))

    def memory_info(device: torch.device) -> tuple[int, int]:
        assert workspace.transposed_head is runner.model.lm_head._gr_unconstrained_head_layout[0]
        assert workspace.transposed_head is not None and workspace.transposed_head.is_contiguous()
        return 2**32, 2**32

    monkeypatch.setattr(torch.accelerator, "get_memory_info", memory_info)
    load = workspace_support.make_load_model_with_beam_postprocess_workspace(lambda worker: None)
    load(runner)
    layout = gpu_beam_stage_runner._get_unconstrained_head_layout(runner)
    assert layout is not None and layout[0] is workspace.transposed_head
    assert layout[0].stride() == (176384, 1)
    event.assert_called_once_with(external=True)
    assert workspace.decode_logits is not None
    assert runner.model_memory_usage == base_bytes + weight.nbytes + workspace.decode_logits.nbytes
    if keep == "auto":
        assert calibrate.call_args.args[2] is layout[0]
    else:
        calibrate.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("buffered_rows", "elements"),
    [
        (None, 1023 * 176384),  # No successful calibration.
        ((), 1023 * 176384),  # All winners stream.
        ((1024, 2048), 2048 * (176384 + 29696)),
        ((1024, 2048, 4096), 4096 * (176384 + 16384)),
    ],
)
def test_load_charges_only_retained_decode_logits(
    monkeypatch: pytest.MonkeyPatch, buffered_rows: tuple[int, ...] | None, elements: int
) -> None:
    from vllm_gr.v1.worker.cuda import decode_selection, head_projection

    runner = _flash_runner(beam_width=1024, beam_batch_sizes=(1, 2, 4))
    weight = torch.empty((176384, 2048), dtype=torch.bfloat16, device="meta")
    runner.model.lm_head._gr_unconstrained_head_layout = (weight.T.contiguous(), Mock())
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda worker: weight)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda device: (2**32, 2**32))
    cls = workspace_support.BeamPostprocessWorkspace
    workspace = cls.allocate(
        max_batch=8,
        beam_width=1024,
        top_k=1024,
        max_decode_steps=3,
        device="meta",
        logits_dtype=weight.dtype,
    )
    base_bytes = workspace.device_memory_bytes
    monkeypatch.setattr(cls, "allocate", Mock(return_value=workspace))
    plans = {
        (rows, 1024, cols): decode_selection.DecodeSelection(8, buffered=rows in buffered_rows)
        for rows, cols in ((1024, 29696), (2048, 29696), (4096, 16384))
        if buffered_rows is not None
    }
    calibrate = Mock(return_value=plans)
    monkeypatch.setattr(decode_selection, "calibrate_workspace", calibrate)
    load = workspace_support.make_load_model_with_beam_postprocess_workspace(lambda worker: None)
    load(runner)

    probe = calibrate.call_args.args[3]
    assert probe.numel() == 4096 * (176384 + 16384)
    assert workspace.decode_selections == plans
    logits = workspace.decode_logits
    assert logits is not None
    assert (logits is probe) == (elements == probe.numel())
    assert logits.untyped_storage().nbytes() == elements * weight.element_size()
    assert runner.model_memory_usage == base_bytes + elements * weight.element_size()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("batch", "limit", "free_mib", "fits"),
    [
        (4, "auto", 4096, True),
        (2, "auto", 4096, True),
        (4, 345, 4096, True),
        (4, 344, 4096, False),
        (4, "auto", 128, False),
    ],
)
@pytest.mark.parametrize("radix_oom", [True, False])  # type: ignore[misc]
def test_shared_decode_logits_follow_admission(
    radix_oom: bool,
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    limit: str | int,
    free_mib: int,
    fits: bool,
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection

    key = workspace_support.BeamPostprocessWorkspaceKey(1024, 1024, torch.bfloat16)
    workspace = SimpleNamespace(
        key=key,
        max_batch=8,
        max_decode_steps=3,
        device_memory_bytes=0,
        decode_logits=None,
        radix_scratch=None,
        selected_scores=[object()],
        topk_scores=[object()],
        topk_valid_mask=[object()],
        selection_scratch=object(),
    )
    radix_alloc = Mock(side_effect=torch.OutOfMemoryError if radix_oom else None)
    monkeypatch.setattr("vllm_gr.ops.cuda.beam_radix_topk.allocate_beam_radix_scratch", radix_alloc)
    group = Mock(return_value=(False, None))
    monkeypatch.setattr("vllm_gr.v1.worker.cuda.beam_selection_graph.calibrate_group", group)
    allocate = Mock(return_value=workspace)
    monkeypatch.setattr(workspace_support.BeamPostprocessWorkspace, "allocate", allocate)
    runner = _flash_runner(
        beam_width=1024,
        auto_group=True,
        topk_keep=8,
        decode_projection_budget_mb=limit,
        beam_batch_sizes=(1, batch),
    )
    weight = SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        shape=(176384, 2048),
        element_size=lambda: 2,
        device=runner.device,
        new_empty=Mock(return_value=torch.empty(1, device="meta", dtype=torch.bfloat16)),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda worker: weight)
    runner.model.lm_head._gr_unconstrained_head_layout = (torch.empty(1, device="meta"), Mock())
    probe = Mock(return_value=(free_mib * 2**20, 8192 * 2**20))
    monkeypatch.setattr(torch.accelerator, "get_memory_info", probe)
    if not fits:
        with pytest.raises(ValueError, match="345 whole MiB"):
            workspace_support.initialize_beam_postprocess_workspaces(runner, max_batch=8)
        weight.new_empty.assert_not_called()
        assert getattr(runner, "_beam_postprocess_workspaces", None) is None
        return
    pool = workspace_support.initialize_beam_postprocess_workspaces(runner, max_batch=8)
    assert workspace_support.initialize_beam_postprocess_workspaces(runner, max_batch=8) is pool
    allocate.assert_called_once()
    probe.assert_called_once_with(runner.device)
    assert workspace.auto_group and not allocate.call_args.kwargs["enable_radix_topk"]
    radix_alloc.assert_called_once_with(1, 1024, 1024, 1024, runner.device)
    if radix_oom:
        assert workspace.radix_scratch is None and not workspace.eager_radix
        group.assert_not_called()
    else:
        assert workspace.radix_scratch is radix_alloc.return_value
        assert group.call_count == 2
        assert group.call_args.kwargs == {"capture": False, "terminal": True}
    weight.new_empty.assert_called_once_with((1023 * 176384,))
    assert workspace.decode_logits is weight.new_empty.return_value
    assert not hasattr(workspace, "transposed_head")


def test_legacy_tile_budget_reports_workspace_migration(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.config import load_gr_config
    from vllm_gr.v1.worker.cuda import head_projection

    config = load_gr_config(
        overrides={
            "head_slice_max_mb": 128,
            "topk_keep": 8,
            "beam_width": [256, 256, 256],
            "candidate_width": [256, 256, 256],
            "beam_batch_sizes": [4],
            "constraint_mode": "none",
            "worker_decision": True,
            "enable_radix_topk": False,
        }
    )
    runner = _flash_runner(beam_width=256)
    runner.vllm_config = worker_config(config, runner.vllm_config)
    weight = torch.empty((176384, 2048), dtype=torch.bfloat16, device="meta")
    runner.model.lm_head._gr_unconstrained_head_layout = (weight.T.contiguous(), Mock())
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda worker: weight)
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda device: (2**32, 2**32))
    monkeypatch.setattr(
        workspace_support.BeamPostprocessWorkspace, "allocate", Mock(return_value=SimpleNamespace())
    )
    with pytest.raises(ValueError, match="344 whole MiB.*head_slice_max_mb.*budget_mb: auto"):
        workspace_support.initialize_beam_postprocess_workspaces(runner)


def test_stage_scratch_reuses_only_compatible_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    import weakref

    from vllm_gr.v1.beam.dispatch import GRStageKind
    from vllm_gr.v1.worker.cuda import gpu_beam_stage_runner as runner

    adapter = runner.GPUBeamStageRunner.__new__(runner.GPUBeamStageRunner)
    adapter.unconstrained_topk_scratch = {}
    allocate = runner.allocate_unconstrained_topk_scratch
    calls: list[tuple[int, int]] = []
    device = torch.device("meta")
    previous = None

    def track(**kwargs: Any) -> Any:
        if previous is not None:
            assert previous() is None
        calls.append((kwargs["batch_size"], kwargs["keep_limit"]))
        return allocate(**kwargs)

    monkeypatch.setattr(runner, "allocate_unconstrained_topk_scratch", track)
    for _ in range(2):
        for stage, rows, keep in ((GRStageKind.PREFILL, 4, 8), (GRStageKind.DECODE, 4096, 16)):
            scratch = adapter._selection_scratch(stage, rows, 176384, 1024, device, keep, None)
            assert scratch.local_keys.shape[0] == rows
    assert calls == [(4, 8), (4096, 16)]
    previous = weakref.ref(scratch.local_keys)
    del scratch
    adapter._selection_scratch(GRStageKind.DECODE, 8192, 176384, 1024, device, 16, None)
    assert calls[-1] == (8192, 16)
    previous = weakref.ref(adapter.unconstrained_topk_scratch[GRStageKind.DECODE].local_keys)
    adapter._selection_scratch(GRStageKind.DECODE, 8192, 176384, 1024, device, 8, None)
    assert calls[-1] == (8192, 8)


def test_decode_selection_revalidates_cached_choice(tmp_path: Path) -> None:
    from vllm_gr.v1.worker.cuda.decode_selection import DecodeSelection, _fastest

    reference = DecodeSelection(8)
    other = DecodeSelection(16, buffered=True)
    bits = torch.zeros(1, dtype=torch.float32)
    calls = []
    hint = tmp_path / "selection.hint"
    hint.write_bytes(b"1\n")

    def same(choice: DecodeSelection) -> None:
        calls.append(choice)
        bits.zero_()

    choices = [reference, other]
    assert _fastest(choices, same, (bits,), hint) == other
    assert calls == choices

    def changed(choice: DecodeSelection) -> None:
        bits.fill_(-0.0 if choice.buffered else 0.0)

    # Numerical equality is insufficient, even for a previously cached winner.
    for value in (b"1\n", b"123\n", b"invalid"):
        hint.write_bytes(value)
        assert _fastest(choices, changed, (bits,), hint) == reference

    def unavailable(choice: DecodeSelection) -> None:
        if choice.buffered:
            raise torch.OutOfMemoryError("scratch unavailable")

    assert _fastest(choices, unavailable, (bits,)) == reference

    from vllm_gr.ops.cuda.unconstrained_topk_mcap import FlashSelectionUnavailable

    def fallback(choice: DecodeSelection) -> None:
        if choice.backend == "flash":
            raise FlashSelectionUnavailable("unsupported call")

    hint.write_bytes(b"1\n")
    assert (
        _fastest([reference, DecodeSelection(8, backend="flash")], fallback, (bits,), hint)
        == reference
    )


def test_decode_budget_preserves_geometry_under_memory_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.v1.worker.cuda.postprocess_policy import (
        projection_budget,
        reserve_decode_logits,
    )

    cache = SimpleNamespace(gpu_memory_utilization=0.75, kv_cache_memory_bytes=128)
    runner = SimpleNamespace(vllm_config=SimpleNamespace(cache_config=cache))
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda device: (768, 1024))
    assert projection_budget(runner, torch.device("cuda"), DeploymentOptions()) == 384
    for limit, expected in ((1e300, 384), (1e-10, 0), (1 / 8192, 128)):
        settings = DeploymentOptions(decode_projection_budget_mb=limit)
        assert projection_budget(runner, torch.device("cuda"), settings) == expected
    options = DeploymentOptions()
    weight = torch.empty((176384, 8), dtype=torch.bfloat16, device="meta")
    required = 512 * 176384 * 2
    for cap in ("auto", 172.25, 512):
        settings = DeploymentOptions(decode_projection_budget_mb=cap)
        logits, minimum = reserve_decode_logits(weight, (1, 4), 128, settings, required)
        assert logits.shape == (512, 176384)
        assert minimum == logits.numel()
        assert settings.legacy_slice_bytes == 128 * 2**20
    with pytest.raises(ValueError, match=f"at least {required} bytes"):
        reserve_decode_logits(weight, (1, 4), 128, options, required - 1)
    alloc = Mock(side_effect=torch.OutOfMemoryError("allocation failed"))
    monkeypatch.setattr(weight, "new_empty", alloc)
    with pytest.raises(torch.OutOfMemoryError, match="allocation failed"):
        reserve_decode_logits(weight, (1, 4), 128, options, required)
    alloc.assert_called_once_with((512, 176384))

    # With two admitted requests the default K=512 shape uses streaming
    # arithmetic even if a larger buffer is affordable.
    head = torch.empty((176384, 2048), dtype=torch.bfloat16, device="meta")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    minimum = 1022 * head.shape[0]
    staged = 1024 * (head.shape[0] + 29696)
    for budget, size in ((2 * staged - 1, minimum), (2 * staged, staged)):
        shapes: dict[int, int] = {}
        buf, required_elements = reserve_decode_logits(
            head, (1, 2), 512, options, budget, calibration=shapes
        )
        assert shapes == {1024: 29696}
        assert required_elements == minimum
        assert buf.numel() == size
    shapes = {}
    buf, required_elements = reserve_decode_logits(
        head, (1, 2, 4), 512, options, 2**31, calibration=shapes
    )
    assert shapes == {1024: 29696, 2048: 29696}
    assert required_elements == minimum
    assert buf.numel() == 2048 * (176384 + shapes[2048])


@pytest.mark.parametrize(  # type: ignore[misc]
    ("rows", "k", "cols", "buffered", "expected"),
    [
        (1, 128, 176384, False, ["flash"]),
        (1, 1024, 176384, False, ["flash"]),
        (256, 256, 176384, False, ["flash"]),
        (257, 128, 176384, False, ["flash"]),
        (1024, 128, 29696, True, ["flash_wide", "flash_sliced"]),
        (1024, 256, 29696, False, ["flash_sliced"]),
        (1024, 512, 29696, False, ["flash_sliced"]),
        (2048, 1024, 29696, True, ["flash_wide", "flash_sliced"]),
        (4096, 256, 16384, True, ["flash_wide", "flash_sliced"]),
        (4096, 512, 16384, True, ["flash_wide", "flash_sliced"]),
        (1024, 192, 29696, False, []),
        (128, 2049, 176384, False, []),
    ],
)
def test_flash_candidates_follow_actual_storage(
    rows: int, k: int, cols: int, buffered: bool, expected: list[str]
) -> None:
    from vllm_gr.v1.worker.cuda.decode_selection import _flash_choices

    plans = _flash_choices(rows, 176384, k, 8, cols, buffered)
    assert [c.backend for c in plans] == expected
    assert all(c.buffered == (c.backend == "flash_wide") for c in plans)


@pytest.mark.parametrize("available", [True, False])  # type: ignore[misc]
def test_flash_sweep_binds_existing_storage(
    monkeypatch: pytest.MonkeyPatch, available: bool, tmp_path: Path
) -> None:
    from vllm_gr.v1.worker.cuda import decode_selection as ds

    observed = []
    probe = Mock(return_value=available)
    monkeypatch.setattr(ds, "flash_supported", probe)
    monkeypatch.setattr(ds, "version", lambda _: "0.7.6")
    storage = torch.empty(4 * 32768, dtype=torch.float16)
    head = torch.zeros((8, 32768), dtype=storage.dtype)

    def select(
        logits: torch.Tensor,
        temps: torch.Tensor,
        k: int,
        scratch: Any,
        *outputs: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        observed.append(scratch.select)
        if scratch.select == "flash":
            assert kwargs["require_flash"]
            assert scratch.flash_logits.data_ptr() == storage.data_ptr()
        for out in outputs:
            out.zero_()

    monkeypatch.setattr(ds, "unconstrained_topk_mcap_out", select)
    monkeypatch.setattr(ds, "rescore_full_candidates", Mock())
    monkeypatch.setattr(ds, "fastest_cuda", lambda choices, *args: choices[-1])
    choice = ds.calibrate_selection(head, storage, 4, 32768, 128, 8, tmp_path, full_logits=True)
    probe.assert_called_once()
    assert ("flash" in observed) == available
    assert (choice.backend == "flash") == available
    # A previously successful backend must never be loaded on an ineligible device.
    probe.return_value = False
    assert (
        ds.calibrate_selection(head, storage, 4, 32768, 128, 8, tmp_path, full_logits=True).backend
        == "i64"
    )


@pytest.mark.parametrize("method", ["i64", "flash_wide", "flash_sliced"])  # type: ignore[misc]
def test_only_sliced_winner_uses_slice_order_cache(
    method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda import slice_order_cache
    from vllm_gr.v1.worker.cuda.decode_selection import DecodeSelection

    head = SimpleNamespace()
    pool = workspace_support.BeamPostprocessWorkspacePool()
    workspace = SimpleNamespace(
        key=workspace_support.BeamPostprocessWorkspaceKey(128, 128, torch.bfloat16),
        decode_selections={(1024, 128, 29696): DecodeSelection(8, backend=method)},
    )
    pool.add(cast(Any, workspace))
    runner = SimpleNamespace(
        _beam_postprocess_workspaces=pool, get_model=lambda: SimpleNamespace(lm_head=head)
    )
    digest = Mock(return_value="test-model")
    monkeypatch.setattr(slice_order_cache, "_weight_digest", digest)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("VLLM_GR_SLICE_ORDER_CACHE", "1")
    slice_order_cache.prepare_slice_cache(runner)
    assert digest.call_count == int(method == "flash_sliced")
    assert hasattr(head, "_gr_slice_cache") == (method == "flash_sliced")


@pytest.mark.l1  # type: ignore[misc]
def test_cuda_admission_fixture_supports_unconstrained_head_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from tests.kernels import beam_stage_test_utils as builders
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        _get_unconstrained_head_layout,
    )
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    # Keep the real worker/model metadata while replacing device allocations.
    backend = Mock()
    backend.info.table_metadata.vocab_size = 32
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(builders, "_upload_cuda_backend", lambda *args, **kwargs: (backend, None))
    monkeypatch.setattr(BeamPostprocessWorkspace, "allocate", Mock())
    worker = builders.admission_worker(sliding_windows=())
    worker.model = SimpleNamespace()
    assert _get_unconstrained_head_layout(worker) is None


def test_slice_cache_ignores_bad_or_unusable_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda import slice_order_cache as storage
    from vllm_gr.v1.worker.cuda.head_projection import SliceOrder

    key = (0, 1024, 256, 4097, 2048)
    name = tmp_path / "0-1024-256-4097-2048.hint"
    # The final one-column slice cannot seed the running Top-K.
    for invalid in ("", "broken", "-2", "2", "3", "1" * 100):
        name.write_text(invalid + "\n")
        assert SliceOrder(key, storage.SliceOrderCache(tmp_path)).order() is None
    name.write_text("0\n")
    cache = storage.SliceOrderCache(tmp_path)
    assert SliceOrder(key, cache).order() == (0, 4096, 2048)
    monkeypatch.setattr(storage.os, "replace", Mock(side_effect=PermissionError))
    cache.save(key, 1)
    cache.drain()
    assert name.read_text() == "0\n"
    assert list(tmp_path.iterdir()) == [name]


def test_flash_sliced_missing_flashinfer_caches_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.ops.cuda import unconstrained_topk_mcap as mcap

    capability = Mock(return_value=mcap.FLASH_MIN_SHARED_MEMORY_PER_SM)
    monkeypatch.setattr(mcap, "_shared_memory_per_sm", capability)
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    mcap._flash_topk_kernel.cache_clear()
    try:
        assert mcap._flash_topk_kernel(0) is None
        assert mcap._flash_topk_kernel(0) is None
        capability.assert_called_once_with(0)
    finally:
        mcap._flash_topk_kernel.cache_clear()


def test_slice_cache_cleanup_without_orders(tmp_path: Path) -> None:
    from vllm_gr.v1.worker.cuda.head_projection import close_head_slice_workspace
    from vllm_gr.v1.worker.cuda.slice_order_cache import SliceOrderCache
    from vllm_gr.v1.worker.lm_head_cache import invalidate_slice_orders

    cache = SliceOrderCache(tmp_path)
    head = SimpleNamespace(_gr_slice_cache=cache)
    runner = SimpleNamespace(model=SimpleNamespace(lm_head=head))
    key = (0, 1024, 256, 4096, 2048)
    cache.save(key, 1)
    close_head_slice_workspace(runner)
    assert cache._writer is None
    assert SliceOrderCache(tmp_path).lookup(key) == 1

    cache.save(key, 0)
    invalidate_slice_orders(head)
    assert head._gr_slice_cache is None
    assert cache._writer is None
    assert SliceOrderCache(tmp_path).lookup(key) == 0


def test_slice_cache_tracks_backbone_reload_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.worker.gpu import model_runner as native

    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache
    from vllm_gr.v1.worker.cuda.slice_order_cache import prepare_slice_cache
    from vllm_gr.v1.worker.cuda.v2.model_runner import CudaGRModelRunnerV2
    from vllm_gr.v1.worker.lm_head_cache import _refresh_head_cache

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("VLLM_GR_SLICE_ORDER_CACHE", raising=False)
    model: Any = torch.nn.Module()
    model.backbone = torch.nn.Linear(4, 4, bias=False)
    model.lm_head = torch.nn.Linear(4, 32768, bias=False)
    monkeypatch.setattr(
        head_projection, "unconstrained_head_weight", lambda _: model.lm_head.weight
    )
    runner = cast(Any, CudaGRModelRunnerV2.__new__(CudaGRModelRunnerV2))
    runner.get_model = lambda: model
    from vllm_gr.v1.worker.cuda.decode_selection import DecodeSelection

    pool = runner._beam_postprocess_workspaces = workspace_support.BeamPostprocessWorkspacePool()
    selection_key = (1024, 256, 2048)
    plans = {selection_key: DecodeSelection(8, backend="flash_sliced")}
    pool.add(cast(Any, SimpleNamespace(key=0, decode_selections=plans)))
    runner.vllm_config = _flash_runner(beam_width=256, beam_batch_sizes=(4,)).vllm_config
    head = model.lm_head
    key = (0, 1024, 256, 4096, 2048)
    prepare_slice_cache(runner)
    initial = head._gr_slice_cache
    initial.save(key, 1)
    prepare_slice_cache(runner)
    assert initial._writer is None
    assert head_projection.head_slice_order(head, *key).order() == (2048, 0)
    restored = head._gr_slice_cache
    restored.save(key, 0)

    runner.vllm_config.speculative_config = None
    runner.reset_encoder_cache = Mock()
    runner.reset_mm_cache = Mock()
    upstream = Mock()
    digest = Mock(wraps=slice_order_cache._weight_digest)
    monkeypatch.setattr(native.GPUModelRunner, "on_target_weights_replaced", upstream)
    monkeypatch.setattr(slice_order_cache, "_weight_digest", digest)

    def reload(config: Any, target: Any, weights: Any, path: str | None, checkpoint: bool) -> None:
        assert not head._gr_slice_orders and head._gr_slice_cache is None
        assert not plans
        if path == "broken":
            raise RuntimeError("partial reload")
        with torch.no_grad():
            model.backbone.weight[-1, -1].add_(1)

    monkeypatch.setattr(native, "reload_weights", reload)
    runner.reload_weights(weights_iterator=iter(()))
    upstream.assert_called_once_with()
    assert not plans and head._gr_slice_cache is None
    digest.assert_not_called()
    plans[selection_key] = DecodeSelection(8, backend="flash_sliced")
    prepare_slice_cache(runner)
    digest.assert_called_once_with(model)
    assert restored._writer is None
    updated = getattr(head, "_gr_slice_cache", None)
    assert updated is not None
    assert updated.directory != initial.directory
    assert head_projection.head_slice_order(head, *key).order() is None
    updated.save(key, 1)
    # Native transfer refreshes the head and calls the completion hook directly.
    with torch.no_grad():
        head.weight[0, 0].add_(1)
    _refresh_head_cache(head, head)
    assert updated._writer is None and head._gr_slice_cache is None
    runner.on_target_weights_replaced()
    assert not plans and head._gr_slice_cache is None
    plans[selection_key] = DecodeSelection(8, backend="flash_sliced")
    prepare_slice_cache(runner)
    assert upstream.call_count == digest.call_count == 2
    transferred = getattr(head, "_gr_slice_cache", None)
    assert transferred is not None
    assert transferred.directory not in (initial.directory, updated.directory)
    assert head_projection.head_slice_order(head, *key).order() is None
    transferred.save(key, 1)

    with pytest.raises(RuntimeError, match="partial reload"):
        runner.reload_weights(weights_iterator=iter(()), weights_path="broken")
    assert upstream.call_count == digest.call_count == 2
    assert transferred._writer is None
    assert not head._gr_slice_orders and head._gr_slice_cache is None


def test_weight_digest_logs_the_parameter_that_disables_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda import slice_order_cache as storage

    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(4, 4, bias=False)
    model.bad = torch.nn.Parameter(torch.empty(4, 2).t())
    logger = Mock()
    monkeypatch.setattr(storage, "logger", logger)

    assert storage._weight_digest(model) is None
    assert logger.info.called
    assert any("bad" in str(call) for call in logger.info.call_args_list)


@pytest.mark.parametrize("length", [0, 1])  # type: ignore[misc]
def test_slice_cache_skips_unsupported_byte_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, length: int
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("VLLM_GR_SLICE_ORDER_CACHE", "1")
    runner = SimpleNamespace(_beam_postprocess_workspaces=SimpleNamespace(uses_flash_slices=True))
    model: Any = torch.nn.Module()
    model.scale = torch.nn.Parameter(torch.ones(2)[: 2 * length : 2])
    assert model.scale.is_contiguous() and model.scale.stride() == (2,)
    model.lm_head = torch.nn.Linear(4, 32768, bias=False)
    runner.get_model = lambda: model
    head = model.lm_head
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda _: head.weight)
    previous = head._gr_slice_cache = Mock()
    logger = Mock()
    monkeypatch.setattr(slice_order_cache, "logger", logger)

    slice_order_cache.prepare_slice_cache(runner)

    previous.drain.assert_called_once_with()
    assert head._gr_slice_cache is None
    assert any("scale" in str(call) for call in logger.info.call_args_list)
    plan = head_projection.head_slice_order(head, 0, 1024, 256, 32768, 16384)
    assert plan.cache is None and plan.order() is None


def test_weight_digest_skips_models_above_the_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda import slice_order_cache as storage

    model = torch.nn.Linear(4, 4, bias=False)
    assert len(storage._weight_digest(model) or "") == 64

    logger = Mock()
    monkeypatch.setattr(storage, "logger", logger)
    monkeypatch.setattr(storage, "MAX_DIGEST_BYTES", 16)
    assert storage._weight_digest(model) is None
    assert logger.info.called


def test_slice_cache_opt_out_keeps_in_memory_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache

    runner = SimpleNamespace(_beam_postprocess_workspaces=SimpleNamespace(uses_flash_slices=True))
    head = SimpleNamespace()
    runner.get_model = lambda: SimpleNamespace(lm_head=head)
    weight = torch.empty((176384, 16), device="meta", dtype=torch.bfloat16)
    digest = Mock(return_value="test-model")
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda _: weight)
    monkeypatch.setattr(slice_order_cache, "_weight_digest", digest)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("VLLM_GR_SLICE_ORDER_CACHE", "0")

    slice_order_cache.prepare_slice_cache(runner)

    assert digest.call_count == 0
    assert getattr(head, "_gr_slice_cache", None) is None


def test_slice_cache_hint_files_follow_the_process_umask(tmp_path: Path) -> None:
    from vllm_gr.v1.worker.cuda.slice_order_cache import SliceOrderCache

    cache = SliceOrderCache(tmp_path)
    key = (0, 1024, 256, 4096, 2048)
    previous = os.umask(0o022)
    try:
        cache.save(key, 1)
        cache.drain()
    finally:
        os.umask(previous)
    path = tmp_path / "0-1024-256-4096-2048.hint"
    assert path.read_text() == "1\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_slice_cache_prunes_stale_digest_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache

    runner = SimpleNamespace(_beam_postprocess_workspaces=SimpleNamespace(uses_flash_slices=True))
    head = SimpleNamespace()
    runner.get_model = lambda: SimpleNamespace(lm_head=head)
    weight = torch.empty((176384, 16), device="meta", dtype=torch.bfloat16)
    current = "a" * 64
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda _: weight)
    monkeypatch.setattr(slice_order_cache, "_weight_digest", lambda _: current)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("VLLM_GR_SLICE_ORDER_CACHE", raising=False)

    root = tmp_path / "vllm_gr" / "slice_orders" / "v1"
    stale = root / ("b" * 64)
    recent = root / ("c" * 64)
    manual = root / "manual"
    current_dir = root / current
    for directory in (stale, recent, manual, current_dir):
        directory.mkdir(parents=True)
    (stale / "old.hint").write_text("0\n")
    expired = time.time() - slice_order_cache.DIGEST_RETENTION_SECONDS - 60
    for directory in (stale, manual):
        os.utime(directory, (expired, expired))

    slice_order_cache.prepare_slice_cache(runner)

    assert not stale.exists()
    assert recent.is_dir() and manual.is_dir() and current_dir.is_dir()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for opt-in diffusion structured execution logging."""

from __future__ import annotations

import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import extract_diffusion_stage_config_kwargs
from vllm_omni.config.stage_config import StageDeployConfig
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import DiffusionRequestStatus, SchedulerRequestState
from vllm_omni.diffusion.worker.utils import RunnerOutput
from vllm_omni.engine.arg_utils import OmniEngineArgs, OrchestratorArgs
from vllm_omni.entrypoints.cli.serve import OmniServeCommand, TrackingArgumentParser
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _local_model_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vllm_omni.diffusion.data.get_model_path", lambda model, *args, **kwargs: model)
    monkeypatch.setattr("vllm.engine.arg_utils.get_model_path", lambda model, *args, **kwargs: model)


def _make_minimal_engine(od_config: OmniDiffusionConfig, state: SchedulerRequestState | None) -> DiffusionEngine:
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine.od_config = od_config
    engine.execution_mode = DiffusionExecutionMode.REQUEST_BATCH
    engine._cv = threading.Condition(threading.RLock())
    engine._streaming_playback = {}
    engine._request_cancellations = None
    engine.executor = MagicMock()
    scheduler = MagicMock()
    scheduler.get_request_state.return_value = state
    scheduler.pop_request_state.return_value = state
    engine.scheduler = scheduler
    return engine


def _parse_json_logs(caplog: pytest.LogCaptureFixture, event_name: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for record in caplog.records:
        msg = record.getMessage()
        try:
            payload = json.loads(msg)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("event") == event_name:
            records.append(payload)
    return records


def test_default_disabled_emits_no_structured_logs(caplog: pytest.LogCaptureFixture) -> None:
    od_config = OmniDiffusionConfig(model="test-model")
    assert od_config.enable_diffusion_execution_logging is False
    assert OmniEngineArgs().enable_diffusion_execution_logging is None
    assert OrchestratorArgs().enable_diffusion_execution_logging is False
    assert StageDeployConfig(stage_id=0).enable_diffusion_execution_logging is None

    sampling = OmniDiffusionSamplingParams(
        width=640,
        height=480,
        num_frames=16,
        fps=16,
        seed=7,
        num_inference_steps=10,
    )
    req = OmniDiffusionRequest(prompt="a test prompt", sampling_params=sampling, request_id="req-disabled")
    state = SchedulerRequestState(
        request_id="req-disabled",
        req=req,
        status=DiffusionRequestStatus.FINISHED_COMPLETED,
    )
    engine = _make_minimal_engine(od_config, state)
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH

    with caplog.at_level(logging.INFO):
        engine._log_execution_mode(od_config)
        engine._finalize_finished_request(
            "req-disabled",
            RunnerOutput(request_id="req-disabled", step_index=10, finished=True, result=DiffusionOutput()),
        )

    assert _parse_json_logs(caplog, "diffusion_runtime_config") == []
    assert _parse_json_logs(caplog, "diffusion_request_completed") == []


@pytest.mark.parametrize(
    ("quant_cfg", "expected_quant"),
    [
        (None, None),
        ("fp8", "fp8"),
        ({"transformer": {"method": "fp8"}, "vae": None}, {"transformer": "fp8", "vae": None}),
    ],
)
def test_startup_runtime_config_logging(
    caplog: pytest.LogCaptureFixture,
    quant_cfg: object,
    expected_quant: object,
) -> None:
    od_config = OmniDiffusionConfig(
        model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        model_class_name="Wan22Pipeline",
        dtype=torch.bfloat16,
        quantization_config=quant_cfg,
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="FLASH_ATTN")),
        cache_backend="tea_cache",
        cache_config={"rel_l1_thresh": 0.15},
        flow_shift=5.0,
        enable_diffusion_execution_logging=True,
    )
    engine = _make_minimal_engine(od_config, state=None)
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH

    with caplog.at_level(logging.INFO):
        engine._log_execution_mode(od_config)

    records = _parse_json_logs(caplog, "diffusion_runtime_config")
    assert len(records) == 1
    assert records[0] == {
        "event": "diffusion_runtime_config",
        "model": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "model_class_name": "Wan22Pipeline",
        "execution_mode": "step_batch",
        "dtype": "bfloat16",
        "quantization": expected_quant,
        "attention_backend": "FLASH_ATTN",
        "cache_backend": "tea_cache",
        "cache_config": {"rel_l1_thresh": 0.15},
        "flow_shift": 5.0,
    }


@pytest.mark.parametrize(
    ("config_shift", "extra_args", "expected_shift"),
    [
        (5.0, {}, 5.0),
        (5.0, {"flow_shift": 12.0}, 12.0),
    ],
)
def test_request_completed_logging_request_mode(
    caplog: pytest.LogCaptureFixture,
    config_shift: float | None,
    extra_args: dict[str, object],
    expected_shift: float | None,
) -> None:
    od_config = OmniDiffusionConfig(
        model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        flow_shift=config_shift,
        enable_diffusion_execution_logging=True,
    )
    sampling = OmniDiffusionSamplingParams(
        width=1280,
        height=720,
        num_frames=121,
        fps=24,
        seed=42,
        num_inference_steps=50,
        extra_args=extra_args,
    )
    req = OmniDiffusionRequest(prompt="a red pandas video", sampling_params=sampling, request_id="abc123")
    state = SchedulerRequestState(
        request_id="abc123",
        req=req,
        status=DiffusionRequestStatus.FINISHED_COMPLETED,
    )
    engine = _make_minimal_engine(od_config, state)
    runner_output = RunnerOutput(
        request_id="abc123",
        step_index=None,
        finished=True,
        result=DiffusionOutput(output=torch.zeros(1)),
    )

    with caplog.at_level(logging.INFO):
        out = engine._finalize_finished_request("abc123", runner_output)

    assert out.error is None
    records = _parse_json_logs(caplog, "diffusion_request_completed")
    assert len(records) == 1
    assert records[0] == {
        "event": "diffusion_request_completed",
        "request_id": "abc123",
        "width": 1280,
        "height": 720,
        "num_frames": 121,
        "fps": 24,
        "seed": 42,
        "num_inference_steps": 50,
        "completed_steps": 50,
        "flow_shift": expected_shift,
        "status": "completed",
    }


def test_request_logging_step_mode_completed_steps_statuses_and_dummy_suppressed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    od_config = OmniDiffusionConfig(
        model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        flow_shift=5.0,
        enable_diffusion_execution_logging=True,
    )
    sampling = OmniDiffusionSamplingParams(
        width=832,
        height=480,
        num_frames=81,
        fps=16,
        seed=123,
        num_inference_steps=30,
    )

    cases = [
        (
            "req-ok",
            DiffusionRequestStatus.FINISHED_COMPLETED,
            RunnerOutput(request_id="req-ok", step_index=30, finished=True, result=DiffusionOutput()),
            30,
            "completed",
        ),
        (
            "req-abort",
            DiffusionRequestStatus.FINISHED_ABORTED,
            RunnerOutput(
                request_id="req-abort",
                step_index=12,
                finished=True,
                result=DiffusionOutput(aborted=True, abort_message="cancelled"),
            ),
            12,
            "aborted",
        ),
        (
            "req-err",
            DiffusionRequestStatus.FINISHED_ERROR,
            RunnerOutput(
                request_id="req-err",
                step_index=7,
                finished=True,
                result=DiffusionOutput(error="oom"),
            ),
            7,
            "error",
        ),
    ]

    for rid, req_status, runner_output, exp_steps, exp_status in cases:
        caplog.clear()
        req = OmniDiffusionRequest(prompt="prompt", sampling_params=sampling, request_id=rid)
        state = SchedulerRequestState(request_id=rid, req=req, status=req_status)
        engine = _make_minimal_engine(od_config, state)
        engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        with caplog.at_level(logging.INFO):
            engine._finalize_finished_request(rid, runner_output)

        records = _parse_json_logs(caplog, "diffusion_request_completed")
        assert len(records) == 1
        assert records[0]["completed_steps"] == exp_steps
        assert records[0]["status"] == exp_status

    # Dummy warmup/profiling requests must not pollute production execution logs.
    for dummy_id in (DUMMY_DIFFUSION_REQUEST_ID, f"{DUMMY_DIFFUSION_REQUEST_ID}/kv-profile-0"):
        caplog.clear()
        dummy_req = OmniDiffusionRequest(prompt="warmup", sampling_params=sampling, request_id=dummy_id)
        dummy_state = SchedulerRequestState(
            request_id=dummy_id,
            req=dummy_req,
            status=DiffusionRequestStatus.FINISHED_COMPLETED,
        )
        engine = _make_minimal_engine(od_config, dummy_state)
        with caplog.at_level(logging.INFO):
            engine._finalize_finished_request(
                dummy_id,
                RunnerOutput(request_id=dummy_id, step_index=1, finished=True, result=DiffusionOutput()),
            )
        assert _parse_json_logs(caplog, "diffusion_request_completed") == []


def test_cli_and_config_forwarding() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(
        [
            "serve",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--omni",
            "--enable-diffusion-execution-logging",
        ]
    )
    explicit_kwargs = args.get_explicit_kwargs_dict()
    stages = StageConfigFactory.create_default_diffusion(explicit_kwargs)
    engine_args = dict(stages[0]["engine_args"])
    diffusion_kwargs = extract_diffusion_stage_config_kwargs(engine_args, stage_id=0)
    od_config = OmniDiffusionConfig(**{name: value for name, value in diffusion_kwargs.items() if value is not None})

    assert args.enable_diffusion_execution_logging is True
    assert engine_args["enable_diffusion_execution_logging"] is True
    assert od_config.enable_diffusion_execution_logging is True
    # Smoke-check SimpleNamespace compatibility for execution logging
    assert SimpleNamespace(**od_config.__dict__).enable_diffusion_execution_logging is True

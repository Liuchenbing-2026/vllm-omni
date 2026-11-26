# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in structured JSON logging for diffusion runtime config and requests."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

from vllm_omni.diffusion.sched.interface import DiffusionRequestStatus

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.utils import RunnerOutput

logger = init_logger(__name__)


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _to_jsonable(to_dict())
    return str(value)


def _format_dtype(dtype: Any) -> str | None:
    if dtype is None:
        return None
    text = str(dtype)
    return text.removeprefix("torch.")


def _format_quantization(quantization_config: Any) -> Any:
    if quantization_config is None or isinstance(quantization_config, (str, dict)):
        return _to_jsonable(quantization_config)
    component_configs = getattr(quantization_config, "component_configs", None)
    if isinstance(component_configs, dict):
        formatted = {str(k): _format_quantization(v) for k, v in component_configs.items()}
        default_config = getattr(quantization_config, "default_config", None)
        if default_config is not None:
            formatted["default"] = _format_quantization(default_config)
        return formatted
    get_name = getattr(quantization_config, "get_name", None)
    if callable(get_name):
        return str(get_name())
    return _to_jsonable(quantization_config)


def _format_cache_config(od_config: OmniDiffusionConfig) -> Any:
    if not getattr(od_config, "cache_backend", None):
        return None
    cache_config = getattr(od_config, "cache_config", None)
    if cache_config is None or isinstance(cache_config, dict):
        return _to_jsonable(cache_config)
    if is_dataclass(cache_config) and not isinstance(cache_config, type):
        data = asdict(cache_config)
        try:
            defaults = asdict(type(cache_config)())
        except TypeError:
            defaults = {}
        changed = {
            k: _to_jsonable(v)
            for k, v in data.items()
            if k != "_extra_params" and (k not in defaults or v != defaults[k])
        }
        extra_params = data.get("_extra_params")
        if isinstance(extra_params, dict):
            for k, v in extra_params.items():
                changed[str(k)] = _to_jsonable(v)
        return changed
    return _to_jsonable(cache_config)


def _resolve_attention_backend(od_config: OmniDiffusionConfig) -> str:
    attn_cfg = getattr(od_config, "diffusion_attention_config", None)
    default_spec = getattr(attn_cfg, "default", None)
    backend = getattr(default_spec, "backend", None)
    return str(backend) if backend else "auto"


def _resolve_requested_steps(sampling_params: Any) -> int | None:
    if sampling_params is None:
        return None
    steps = getattr(sampling_params, "num_inference_steps", None)
    if steps is not None:
        return int(steps)
    timesteps = getattr(sampling_params, "timesteps", None)
    if timesteps is not None:
        return len(timesteps)
    sigmas = getattr(sampling_params, "sigmas", None)
    if sigmas is not None:
        return len(sigmas)
    return None


def _resolve_flow_shift(sampling_params: Any, od_config: OmniDiffusionConfig) -> Any:
    if sampling_params is not None:
        extra_args = getattr(sampling_params, "extra_args", None)
        if isinstance(extra_args, dict):
            if "flow_shift" in extra_args and extra_args["flow_shift"] is not None:
                return _to_jsonable(extra_args["flow_shift"])
            if "shift" in extra_args and extra_args["shift"] is not None:
                return _to_jsonable(extra_args["shift"])
    return _to_jsonable(getattr(od_config, "flow_shift", None))


def _resolve_request_status(
    output: DiffusionOutput | None,
    status: DiffusionRequestStatus | None,
) -> str:
    if (output is not None and getattr(output, "aborted", False)) or status == DiffusionRequestStatus.FINISHED_ABORTED:
        return "aborted"
    if (
        output is not None and getattr(output, "error", None) is not None
    ) or status == DiffusionRequestStatus.FINISHED_ERROR:
        return "error"
    return "completed"


def build_diffusion_startup_log_record(
    od_config: OmniDiffusionConfig,
    execution_mode: str | None = None,
) -> dict[str, Any]:
    """Build the structured runtime configuration summary for diffusion startup."""
    return {
        "event": "diffusion_runtime_config",
        "model": getattr(od_config, "model", None),
        "model_class_name": getattr(od_config, "model_class_name", None),
        "execution_mode": execution_mode,
        "dtype": _format_dtype(getattr(od_config, "dtype", None)),
        "quantization": _format_quantization(getattr(od_config, "quantization_config", None)),
        "attention_backend": _resolve_attention_backend(od_config),
        "cache_backend": getattr(od_config, "cache_backend", None) or "none",
        "cache_config": _format_cache_config(od_config),
        "flow_shift": _to_jsonable(getattr(od_config, "flow_shift", None)),
    }


def log_diffusion_startup_config(
    od_config: OmniDiffusionConfig,
    execution_mode: str | None = None,
) -> None:
    """Emit structured runtime config JSON on startup when execution logging is enabled."""
    if not getattr(od_config, "enable_diffusion_execution_logging", False):
        return
    record = build_diffusion_startup_log_record(od_config, execution_mode=execution_mode)
    logger.info("%s", json.dumps(record, default=str))


def build_diffusion_request_log_record(
    request_id: str,
    request: OmniDiffusionRequest | None,
    od_config: OmniDiffusionConfig,
    output: DiffusionOutput | None,
    status: DiffusionRequestStatus | None = None,
    runner_output: RunnerOutput | None = None,
) -> dict[str, Any]:
    """Build the structured per-request execution summary emitted at request completion."""
    sampling_params = getattr(request, "sampling_params", None) if request is not None else None
    requested_steps = _resolve_requested_steps(sampling_params)
    resolved_status = _resolve_request_status(output, status)

    step_index = getattr(runner_output, "step_index", None) if runner_output is not None else None
    if step_index is not None:
        completed_steps: int | None = int(step_index)
    elif resolved_status == "completed":
        completed_steps = requested_steps
    else:
        completed_steps = None

    fps = None
    if sampling_params is not None:
        fps = getattr(sampling_params, "fps", None)
        if fps is None:
            fps = getattr(sampling_params, "frame_rate", None)

    record: dict[str, Any] = {
        "event": "diffusion_request_completed",
        "request_id": request_id,
        "width": getattr(sampling_params, "width", None) if sampling_params is not None else None,
        "height": getattr(sampling_params, "height", None) if sampling_params is not None else None,
        "num_frames": getattr(sampling_params, "num_frames", None) if sampling_params is not None else None,
        "fps": fps,
        "seed": getattr(sampling_params, "seed", None) if sampling_params is not None else None,
        "num_inference_steps": requested_steps,
        "completed_steps": completed_steps,
        "flow_shift": _resolve_flow_shift(sampling_params, od_config),
        "status": resolved_status,
    }

    if sampling_params is not None:
        if getattr(sampling_params, "guidance_scale_provided", False):
            guidance_scale = getattr(sampling_params, "guidance_scale", None)
            if guidance_scale is not None:
                record["guidance_scale"] = guidance_scale
        boundary_ratio = getattr(sampling_params, "boundary_ratio", None)
        if boundary_ratio is not None:
            record["boundary_ratio"] = boundary_ratio
        true_cfg_scale = getattr(sampling_params, "true_cfg_scale", None)
        if true_cfg_scale is not None:
            record["true_cfg_scale"] = true_cfg_scale

    return record


def log_diffusion_request_completed(
    request_id: str,
    request: OmniDiffusionRequest | None,
    od_config: OmniDiffusionConfig,
    output: DiffusionOutput | None,
    status: DiffusionRequestStatus | None = None,
    runner_output: RunnerOutput | None = None,
) -> None:
    """Emit structured per-request completion JSON when execution logging is enabled."""
    if not getattr(od_config, "enable_diffusion_execution_logging", False):
        return
    record = build_diffusion_request_log_record(
        request_id=request_id,
        request=request,
        od_config=od_config,
        output=output,
        status=status,
        runner_output=runner_output,
    )
    logger.info("%s", json.dumps(record, default=str))

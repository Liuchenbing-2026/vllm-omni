# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Talker empty-turn finish-only payloads (issue #11346)."""

from __future__ import annotations

import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from torch import nn
from vllm.config import CacheConfig, DeviceConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.outputs import OmniConnectorOutput, SchedulingMetadataUpdate
from vllm_omni.worker_v2.delivery import OmniDeliveryManager
from vllm_omni.worker_v2.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker_v2.model_states.mtp_model_state import MTPState
from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState
from vllm_omni.worker_v2.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_ar_plane(*, chunks: list[dict] | None = None) -> OmniRunnerDataPlane:
    plane = object.__new__(OmniRunnerDataPlane)
    chunk_iter = iter(chunks or [])
    connector = MagicMock()
    connector.get.side_effect = lambda *_args, **_kw: (next(chunk_iter), 64)
    plane.__dict__.update(
        _stage_id=1,
        _async_chunk=True,
        _model_mode="ar",
        _can_send=True,
        _native_resumable=False,
        _omni_connector=connector,
        _lock=threading.RLock(),
        _native_output_lock=threading.RLock(),
        _native_send_lock=threading.Lock(),
        _native_output_error=None,
        _native_output_error_lock=threading.Lock(),
        _native_output_closed=False,
        _native_requests={},
        _native_outputs_in_flight=defaultdict(int),
        _native_terminal_pending=set(),
        _uncommitted_payloads={},
        _paused_chunk_receivers=set(),
        _chunk_receiver_handles={},
        _pending_streaming_prefills={},
        _deferred_shm_releases=set(),
        _pending_full_payload_send={},
        _pending_load_reqs={"req-0": object()},
        _pending_save_reqs={},
        _pending_save_counts=defaultdict(int),
        _deferred_send_cleanup=set(),
        _request_ids_mapping={"req-0": "ext-0"},
        _get_req_chunk=defaultdict(int),
        _put_req_chunk=defaultdict(int),
        _ramp_chunk_count=defaultdict(int),
        _send_side_request_payload={},
        _local_stage_payload_cache={},
        _local_request_metadata={},
        _async_chunk_updated_req_ids=set(),
        _finished_load_reqs=set(),
        _chunk_ready_req_ids=set(),
        _chunk_finished_req_ids=set(),
        _chunk_stream_completed=set(),
        _stage_recv_req_ids=set(),
        _full_payload_pending_broadcast_req_ids=set(),
        _kv_pending_transfers={},
        _kv_active_transfers=set(),
        _kv_completed_transfers=set(),
        _kv_triggered_requests=set(),
        _kv_sent_req_ids=[],
        _code_prompt_token_ids={},
        _cached_ic={},
        _adaptive_states={},
        _recv_wait_since=dict,
        _permanent_send_failures={},
        _permanent_recv_failures={},
        _run_stage_payloads={},
        _local_tp_group=None,
        _scheduling_metadata_adapter=None,
        _omni_connector_output_sink=None,
        _work_available=threading.Event(),
        _delivery_manager=OmniDeliveryManager(delivery_timeout_s=1.0, shutdown_timeout_s=1.0),
    )
    return plane


def _make_talker_scheduler(block_size: int = 16, num_blocks: int = 16) -> OmniARScheduler:
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=512,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        stage_id=1,
        async_chunk=True,
        use_v2_model_runner=True,
        supports_native_mrv2_data_plane=True,
        session_mode="duplex",
        worker_type="ar",
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        is_encoder_decoder=False,
    )
    config.cache_config = CacheConfig(block_size=block_size, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(config)
    kv_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16),
            )
        ],
    )
    return OmniARScheduler(config, kv_config, Mock(spec=StructuredOutputManager), block_size)


def _empty_runner_output() -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _dummy_talker_model() -> Qwen3OmniMoeForConditionalGeneration:
    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    nn.Module.__init__(model)
    model.model_stage = "talker"
    talker = nn.Module()
    talker.num_code_groups = 2
    talker.register_parameter("_dummy", nn.Parameter(torch.zeros(1)))
    talker.embed_input_ids = lambda ids: torch.zeros((ids.shape[0], 4), dtype=torch.float32)
    model.talker = talker
    model.default_tts_text_spk_type = "default"
    model._codec_codebook_size = 2048
    return model


@pytest.mark.parametrize(
    "payload",
    [
        {"meta": {"finished": torch.tensor(True, dtype=torch.bool)}},
        {"meta": {"finished": torch.tensor(True, dtype=torch.bool), "duplex_perf_chunk": [0, 1]}},
    ],
)
def test_ar_finish_only_sentinel_marks_input_empty_terminal_without_ready_chunk(payload):
    plane = _make_ar_plane(chunks=[payload])
    assert plane._poll_single_request("req-0") is True

    out = plane.get_omni_connector_output()
    assert out.chunk_ready_req_ids == set()
    assert out.chunk_finished_req_ids == {"req-0"}
    assert out.request_metadata["req-0"].input_terminal is True
    assert out.request_metadata["req-0"].input_empty_terminal is True


def test_ar_finish_sentinel_after_cached_prefill_is_not_empty_terminal():
    chunk0 = {
        "embed": {"prefill": torch.ones((4, 4))},
        "hidden_states": {"output": torch.ones((4, 4))},
        "meta": {"finished": torch.tensor(False, dtype=torch.bool)},
    }
    chunk1 = {"meta": {"finished": torch.tensor(True, dtype=torch.bool)}}
    plane = _make_ar_plane(chunks=[chunk0, chunk1])

    assert plane._poll_single_request("req-0") is True
    first = plane.get_omni_connector_output()
    assert first.chunk_ready_req_ids == {"req-0"}

    # Restore receiver handle as if chunk 0 was cached locally without yet being popped.
    plane._pending_load_reqs["req-0"] = object()
    assert plane._poll_single_request("req-0") is True
    second = plane.get_omni_connector_output()
    assert second.chunk_finished_req_ids == {"req-0"}
    assert second.chunk_ready_req_ids == {"req-0"}
    assert second.request_metadata["req-0"].input_empty_terminal is False


def test_scheduler_finishes_unstarted_ar_empty_turn_without_prefill():
    sched = _make_talker_scheduler()
    req_id = "duplex-s.1.e.2.r.stage0-turn0"
    request = Request(req_id, [1] * 129, SamplingParams(max_tokens=16), None, client_index=2)
    sched.add_request(request)

    first = sched.schedule()
    assert first.num_scheduled_tokens == {}
    assert request.status == RequestStatus.WAITING_FOR_CHUNK
    assert [h.request_id for h in first.pending_input_registrations] == [req_id]

    plane = _make_ar_plane(chunks=[{"meta": {"finished": torch.tensor(True), "duplex_perf_chunk": [0, 1]}}])
    plane._pending_load_reqs = {req_id: object()}
    plane._request_ids_mapping = {req_id: "ext-turn0"}
    assert plane._poll_single_request(req_id) is True
    connector_out = plane.get_omni_connector_output()

    sched.enqueue_omni_connector_output(connector_out)
    assert sched.has_requests() is True

    second = sched.schedule()
    assert second.num_scheduled_tokens == {}
    assert req_id not in sched.requests
    assert req_id in second.finished_req_ids
    assert req_id in second.data_plane_terminal_req_ids

    core_outputs = sched.update_from_output(second, _empty_runner_output())
    assert core_outputs[2].outputs
    req_out = core_outputs[2].outputs[0]
    assert req_out.request_id == req_id
    assert req_out.new_token_ids == []
    assert req_out.finish_reason == FinishReason.STOP
    assert sched.has_requests() is False


def test_scheduler_keeps_already_prefilled_request_on_empty_terminal_marker():
    sched = _make_talker_scheduler()
    req_id = "talker-active"
    request = Request(req_id, [1] * 4, SamplingParams(max_tokens=8), None, client_index=0)
    sched.add_request(request)

    sched.enqueue_omni_connector_output(OmniConnectorOutput(chunk_ready_req_ids={req_id}))
    prefill = sched.schedule()
    assert prefill.num_scheduled_tokens == {req_id: 4}
    sched.update_from_output(
        prefill,
        ModelRunnerOutput(
            req_ids=[req_id],
            sampled_token_ids=[[5]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    sched.enqueue_omni_connector_output(
        OmniConnectorOutput(
            chunk_finished_req_ids={req_id},
            request_metadata={req_id: SchedulingMetadataUpdate(input_terminal=True, input_empty_terminal=True)},
        )
    )
    next_step = sched.schedule()
    assert req_id in sched.requests
    assert next_step.num_scheduled_tokens == {req_id: 1}


def test_scheduler_keeps_unstarted_request_when_ready_chunk_already_pending():
    sched = _make_talker_scheduler()
    req_id = "talker-has-chunk0"
    request = Request(req_id, [1] * 8, SamplingParams(max_tokens=8), None, client_index=0)
    sched.add_request(request)

    sched.enqueue_omni_connector_output(
        OmniConnectorOutput(
            chunk_ready_req_ids={req_id},
            chunk_finished_req_ids={req_id},
            request_metadata={req_id: SchedulingMetadataUpdate(input_terminal=True, input_empty_terminal=True)},
        )
    )
    step = sched.schedule()
    assert step.num_scheduled_tokens == {req_id: 8}


def test_data_plane_emits_terminal_marker_and_cleans_unstarted_non_resumable_receiver():
    plane = _make_ar_plane()
    sent_batches: list = []
    plane.send_chunks = lambda entries, **_kw: sent_batches.append(entries) or len(entries)
    plane.register_chunk_recv = MagicMock()
    plane._local_stage_payload_cache["req-empty"] = {"meta": {"finished": torch.tensor(True)}}

    handle = OmniChunkRecvHandle(request_id="req-empty", external_req_id="ext-empty")
    plane.register_receivers([handle])
    assert "req-empty" in plane._chunk_receiver_handles

    emitted = plane.request_terminal({"req-empty"})
    assert emitted == 1
    assert len(sent_batches) == 1
    snapshot, payload = sent_batches[0][0]
    assert snapshot.req_id == "req-empty"
    assert snapshot.external_req_id == "ext-empty"
    assert snapshot.is_finished() is True
    assert payload is None
    assert "req-empty" not in plane._chunk_receiver_handles
    assert "req-empty" not in plane._local_stage_payload_cache
    assert "req-empty" not in plane._native_requests


def test_data_plane_terminal_cleans_recv_state_when_cannot_send():
    plane = _make_ar_plane()
    plane._can_send = False
    plane.register_chunk_recv = MagicMock()
    plane._local_stage_payload_cache["req-sink"] = {"meta": {"finished": torch.tensor(True)}}
    plane.register_receivers([OmniChunkRecvHandle(request_id="req-sink", external_req_id="ext-sink")])

    assert plane.request_terminal({"req-sink"}) == 0
    assert "req-sink" not in plane._chunk_receiver_handles
    assert "req-sink" not in plane._local_stage_payload_cache


def test_talker_preprocess_prefill_missing_embed_returns_request_error_and_propagates_to_model_state():
    model = _dummy_talker_model()
    state = object.__new__(OmniModelState)
    state.model = model
    state.scheduler_config = SimpleNamespace(max_num_seqs=2)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(subtalker_sampling_params={}))
    state.has_preprocess = True
    state.has_postprocess = False
    state.have_multimodal_outputs = False
    state.preprocess_keeps_mm_inputs = False
    state._decode_preprocess_is_identity = False
    state.intermediate_buffer = OmniIntermediateBuffer(2)
    state._static_inputs_embeds = None
    state._embed_dim = 0
    state.device = torch.device("cpu")
    model.has_talker_mtp = False
    state._mtp_state = MTPState(state)
    state._mtp_state._raw_mtp = None

    state.intermediate_buffer.buffers[0] = {
        "req_id": "duplex-empty",
        "meta": {"finished": True, "num_processed_tokens": 0},
    }
    batch = SimpleNamespace(
        idx_mapping_np=np.array([0], dtype=np.int32),
        num_reqs=1,
        num_tokens=4,
        query_start_loc_np=np.array([0], dtype=np.int32),
        num_scheduled_tokens=np.array([4], dtype=np.int32),
        num_computed_tokens_cpu=np.array([0], dtype=np.int32),
        req_ids=["duplex-empty"],
    )
    req_states = SimpleNamespace(
        prompt_len=np.array([129], dtype=np.int32),
        num_computed_tokens=np.array([0], dtype=np.int32),
    )

    with patch.object(model, "talker_preprocess", side_effect=model.talker_preprocess) as spy_pre:
        model.preprocess = spy_pre
        state.run_preprocess(
            batch,
            {"input_ids": torch.zeros(4, dtype=torch.long), "inputs_embeds": torch.zeros((4, 4))},
            req_states,
        )

    err = state.get_request_errors()
    assert err is not None
    mask, reason = err
    assert mask.tolist() == [True]
    assert "prefill" in reason

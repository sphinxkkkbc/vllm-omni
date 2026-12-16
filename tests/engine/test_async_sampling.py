# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Concurrency contracts for single-worker sampling submission."""

from collections import deque
from contextlib import nullcontext
from threading import Event, get_ident
from types import SimpleNamespace

import pytest
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import AsyncModelRunnerOutput

from vllm_omni.engine import async_sampling as mod

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Sampler:
    supports_async_sampling = True


@pytest.fixture
def worker(monkeypatch):
    stream = object()
    monkeypatch.setattr(mod, "current_stream", lambda: stream)
    monkeypatch.setattr(mod, "_bind_stream", lambda s: None)
    executor = mod.AsyncSamplingExecutor.__new__(mod.AsyncSamplingExecutor)
    executor.driver_worker = SimpleNamespace(
        worker=SimpleNamespace(model_runner=SimpleNamespace(sampler=_Sampler())), shutdown=lambda: None
    )
    yield executor
    executor.shutdown()


def test_scheduler_can_advance_but_next_forward_waits_for_submission(worker):
    owner = get_ident()
    started, scheduled, submitted = Event(), Event(), Event()
    trace = []

    class Output(AsyncModelRunnerOutput):
        def get_output(self):
            assert get_ident() == owner
            trace.append("consume")
            return "previous result"

        def get_kv_connector_output(self):
            return "connector"

    def sample(grammar):
        assert get_ident() != owner
        started.set()
        assert scheduled.wait(3)
        trace.append("post_update")
        submitted.set()
        return Output()

    def forward(schedule):
        assert submitted.is_set()
        trace.append(schedule)

    worker.driver_worker.sample_tokens = sample
    worker.driver_worker.execute_model = forward
    future = worker.sample_tokens(None, non_block=True)
    assert started.wait(3)
    assert future.async_output.get_kv_connector_output() is None
    trace.append("schedule")
    scheduled.set()
    worker.execute_model("next forward", non_block=True).result()
    assert future.async_output.get_kv_connector_output() == "connector"
    assert future.result() == future.result() == "previous result"
    assert trace == ["schedule", "post_update", "next forward", "consume"]


def test_submission_error_fences_later_worker_mutation(worker):
    def fail(grammar):
        raise ValueError("failure before post_update")

    worker.driver_worker.sample_tokens = fail
    worker.driver_worker.reset = lambda: pytest.fail("cannot reuse runner state after failure")
    future = worker.sample_tokens(None, non_block=True)
    with pytest.raises(ValueError, match="before post_update"):
        worker.collective_rpc("reset")
    with pytest.raises(ValueError, match="before post_update"):
        future.result()


@pytest.mark.parametrize("failure", [None, "sample", "forward"])
def test_cpu_plan_overlaps_sampling_and_lives_only_during_the_next_rpc(worker, failure):
    owner = get_ident()
    started, planned = Event(), Event()
    runner = worker.driver_worker.worker.model_runner
    runner.cpu_prep_enabled = True
    runner._prepared_inputs = None
    schedule, plan = object(), object()
    trace = []

    def sample(grammar):
        started.set()
        assert planned.wait(3)
        assert runner._prepared_inputs is None
        if failure == "sample":
            raise ValueError("sample")
        trace.append("post_update")

    def prepare(output):
        assert get_ident() == owner and output is schedule
        assert started.wait(3)
        trace.append("plan")
        planned.set()
        return plan

    def execute(output):
        assert runner._prepared_inputs is plan and output is schedule
        trace.append("forward")
        if failure == "forward":
            raise ValueError("forward")

    runner.prepare_cpu_inputs = prepare
    worker.driver_worker.sample_tokens = sample
    worker.driver_worker.execute_model = execute
    future = worker.sample_tokens(None, non_block=True)
    with pytest.raises(ValueError, match=failure) if failure else nullcontext():
        worker.execute_model(schedule, non_block=True).result()
    assert runner._prepared_inputs is None
    assert trace == (["plan"] if failure == "sample" else ["plan", "post_update", "forward"])
    if failure != "sample":
        assert future.result() is None


def test_changed_stream_and_blocking_forward_only_drain(worker, monkeypatch):
    runner = worker.driver_worker.worker.model_runner
    runner.cpu_prep_enabled = True
    runner.prepare_cpu_inputs = lambda _: pytest.fail("unexpected plan")
    worker.driver_worker.sample_tokens = lambda _: None
    worker.driver_worker.execute_model = lambda x: x
    worker.sample_tokens(None, non_block=True)
    assert worker.execute_model("blocking") == "blocking"
    worker.sample_tokens(None, non_block=True)
    monkeypatch.setattr(mod, "current_stream", lambda: object())
    assert worker.execute_model("different", non_block=True).result() == "different"


def test_blocking_grammar_and_unsupported_sampler_stay_inline(worker):
    owner = get_ident()
    worker.driver_worker.sample_tokens = lambda grammar: (grammar, get_ident())
    assert worker.sample_tokens(None) == (None, owner)
    assert worker.sample_tokens("mask", non_block=True).result() == ("mask", owner)
    worker.driver_worker.worker.model_runner.sampler = object()
    assert worker.sample_tokens(None, non_block=True).result() == (None, owner)


def test_shutdown_joins_inflight_submission(worker):
    trace = []
    worker.driver_worker.sample_tokens = lambda grammar: trace.append("publish")
    worker.driver_worker.shutdown = lambda: trace.append("shutdown")
    pending = worker.sample_tokens(None, non_block=True)
    worker.shutdown()
    assert trace == ["publish", "shutdown"]
    assert pending.result() is None


def test_batch_queue_schedules_real_replacement_before_sample_returns(worker):
    # Run the public upstream step instead of manually triggering the second
    # schedule. A blocking implementation cannot pass the two-way handshake.
    sampling, rescheduled = Event(), Event()
    batches = iter([("a", "b"), ("b", "c")])
    active = []
    finished = []

    def schedule(throttle):
        ids = next(batches)
        if active:
            assert sampling.wait(3)
            rescheduled.set()
        return SimpleNamespace(
            ids=ids,
            total_num_scheduled_tokens=len(ids),
            pending_structured_output_tokens=False,
            has_structured_output_spec_decode=False,
        )

    def execute(batch):
        if active:
            assert finished == [("a", "b")]
        active[:] = batch.ids

    def sample(grammar):
        if not finished:
            sampling.set()
            assert rescheduled.wait(3)
        finished.append(tuple(active))
        return finished[-1]

    worker.driver_worker.execute_model = execute
    worker.driver_worker.sample_tokens = sample
    engine = SimpleNamespace(
        batch_queue=deque(maxlen=3),
        batch_queue_size=3,
        model_executor=worker,
        deferred_step=None,
        is_mm_encoder_only=False,
        is_pooling_model=False,
        num_executed_steps=0,
        log_error_detail=lambda _: nullcontext(),
        _should_throttle_prefills=lambda: False,
        scheduler=SimpleNamespace(schedule=schedule, should_schedule=lambda: True, get_grammar_bitmask=lambda _: None),
    )
    for _ in range(2):
        assert EngineCore.step_with_batch_queue(engine) == (None, True)
    assert [entry[0].result() for entry in reversed(engine.batch_queue)] == [("a", "b"), ("b", "c")]


def test_async_sampling_is_opt_in_and_requires_a_single_rank_with_queue_space():
    hf = SimpleNamespace(cosyvoice3_sampler_graph=True)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf, model_stage="cosyvoice3_talker"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        max_concurrent_batches=2,
        speculative_config=None,
        device_config=SimpleNamespace(device_type="cuda"),
    )
    assert not mod.use_async_sampling(config)
    hf.cosyvoice3_async_sampling = True
    assert mod.use_async_sampling(config)
    config.max_concurrent_batches = 1
    assert not mod.use_async_sampling(config)
    config.max_concurrent_batches = 2
    config.parallel_config.tensor_parallel_size = 2
    assert not mod.use_async_sampling(config)
    config.parallel_config.tensor_parallel_size = 1
    config.model_config.model_stage = "code2wav"
    assert not mod.use_async_sampling(config)

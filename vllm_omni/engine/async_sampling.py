# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Overlap single-worker AR sampling submission with EngineCore scheduling."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.uniproc_executor import AsyncOutputFuture, UniProcExecutor
from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.serial_utils import run_method

logger = init_logger(__name__)


def use_async_sampling(config: VllmConfig) -> bool:
    """The batch queue must be able to schedule a second step before draining."""
    model = config.model_config
    if getattr(model, "model_stage", None) != "cosyvoice3_talker":
        return False
    hf = model.hf_config
    parallel = config.parallel_config
    return (
        getattr(hf, "cosyvoice3_async_sampling", False) is True
        and getattr(hf, "cosyvoice3_sampler_graph", False) is True
        and config.scheduler_config.async_scheduling
        and config.max_concurrent_batches > 1
        and config.speculative_config is None
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
        and config.device_config.device_type == "cuda"
    )


class _SubmittedSample(AsyncModelRunnerOutput):
    """Wait for submission first. Only the engine owner consumes native output."""

    def __init__(self, submission: Future):
        self.submission = submission

    def get_output(self) -> ModelRunnerOutput | None:
        result = self.submission.result()
        return result.get_output() if isinstance(result, AsyncModelRunnerOutput) else result

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        if not self.submission.done() or self.submission.cancelled() or self.submission.exception() is not None:
            return None
        result = self.submission.result()
        if isinstance(result, AsyncModelRunnerOutput):
            return result.get_kv_connector_output()
        return getattr(result, "kv_connector_output", None)


def _bind_stream(stream: torch.cuda.Stream) -> None:
    # Device and current stream are thread-local. Use the exact stream that
    # launched the backbone, including vLLM's cached current_stream() view.
    current_platform.set_device(stream.device)
    torch.cuda.set_stream(stream)


class AsyncSamplingExecutor(UniProcExecutor):
    """One outstanding sampling call; the engine remains the only scheduler.

    The next worker RPC must wait for Python submission (including post_update
    and snapshot reservation), not for device completion or CPU materialization.
    The stream orders all device work across the handoff.
    """

    _pool: ThreadPoolExecutor | None = None
    _pending: Future | None = None

    def _finish_submission(self) -> None:
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def collective_rpc(self, method: str | Callable, *args: Any, **kwargs: Any) -> Any:
        # Also fences utility calls such as resource release and cache reset.
        self._finish_submission()
        return super().collective_rpc(method, *args, **kwargs)

    def execute_model(self, scheduler_output: SchedulerOutput, non_block: bool = False):
        if non_block and self._pending is not None and current_stream() == self._stream:
            runner = self.driver_worker.worker.model_runner
            if getattr(runner, "cpu_prep_enabled", False) is True:
                # Only read the new schedule and stable host metadata here. Publish
                # nothing to the worker until the previous submission succeeded.
                plan = runner.prepare_cpu_inputs(scheduler_output)
                self._finish_submission()
                if plan is not None:
                    runner._prepared_inputs = plan
                    try:
                        # UniProc executes the RPC inline even for a non-blocking result.
                        return super().execute_model(scheduler_output, non_block=True)
                    finally:
                        runner._prepared_inputs = None
        return super().execute_model(scheduler_output, non_block=non_block)

    def sample_tokens(self, grammar_output: GrammarOutput | None, non_block: bool = False):
        if not non_block or grammar_output is not None:
            return super().sample_tokens(grammar_output, non_block=non_block)
        self._finish_submission()
        if self._pool is None:
            sampler = self.driver_worker.worker.model_runner.sampler
            if not getattr(type(sampler), "supports_async_sampling", False):
                return super().sample_tokens(grammar_output, non_block=True)
            self._stream = current_stream()
            self._pool = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="omni-ar-sample",
                initializer=_bind_stream,
                initargs=(self._stream,),
            )
            logger.info("Enabled asynchronous AR sampling submission on the backbone stream")
        elif current_stream() != self._stream:
            return super().sample_tokens(grammar_output, non_block=True)
        self._pending = self._pool.submit(run_method, self.driver_worker, "sample_tokens", (None,), {})
        return AsyncOutputFuture(_SubmittedSample(self._pending), single_value=True)

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
            self._pending = None
        super().shutdown()

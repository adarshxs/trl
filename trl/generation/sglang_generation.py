# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SGLang server generation backend for TRL trainers."""

import os
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from accelerate.utils import broadcast_object_list, gather_object, is_peft_model
from packaging.version import Version
from torch.distributed.distributed_c10d import (
    Backend,
    PrefixStore,
    Store,
    _new_process_group_helper,
    _world,
    default_pg_timeout,
    rendezvous,
)
from transformers import PreTrainedTokenizerBase, ProcessorMixin

from ..extras.profiling import ProfilingContext
from .sglang_client import SGLangClient


if TYPE_CHECKING:
    from accelerate import Accelerator
    from peft import PeftModel
    from transformers import PreTrainedModel


def init_process_group(
    backend: str | Backend | None = None,
    init_method: str | None = None,
    timeout: timedelta | None = None,
    world_size: int = -1,
    rank: int = -1,
    store: Store | None = None,
    group_name: str | None = None,
    pg_options: Any | None = None,
) -> dist.ProcessGroup:
    """
    Create a standalone process group without touching the trainer's default process group.
    """
    if store is not None and init_method is not None:
        raise ValueError("Cannot specify both init_method and store.")

    if store is not None:
        if world_size <= 0:
            raise ValueError("world_size must be positive if using store.")
        if rank < 0:
            raise ValueError("rank must be non-negative if using store.")
    elif init_method is None:
        init_method = "env://"

    backend = Backend(backend) if backend else Backend("undefined")
    timeout = timeout or default_pg_timeout

    if store is None:
        rendezvous_iterator = rendezvous(init_method, rank, world_size, timeout=timeout)
        store, rank, world_size = next(rendezvous_iterator)
        store.set_timeout(timeout)

    store = PrefixStore(group_name or "", store)
    pg_options_param_name = "backend_options" if Version(torch.__version__) >= Version("2.6") else "pg_options"
    pg, _ = _new_process_group_helper(
        world_size,
        rank,
        [],
        backend,
        store,
        group_name=group_name,
        **{pg_options_param_name: pg_options},
        timeout=timeout,
    )

    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}
    return pg


class SGLangGeneration:
    """
    Minimal SGLang-based generation backend for externally managed SGLang servers.

    This initial backend is intentionally server-only and text-only. Users must launch SGLang separately, for example:
    `python -m sglang.launch_server --model-path ... --port 30000`.
    """

    def __init__(
        self,
        model: "PreTrainedModel | PeftModel",
        accelerator: "Accelerator",
        is_fsdp_enabled: bool,
        processing_class: PreTrainedTokenizerBase | ProcessorMixin,
        # Server configuration
        server_base_url: str | None = None,
        server_host: str = "0.0.0.0",
        server_port: int = 30000,
        server_timeout: float = 240.0,
        sync_mode: str = "none",
        weight_update_group_name: str = "trl",
        weight_update_group_backend: str = "nccl",
        weight_update_server_world_size: int = 1,
        # Generation configuration
        repetition_penalty: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float | None = None,
        max_completion_length: int = 16,
        logprobs: int | None = 0,
        generation_kwargs: dict | None = None,
    ):
        self.model = model
        self.accelerator = accelerator
        self.is_fsdp_enabled = is_fsdp_enabled
        self.processing_class = processing_class

        self.server_base_url = server_base_url
        self.server_host = server_host
        self.server_port = server_port
        self.server_timeout = server_timeout
        self.sync_mode = sync_mode
        self.weight_update_group_name = weight_update_group_name
        self.weight_update_group_backend = weight_update_group_backend
        self.weight_update_server_world_size = weight_update_server_world_size
        self._weight_update_group = None

        self.repetition_penalty = repetition_penalty
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.max_completion_length = max_completion_length
        self.logprobs = logprobs
        self.generation_kwargs = generation_kwargs or {}

        if accelerator.is_main_process:
            self.sglang_client = SGLangClient(
                base_url=self.server_base_url,
                host=self.server_host,
                server_port=self.server_port,
                connection_timeout=self.server_timeout,
            )
        accelerator.wait_for_everyone()

    def _get_free_port(self) -> int:
        with socket.socket() as sock:
            sock.bind(("", 0))
            return sock.getsockname()[1]

    def _get_master_address(self) -> str:
        return os.environ.get("MASTER_ADDR") or socket.gethostbyname(socket.gethostname())

    def init_weights_update_group(self):
        """
        Initialize the distributed group used by SGLang's `update_weights_from_distributed` endpoint.
        """
        if self.sync_mode != "distributed":
            return
        if self._weight_update_group is not None:
            return

        accelerator = self.accelerator
        if accelerator.is_main_process:
            master_address = self._get_master_address()
            master_port = self._get_free_port()
            world_size = self.weight_update_server_world_size + 1
            with ThreadPoolExecutor(max_workers=1) as executor:
                init_future = executor.submit(
                    self.sglang_client.init_weights_update_group,
                    master_address=master_address,
                    master_port=master_port,
                    rank_offset=1,
                    world_size=world_size,
                    group_name=self.weight_update_group_name,
                    backend=self.weight_update_group_backend,
                )
                self._weight_update_group = init_process_group(
                    backend=self.weight_update_group_backend,
                    init_method=f"tcp://{master_address}:{master_port}",
                    world_size=world_size,
                    rank=0,
                    group_name=self.weight_update_group_name,
                )
                init_future.result()
        accelerator.wait_for_everyone()

    def destroy_weights_update_group(self):
        """
        Destroy the distributed group used for SGLang weight updates.
        """
        if self.sync_mode != "distributed":
            return

        accelerator = self.accelerator
        if accelerator.is_main_process:
            self.sglang_client.destroy_weights_update_group(group_name=self.weight_update_group_name)
            if self._weight_update_group is not None:
                torch.distributed.destroy_process_group(self._weight_update_group)
                self._weight_update_group = None
        accelerator.wait_for_everyone()

    def _fix_param_name_to_sglang(self, name: str, extra_prefixes: list[str] | None = None) -> str:
        extra_prefixes = extra_prefixes or []
        prefixes = ["_checkpoint_wrapped_module."] + extra_prefixes
        for prefix in prefixes:
            name = name.replace(prefix, "")
        return name

    def _update_named_param_from_distributed(
        self,
        name: str,
        param: torch.Tensor,
        *,
        flush_cache: bool = False,
        weight_version: str | None = None,
    ):
        if self._weight_update_group is None:
            raise RuntimeError("SGLang weight update group is not initialized.")

        accelerator = self.accelerator
        if not accelerator.is_main_process:
            return

        if param.is_cpu and self.weight_update_group_backend == "nccl":
            param = param.to(accelerator.device)

        with ThreadPoolExecutor(max_workers=1) as executor:
            update_future = executor.submit(
                self.sglang_client.update_weights_from_distributed,
                names=[name],
                dtypes=[param.dtype],
                shapes=[tuple(param.shape)],
                group_name=self.weight_update_group_name,
                flush_cache=flush_cache,
                weight_version=weight_version,
            )
            dist.broadcast(param.data, 0, group=self._weight_update_group)
            return update_future.result()

    def sync_weights(self):
        """
        Synchronize plain model parameters to SGLang through its distributed weight update group.
        """
        if self.sync_mode == "none":
            return
        if self.sync_mode == "disk":
            raise NotImplementedError("SGLang disk-based weight sync is not implemented in GRPOTrainer yet.")
        if self.sync_mode != "distributed":
            raise ValueError(f"Unknown SGLang sync mode: {self.sync_mode}.")
        if self.is_fsdp_enabled:
            raise NotImplementedError("SGLang distributed weight sync for FSDP is not implemented yet.")

        model = self.model
        accelerator = self.accelerator
        if is_peft_model(model):
            raise NotImplementedError("SGLang distributed weight sync for PEFT models is not implemented yet.")

        self.init_weights_update_group()

        deepspeed_plugin = accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        paused = False
        try:
            if accelerator.is_main_process:
                self.sglang_client.pause_generation(mode="retract")
                paused = True

            params = list(model.named_parameters())
            for idx, (name, param) in enumerate(params):
                name = self._fix_param_name_to_sglang(name)
                with gather_if_zero3([param]):
                    if accelerator.is_main_process:
                        self._update_named_param_from_distributed(
                            name,
                            param.data,
                            flush_cache=idx == len(params) - 1,
                            weight_version=str(getattr(self, "_weight_version", 0) + 1),
                        )

            if accelerator.is_main_process:
                self._weight_version = getattr(self, "_weight_version", 0) + 1
        finally:
            if accelerator.is_main_process and paused:
                self.sglang_client.continue_generation()

        accelerator.wait_for_everyone()

    def generate(
        self,
        prompts: list[list[int]],
        images: list[list | None] | None,
        num_generations: int,
        profiler: ProfilingContext | None = None,
    ) -> tuple[list[list[int]], list[list[int]], list[list[list[float | None]]], list[list[list[int]]]]:
        """Generate completions using an external SGLang `/generate` server."""
        if images is not None:
            raise NotImplementedError("SGLangGeneration currently supports text-only generation.")

        profiler = profiler or nullcontext()
        accelerator = self.accelerator

        all_prompts = gather_object(prompts)
        if accelerator.is_main_process:
            # GRPO passes duplicated prompts. Match vLLM server mode by deduplicating before the backend call.
            ordered_set_of_prompt_ids = all_prompts[::num_generations]
            with profiler:
                output = self.sglang_client.generate(
                    prompts=ordered_set_of_prompt_ids,
                    n=num_generations,
                    repetition_penalty=self.repetition_penalty,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    min_p=self.min_p,
                    max_tokens=self.max_completion_length,
                    logprobs=self.logprobs,
                    generation_kwargs=self.generation_kwargs,
                )
                payload = (
                    output["prompt_ids"],
                    output["completion_ids"],
                    output["logprobs"],
                    output["logprob_token_ids"],
                )
        else:
            payload = None

        obj_list = [payload]
        broadcast_object_list(obj_list, from_process=0)
        all_prompt_ids, all_completion_ids, all_logprobs, all_logprob_token_ids = obj_list[0]

        process_slice = slice(
            accelerator.process_index * len(prompts),
            (accelerator.process_index + 1) * len(prompts),
        )
        prompt_ids = all_prompt_ids[process_slice]
        completion_ids = all_completion_ids[process_slice]
        logprobs = all_logprobs[process_slice] if all_logprobs is not None else None
        logprob_token_ids = all_logprob_token_ids[process_slice] if all_logprob_token_ids is not None else None

        return prompt_ids, completion_ids, logprobs, logprob_token_ids

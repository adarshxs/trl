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

from contextlib import nullcontext
from typing import TYPE_CHECKING

from accelerate.utils import broadcast_object_list, gather_object
from transformers import PreTrainedTokenizerBase, ProcessorMixin

from ..extras.profiling import ProfilingContext
from .sglang_client import SGLangClient


if TYPE_CHECKING:
    from accelerate import Accelerator
    from peft import PeftModel
    from transformers import PreTrainedModel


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

    def sync_weights(self):
        raise NotImplementedError(
            "SGLangGeneration does not support online weight synchronization yet. Launch the external SGLang server "
            "with the weights you want to use for generation."
        )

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

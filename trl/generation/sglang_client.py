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

import logging
import socket
import time
from urllib.parse import urlparse

from ..import_utils import is_requests_available


if is_requests_available():
    import requests
    from requests import ConnectionError
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry


logger = logging.getLogger(__name__)


class SGLangClient:
    """
    HTTP client for an externally launched SGLang server.
    """

    def __init__(
        self,
        base_url: str | None = None,
        host: str = "0.0.0.0",
        server_port: int = 30000,
        connection_timeout: float = 240.0,
    ):
        if not is_requests_available():
            raise ImportError("requests is not installed. Please install it with `pip install requests`.")

        self.session = requests.Session()

        retry_strategy = Retry(
            total=5,
            connect=5,
            read=5,
            status=3,
            status_forcelist=[500, 502, 503],
            backoff_factor=2,
            allowed_methods=["POST", "GET"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        if base_url is not None:
            parsed_url = urlparse(base_url)
            self.host = socket.gethostbyname(parsed_url.hostname)
            scheme = parsed_url.scheme or "http"
            self.base_url = f"{scheme}://{parsed_url.netloc}{parsed_url.path}".rstrip("/")
        else:
            self.host = host
            self.server_port = server_port
            self.base_url = f"http://{self.host}:{self.server_port}"

        self.check_server(connection_timeout)

    def check_server(self, total_timeout: float = 0.0, retry_interval: float = 2.0):
        """
        Check that the SGLang server is reachable before generation.
        """
        url = f"{self.base_url}/health"
        start_time = time.time()

        while True:
            try:
                response = requests.get(url)
            except requests.exceptions.RequestException as exc:
                elapsed_time = time.time() - start_time
                if elapsed_time >= total_timeout:
                    raise ConnectionError(
                        f"The SGLang server can't be reached at {self.base_url} after {total_timeout} seconds. "
                        "Launch SGLang separately, for example with "
                        "`python -m sglang.launch_server --model-path ... --port 30000`."
                    ) from exc
            else:
                if response.status_code == 200:
                    logger.info("SGLang server is up!")
                    return None
                elapsed_time = time.time() - start_time
                if elapsed_time >= total_timeout:
                    raise ConnectionError(
                        f"The SGLang server at {self.base_url} did not return healthy status after "
                        f"{total_timeout} seconds."
                    )

            logger.info(f"SGLang server is not up yet. Retrying in {retry_interval} seconds...")
            time.sleep(retry_interval)

    def generate(
        self,
        prompts: list[list[int]],
        n: int = 1,
        repetition_penalty: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float | None = None,
        max_tokens: int = 16,
        logprobs: int | None = 0,
        generation_kwargs: dict | None = None,
    ) -> dict[str, list]:
        """
        Generate completions with SGLang `/generate`, returning the vLLM generation contract.
        """
        generation_kwargs = generation_kwargs or {}
        url = f"{self.base_url}/generate"

        prompt_ids = []
        completion_ids = []
        all_logprobs = []
        all_logprob_token_ids = []

        sampling_params = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": -1 if top_k == 0 else top_k,
            "max_new_tokens": max_tokens,
            "stop": None,
            "stop_token_ids": None,
            "skip_special_tokens": False,
            "no_stop_trim": True,
            "spaces_between_special_tokens": False,
        }
        if repetition_penalty != 1.0:
            sampling_params["repetition_penalty"] = repetition_penalty
        if min_p is not None:
            sampling_params["min_p"] = min_p
        sampling_params.update(generation_kwargs)

        for input_ids in prompts:
            for _ in range(n):
                response = self.session.post(
                    url,
                    json={
                        "input_ids": input_ids,
                        "sampling_params": sampling_params,
                        "return_logprob": True,
                    },
                )
                if response.status_code != 200:
                    raise Exception(f"Request failed: {response.status_code}, {response.text}")

                json_response = response.json()
                meta_info = json_response.get("meta_info") or {}
                output_token_logprobs = meta_info.get("output_token_logprobs")
                if output_token_logprobs is None:
                    raise ValueError(
                        "TRL requires SGLang `/generate` responses with `meta_info.output_token_logprobs`. "
                        "Make sure the request uses `return_logprob=True` and the SGLang server supports returning "
                        "sampled-token logprobs."
                    )

                ids = [token_logprob[1] for token_logprob in output_token_logprobs]
                prompt_ids.append(input_ids)
                completion_ids.append(ids)
                all_logprobs.append([[token_logprob[0]] for token_logprob in output_token_logprobs])
                all_logprob_token_ids.append([[token_logprob[1]] for token_logprob in output_token_logprobs])

        return {
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "logprobs": all_logprobs if logprobs is not None else None,
            "logprob_token_ids": all_logprob_token_ids if logprobs is not None else None,
        }

    def _post(self, endpoint: str, payload: dict | None = None):
        response = self.session.post(f"{self.base_url}/{endpoint.lstrip('/')}", json=payload or {})
        if response.status_code != 200:
            raise Exception(f"Request failed: {response.status_code}, {response.text}")
        return response.json()

    def flush_cache(self, timeout: float | None = None):
        """
        Flush the SGLang radix/KV cache.
        """
        params = {"timeout": timeout} if timeout is not None else None
        response = self.session.post(f"{self.base_url}/flush_cache", params=params)
        if response.status_code != 200:
            raise Exception(f"Request failed: {response.status_code}, {response.text}")
        try:
            return response.json()
        except requests.exceptions.JSONDecodeError:
            return response.text

    def pause_generation(self, mode: str = "retract"):
        """
        Pause SGLang generation before a weight update.
        """
        return self._post("pause_generation", {"mode": mode})

    def continue_generation(self):
        """
        Resume SGLang generation after a weight update.
        """
        return self._post("continue_generation")

    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: str | None = None,
        flush_cache: bool = True,
        weight_version: str | None = None,
    ):
        """
        Ask SGLang to reload compatible weights from disk.
        """
        payload = {
            "model_path": model_path,
            "flush_cache": flush_cache,
        }
        if load_format is not None:
            payload["load_format"] = load_format
        if weight_version is not None:
            payload["weight_version"] = weight_version
        return self._post("update_weights_from_disk", payload)

    def init_weights_update_group(
        self,
        master_address: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        group_name: str = "weight_update_group",
        backend: str = "nccl",
    ):
        """
        Initialize SGLang's distributed weight update group.
        """
        return self._post(
            "init_weights_update_group",
            {
                "master_address": master_address,
                "master_port": master_port,
                "rank_offset": rank_offset,
                "world_size": world_size,
                "group_name": group_name,
                "backend": backend,
            },
        )

    def update_weights_from_distributed(
        self,
        names: list[str],
        dtypes: list,
        shapes: list,
        group_name: str = "weight_update_group",
        flush_cache: bool = True,
        weight_version: str | None = None,
        load_format: str | None = None,
    ):
        """
        Ask SGLang to receive weights from an initialized distributed group.
        """
        payload = {
            "names": names,
            "dtypes": [str(dtype).replace("torch.", "") for dtype in dtypes],
            "shapes": [list(shape) for shape in shapes],
            "group_name": group_name,
            "flush_cache": flush_cache,
        }
        if weight_version is not None:
            payload["weight_version"] = weight_version
        if load_format is not None:
            payload["load_format"] = load_format
        return self._post("update_weights_from_distributed", payload)

    def destroy_weights_update_group(self, group_name: str = "weight_update_group"):
        """
        Destroy SGLang's distributed weight update group.
        """
        return self._post("destroy_weights_update_group", {"group_name": group_name})

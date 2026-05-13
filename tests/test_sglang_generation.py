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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from trl import GRPOConfig
from trl.generation.sglang_client import SGLangClient
from trl.generation.sglang_generation import SGLangGeneration


pytest.importorskip("requests")


class MockResponse:
    def __init__(self, payload, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self):
        return self._payload


def make_sglang_response(token_ids):
    return MockResponse(
        {
            "text": " hi",
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 2,
                "completion_tokens": len(token_ids),
                "output_token_logprobs": [[-0.1 * (idx + 1), token_id] for idx, token_id in enumerate(token_ids)],
            },
        }
    )


class TestSGLangClient:
    def test_generate_parses_output_token_logprobs(self):
        with patch.object(SGLangClient, "check_server"):
            client = SGLangClient(base_url="http://localhost:30000")
        client.session.post = MagicMock(return_value=make_sglang_response([10, 11]))

        output = client.generate([[1, 2]], max_tokens=2)

        assert output["prompt_ids"] == [[1, 2]]
        assert output["completion_ids"] == [[10, 11]]
        assert output["logprobs"] == [[[-0.1], [-0.2]]]
        assert output["logprob_token_ids"] == [[[10], [11]]]
        client.session.post.assert_called_once()
        assert client.session.post.call_args.kwargs["json"]["return_logprob"] is True

    def test_generate_n_returns_stable_prompt_major_order(self):
        with patch.object(SGLangClient, "check_server"):
            client = SGLangClient(base_url="http://localhost:30000")
        client.session.post = MagicMock(
            side_effect=[
                make_sglang_response([10]),
                make_sglang_response([11]),
                make_sglang_response([20]),
                make_sglang_response([21]),
            ]
        )

        output = client.generate([[1], [2]], n=2)

        assert output["prompt_ids"] == [[1], [1], [2], [2]]
        assert output["completion_ids"] == [[10], [11], [20], [21]]
        assert [call.kwargs["json"]["input_ids"] for call in client.session.post.call_args_list] == [
            [1],
            [1],
            [2],
            [2],
        ]

    def test_generate_raises_when_output_token_logprobs_missing(self):
        with patch.object(SGLangClient, "check_server"):
            client = SGLangClient(base_url="http://localhost:30000")
        client.session.post = MagicMock(return_value=MockResponse({"text": " hi", "meta_info": {}}))

        with pytest.raises(ValueError, match="output_token_logprobs"):
            client.generate([[1, 2]])


class TestSGLangGeneration:
    def test_generate_matches_vllm_style_contract(self):
        accelerator = SimpleNamespace(
            is_main_process=True,
            process_index=0,
            wait_for_everyone=MagicMock(),
        )
        client = MagicMock(
            generate=MagicMock(
                return_value={
                    "prompt_ids": [[1, 2], [1, 2], [3], [3]],
                    "completion_ids": [[10], [11], [20], [21]],
                    "logprobs": [[[-0.1]], [[-0.2]], [[-0.3]], [[-0.4]]],
                    "logprob_token_ids": [[[10]], [[11]], [[20]], [[21]]],
                }
            )
        )

        with (
            patch("trl.generation.sglang_generation.SGLangClient", return_value=client),
            patch("trl.generation.sglang_generation.gather_object", side_effect=lambda x: x),
            patch("trl.generation.sglang_generation.broadcast_object_list"),
        ):
            generation = SGLangGeneration(
                model=object(),
                accelerator=accelerator,
                is_fsdp_enabled=False,
                processing_class=object(),
                max_completion_length=4,
            )
            output = generation.generate(prompts=[[1, 2], [1, 2], [3], [3]], images=None, num_generations=2)

        assert output == (
            [[1, 2], [1, 2], [3], [3]],
            [[10], [11], [20], [21]],
            [[[-0.1]], [[-0.2]], [[-0.3]], [[-0.4]]],
            [[[10]], [[11]], [[20]], [[21]]],
        )
        client.generate.assert_called_once_with(
            prompts=[[1, 2], [3]],
            n=2,
            repetition_penalty=1.0,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            max_tokens=4,
            logprobs=0,
            generation_kwargs={},
        )

    def test_generate_rejects_images(self):
        accelerator = SimpleNamespace(
            is_main_process=True,
            process_index=0,
            wait_for_everyone=MagicMock(),
        )

        with patch("trl.generation.sglang_generation.SGLangClient"):
            generation = SGLangGeneration(
                model=object(),
                accelerator=accelerator,
                is_fsdp_enabled=False,
                processing_class=object(),
            )

        with pytest.raises(NotImplementedError, match="text-only"):
            generation.generate(prompts=[[1]], images=[["image"]], num_generations=1)


def test_grpo_config_rejects_vllm_and_sglang(tmp_path):
    with pytest.raises(ValueError, match="mutually exclusive"):
        GRPOConfig(output_dir=tmp_path, use_vllm=True, use_sglang=True)

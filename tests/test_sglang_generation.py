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
import torch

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
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def make_sglang_response(token_ids):
    return MockResponse(
        {
            "text": " hi",
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 2,
                "completion_tokens": len(token_ids),
                "output_token_logprobs": [
                    [-0.1 * (idx + 1), token_id, None] for idx, token_id in enumerate(token_ids)
                ],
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
        assert client.session.post.call_args.kwargs["json"]["sampling_params"]["top_k"] == -1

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

    def test_control_endpoints_post_expected_payloads(self):
        with patch.object(SGLangClient, "check_server"):
            client = SGLangClient(base_url="http://localhost:30000")
        client.session.post = MagicMock(return_value=MockResponse({"success": True}))

        assert client.pause_generation(mode="retract") == {"success": True}
        assert client.continue_generation() == {"success": True}
        assert client.update_weights_from_disk(
            model_path="/tmp/checkpoint",
            load_format="safetensors",
            flush_cache=True,
            weight_version="7",
        ) == {"success": True}
        assert client.destroy_weights_update_group(group_name="trl") == {"success": True}

        assert [call.args[0] for call in client.session.post.call_args_list] == [
            "http://localhost:30000/pause_generation",
            "http://localhost:30000/continue_generation",
            "http://localhost:30000/update_weights_from_disk",
            "http://localhost:30000/destroy_weights_update_group",
        ]
        assert client.session.post.call_args_list[0].kwargs["json"] == {"mode": "retract"}
        assert client.session.post.call_args_list[1].kwargs["json"] == {}
        assert client.session.post.call_args_list[2].kwargs["json"] == {
            "model_path": "/tmp/checkpoint",
            "flush_cache": True,
            "load_format": "safetensors",
            "weight_version": "7",
        }
        assert client.session.post.call_args_list[3].kwargs["json"] == {"group_name": "trl"}

    def test_flush_cache_posts_timeout_param(self):
        with patch.object(SGLangClient, "check_server"):
            client = SGLangClient(base_url="http://localhost:30000")
        client.session.post = MagicMock(return_value=MockResponse({"success": True}))

        assert client.flush_cache(timeout=30) == {"success": True}

        client.session.post.assert_called_once_with("http://localhost:30000/flush_cache", params={"timeout": 30})

    def test_distributed_weight_update_endpoints_post_expected_payloads(self):
        with patch.object(SGLangClient, "check_server"):
            client = SGLangClient(base_url="http://localhost:30000")
        client.session.post = MagicMock(return_value=MockResponse({"success": True}))

        assert client.init_weights_update_group(
            master_address="127.0.0.1",
            master_port=1234,
            rank_offset=1,
            world_size=2,
            group_name="trl",
            backend="nccl",
        ) == {"success": True}
        assert client.update_weights_from_distributed(
            names=["model.embed_tokens.weight"],
            dtypes=["torch.bfloat16"],
            shapes=[(10, 4)],
            group_name="trl",
            flush_cache=True,
            weight_version="8",
            load_format="flattened_bucket",
        ) == {"success": True}

        assert client.session.post.call_args_list[0].args[0] == "http://localhost:30000/init_weights_update_group"
        assert client.session.post.call_args_list[0].kwargs["json"] == {
            "master_address": "127.0.0.1",
            "master_port": 1234,
            "rank_offset": 1,
            "world_size": 2,
            "group_name": "trl",
            "backend": "nccl",
        }
        assert client.session.post.call_args_list[1].args[0] == "http://localhost:30000/update_weights_from_distributed"
        assert client.session.post.call_args_list[1].kwargs["json"] == {
            "names": ["model.embed_tokens.weight"],
            "dtypes": ["bfloat16"],
            "shapes": [[10, 4]],
            "group_name": "trl",
            "flush_cache": True,
            "weight_version": "8",
            "load_format": "flattened_bucket",
        }


class TestSGLangGeneration:
    def _make_accelerator(self):
        return SimpleNamespace(
            is_main_process=True,
            process_index=0,
            device=torch.device("cpu"),
            state=SimpleNamespace(deepspeed_plugin=None),
            wait_for_everyone=MagicMock(),
        )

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

    def test_init_and_destroy_weights_update_group(self):
        accelerator = SimpleNamespace(
            is_main_process=True,
            process_index=0,
            wait_for_everyone=MagicMock(),
        )
        client = MagicMock()

        with (
            patch("trl.generation.sglang_generation.SGLangClient", return_value=client),
            patch("trl.generation.sglang_generation.init_process_group", return_value="group") as init_pg,
            patch("trl.generation.sglang_generation.dist.destroy_process_group") as destroy_pg,
        ):
            generation = SGLangGeneration(
                model=object(),
                accelerator=accelerator,
                is_fsdp_enabled=False,
                processing_class=object(),
                sync_mode="distributed",
                weight_update_group_name="trl",
                weight_update_group_backend="nccl",
                weight_update_server_world_size=2,
            )
            generation._get_master_address = MagicMock(return_value="127.0.0.1")
            generation._get_free_port = MagicMock(return_value=1234)

            generation.init_weights_update_group()
            generation.destroy_weights_update_group()

        client.init_weights_update_group.assert_called_once_with(
            master_address="127.0.0.1",
            master_port=1234,
            rank_offset=1,
            world_size=3,
            group_name="trl",
            backend="nccl",
        )
        init_pg.assert_called_once_with(
            backend="nccl",
            init_method="tcp://127.0.0.1:1234",
            world_size=3,
            rank=0,
            group_name="trl",
        )
        client.destroy_weights_update_group.assert_called_once_with(group_name="trl")
        destroy_pg.assert_called_once_with("group")
        assert generation._weight_update_group is None

    def test_weight_update_group_is_noop_when_sync_disabled(self):
        accelerator = SimpleNamespace(
            is_main_process=True,
            process_index=0,
            wait_for_everyone=MagicMock(),
        )
        client = MagicMock()

        with patch("trl.generation.sglang_generation.SGLangClient", return_value=client):
            generation = SGLangGeneration(
                model=object(),
                accelerator=accelerator,
                is_fsdp_enabled=False,
                processing_class=object(),
                sync_mode="none",
            )
            generation.init_weights_update_group()
            generation.destroy_weights_update_group()

        client.init_weights_update_group.assert_not_called()
        client.destroy_weights_update_group.assert_not_called()

    def test_sync_weights_updates_plain_parameters_from_distributed(self):
        accelerator = self._make_accelerator()
        client = MagicMock()
        model = torch.nn.Linear(2, 1, bias=False)

        with (
            patch("trl.generation.sglang_generation.SGLangClient", return_value=client),
            patch("trl.generation.sglang_generation.dist.broadcast") as broadcast,
        ):
            generation = SGLangGeneration(
                model=model,
                accelerator=accelerator,
                is_fsdp_enabled=False,
                processing_class=object(),
                sync_mode="distributed",
                weight_update_group_name="trl",
            )
            generation._weight_update_group = "group"
            generation.init_weights_update_group = MagicMock()

            generation.sync_weights()

        generation.init_weights_update_group.assert_called_once()
        client.pause_generation.assert_called_once_with(mode="retract")
        client.update_weights_from_distributed.assert_called_once()
        kwargs = client.update_weights_from_distributed.call_args.kwargs
        assert kwargs["names"] == ["weight"]
        assert kwargs["dtypes"] == [model.weight.dtype]
        assert kwargs["shapes"] == [tuple(model.weight.shape)]
        assert kwargs["group_name"] == "trl"
        assert kwargs["flush_cache"] is True
        assert kwargs["weight_version"] == "1"
        broadcast.assert_called_once()
        assert broadcast.call_args.args[0].data_ptr() == model.weight.data.data_ptr()
        assert broadcast.call_args.args[1] == 0
        assert broadcast.call_args.kwargs["group"] == "group"
        client.continue_generation.assert_called_once()

    def test_sync_weights_returns_when_sync_disabled(self):
        accelerator = self._make_accelerator()
        client = MagicMock()

        with patch("trl.generation.sglang_generation.SGLangClient", return_value=client):
            generation = SGLangGeneration(
                model=torch.nn.Linear(1, 1),
                accelerator=accelerator,
                is_fsdp_enabled=False,
                processing_class=object(),
                sync_mode="none",
            )
            generation.sync_weights()

        client.pause_generation.assert_not_called()
        client.update_weights_from_distributed.assert_not_called()

    def test_sync_weights_rejects_fsdp_for_now(self):
        accelerator = self._make_accelerator()

        with patch("trl.generation.sglang_generation.SGLangClient"):
            generation = SGLangGeneration(
                model=torch.nn.Linear(1, 1),
                accelerator=accelerator,
                is_fsdp_enabled=True,
                processing_class=object(),
                sync_mode="distributed",
            )

        with pytest.raises(NotImplementedError, match="FSDP"):
            generation.sync_weights()


def test_grpo_config_rejects_vllm_and_sglang(tmp_path):
    with pytest.raises(ValueError, match="mutually exclusive"):
        GRPOConfig(output_dir=tmp_path, use_vllm=True, use_sglang=True)


def test_grpo_config_sglang_sync_defaults(tmp_path):
    config = GRPOConfig(output_dir=tmp_path)

    assert config.sglang_sync_mode == "none"
    assert config.sglang_weight_update_group_name == "trl"
    assert config.sglang_weight_update_group_backend == "nccl"
    assert config.sglang_weight_update_server_world_size == 1


def test_grpo_config_rejects_invalid_sglang_sync_mode(tmp_path):
    with pytest.raises(ValueError, match="sglang_sync_mode"):
        GRPOConfig(output_dir=tmp_path, sglang_sync_mode="tensor")


def test_grpo_config_rejects_invalid_sglang_weight_update_backend(tmp_path):
    with pytest.raises(ValueError, match="sglang_weight_update_group_backend"):
        GRPOConfig(output_dir=tmp_path, sglang_weight_update_group_backend="gloo")


def test_grpo_config_rejects_invalid_sglang_weight_update_server_world_size(tmp_path):
    with pytest.raises(ValueError, match="sglang_weight_update_server_world_size"):
        GRPOConfig(output_dir=tmp_path, sglang_weight_update_server_world_size=0)

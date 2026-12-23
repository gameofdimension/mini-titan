# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the Qwen3 model (dense flavors).

The roundtrip tests mirror ``tests/unit_tests/cpu/test_state_dict_adapter.py``
and ``test_qkv_linear.py`` upstream at 08f7c391b, the commit mini-titan was
extracted from.
"""

import unittest
from unittest import mock

import spmd_types as spmd
import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.qwen3 import MODEL_FLAVORS, build_model_config
from torchtitan.models.qwen3.model import Qwen3Model
from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter
from torchtitan.protocols.module import Module


# flavor -> (tied embeddings, n_layers, dim, n_heads, n_kv_heads, ffn hidden dim)
_DENSE_FLAVORS = {
    "debugmodel": (True, 8, 256, 16, 8, 3072),
    "0.6B": (True, 28, 1024, 16, 8, 3072),
    "1.7B": (True, 28, 2048, 16, 8, 6144),
    "4B": (True, 36, 2560, 32, 8, 9728),
    "8B": (False, 36, 4096, 32, 8, 12288),
    "14B": (False, 40, 5120, 40, 8, 17408),
    "32B": (False, 64, 5120, 64, 8, 25600),
}


def _tp_sharding(config, key: str = "weight"):
    """TP-axis local type (R / I / S(dim)) of one parameter's state sharding."""
    sharding = config.sharding_config.state_shardings[key]
    return sharding.local_type[MeshAxisName.TP]


class TestQwen3DenseFlavors(unittest.TestCase):
    def test_only_dense_flavors_are_registered(self) -> None:
        self.assertEqual(set(MODEL_FLAVORS), set(_DENSE_FLAVORS))

    def test_dense_flavors_match_official_shapes(self) -> None:
        head_dim = 128
        for flavor, (
            tied,
            n_layers,
            dim,
            n_heads,
            n_kv_heads,
            hidden_dim,
        ) in _DENSE_FLAVORS.items():
            with self.subTest(flavor=flavor):
                config = build_model_config(flavor, seq_len=1024)
                self.assertEqual(config.enable_weight_tying, tied)
                self.assertEqual(config.dim, dim)
                self.assertEqual(len(config.layers), n_layers)
                for layer in config.layers:
                    # Dense layers route the FFN through feed_forward, not moe.
                    self.assertIsNone(layer.moe)
                    attention = layer.attention
                    self.assertEqual(
                        (attention.n_heads, attention.n_kv_heads, attention.head_dim),
                        (n_heads, n_kv_heads, head_dim),
                    )
                    # Qwen3 normalizes q/k heads (before RoPE) with eps=1e-6.
                    self.assertEqual(attention.qk_norm.normalized_shape, head_dim)
                    self.assertEqual(attention.qk_norm.eps, 1e-6)
                    self.assertEqual(layer.feed_forward.w13.out_features, hidden_dim)
                    self.assertEqual(layer.feed_forward.w2.in_features, hidden_dim)


class TestQwen3Sharding(unittest.TestCase):
    def test_tp_sharding_follows_sequence_parallel_setting(self) -> None:
        local_type = type(spmd.R)
        # Without SP the norm input is replicated, so its weight is invariant;
        # with SP the input is sequence-sharded and the weight is replicated.
        for enable_sp, norm_tp in ((False, local_type.I), (True, local_type.R)):
            with self.subTest(enable_sequence_parallel=enable_sp):
                config = build_model_config("debugmodel", seq_len=512)
                config.set_sharding_(
                    ParallelismConfig(enable_sequence_parallel=enable_sp)
                )
                self.assertEqual(_tp_sharding(config.tok_embeddings), spmd.S(0))
                self.assertEqual(_tp_sharding(config.lm_head), spmd.S(0))
                self.assertIs(_tp_sharding(config.norm), norm_tp)
                for layer in config.layers:
                    attention = layer.attention
                    # QK norm weights are per head dim, so they cannot be
                    # sharded over the head axis: they stay replicated.
                    self.assertIs(_tp_sharding(attention.qk_norm), local_type.R)
                    self.assertIs(_tp_sharding(layer.attention_norm), norm_tp)
                    self.assertIs(_tp_sharding(layer.ffn_norm), norm_tp)
                    self.assertEqual(_tp_sharding(attention.wo), spmd.S(1))
                    self.assertEqual(_tp_sharding(layer.feed_forward.w13), spmd.S(1))
                    self.assertEqual(_tp_sharding(layer.feed_forward.w2), spmd.S(1))


class TestQwen3StateDictAdapter(unittest.TestCase):
    def test_hf_roundtrip_preserves_tied_embedding_shape(self) -> None:
        build_config, max_context_length = MODEL_FLAVORS["debugmodel"]
        config = build_config(attn_backend="flex", seq_len=max_context_length)
        model = Qwen3Model(config)
        model.init_states()
        state_dict = model.state_dict()

        self.assertEqual(state_dict["tok_embeddings.weight"].ndim, 2)
        self.assertEqual(state_dict["lm_head.weight"].ndim, 2)

        adapter = Qwen3StateDictAdapter(config, hf_assets_path=None)
        hf_state_dict = adapter.to_hf(state_dict)
        self.assertEqual(hf_state_dict["model.embed_tokens.weight"].ndim, 2)
        self.assertNotIn("lm_head.weight", hf_state_dict)

        restored = adapter.from_hf(hf_state_dict)
        self.assertEqual(restored["tok_embeddings.weight"].ndim, 2)
        self.assertEqual(restored["lm_head.weight"].ndim, 2)
        model.load_state_dict(restored, strict=True)

    def test_hf_roundtrip_splits_native_fused_linears(self) -> None:
        build_config, max_context_length = MODEL_FLAVORS["debugmodel"]
        config = build_config(attn_backend="flex", seq_len=max_context_length)
        model = Qwen3Model(config)
        model.init_states()
        state_dict = model.state_dict()
        qkv_key = "layers.0.attention.qkv_linear.wqkv.weight"
        w13_key = "layers.0.feed_forward.w13.weight"
        self.assertIn(qkv_key, state_dict)
        self.assertIn(w13_key, state_dict)

        adapter = Qwen3StateDictAdapter(config, hf_assets_path=None)
        hf_state_dict = adapter.to_hf(state_dict)
        self.assertEqual(
            tuple(hf_state_dict["model.layers.0.self_attn.q_proj.weight"].shape),
            (16 * 128, config.dim),
        )
        for name in ("k_proj", "v_proj"):
            self.assertEqual(
                tuple(
                    hf_state_dict[f"model.layers.0.self_attn.{name}.weight"].shape
                ),
                (8 * 128, config.dim),
            )
        torch.testing.assert_close(
            hf_state_dict["model.layers.0.mlp.gate_proj.weight"],
            state_dict[w13_key][0],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            hf_state_dict["model.layers.0.mlp.up_proj.weight"],
            state_dict[w13_key][1],
            rtol=0,
            atol=0,
        )
        self.assertEqual(
            hf_state_dict["model.layers.0.self_attn.q_norm.weight"].shape,
            state_dict["layers.0.attention.q_norm.weight"].shape,
        )

        restored = adapter.from_hf(hf_state_dict)
        self.assertEqual(restored.keys(), state_dict.keys())
        for key in state_dict:
            torch.testing.assert_close(restored[key], state_dict[key], rtol=0, atol=0)
        model.load_state_dict(restored, strict=True)


class TestQwen3Forward(unittest.TestCase):
    def test_forward_isolates_packed_documents(self) -> None:
        config = build_model_config("debugmodel", seq_len=512)
        model = Qwen3Model(config)
        model.init_states()
        doc_len = 64
        torch.manual_seed(0)
        tokens = torch.randint(0, config.vocab_size, (2 * doc_len,))
        # Two packed documents; positions restart at the second one.
        positions = torch.cat([torch.arange(doc_len), torch.arange(doc_len)])
        attention_metadata = model._get_attention_metadata(positions=positions)

        perturbed_tail = tokens.clone()
        perturbed_tail[doc_len:] = (perturbed_tail[doc_len:] + 1) % config.vocab_size
        perturbed_head = tokens.clone()
        perturbed_head[:doc_len] = (perturbed_head[:doc_len] + 1) % config.vocab_size
        with torch.no_grad():
            out = model(tokens, positions, attention_metadata)
            out_perturbed_tail = model(perturbed_tail, positions, attention_metadata)
            out_perturbed_head = model(perturbed_head, positions, attention_metadata)

        self.assertEqual(out.shape, (2 * doc_len, config.vocab_size))
        # Causality: changing document 2 leaves document 1 untouched.
        torch.testing.assert_close(
            out[:doc_len], out_perturbed_tail[:doc_len], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(out[doc_len:], out_perturbed_tail[doc_len:]))
        # Document isolation: document 2 must not attend to document 1.
        torch.testing.assert_close(
            out[doc_len:], out_perturbed_head[doc_len:], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(out[:doc_len], out_perturbed_head[:doc_len]))


class TestQwen3WeightTying(unittest.TestCase):
    def test_parallelize_reties_weights_after_distributing_states(self) -> None:
        config = build_model_config("debugmodel", seq_len=512)
        model = Qwen3Model(config)
        model.init_states()
        self.assertIs(model.tok_embeddings.weight, model.lm_head.weight)

        def untie_weights(module, parallelism_context) -> None:
            # Stand-in for ``Module._distribute_states``, which registers a new
            # Parameter in each module.
            module.tok_embeddings.register_parameter(
                "weight", nn.Parameter(module.tok_embeddings.weight.detach().clone())
            )

        # FSDP all-gathers the shared weight once per unit only if it sees one
        # parameter, so the tie has to hold again by the end of ``_parallelize``.
        with mock.patch.object(Module, "_parallelize", untie_weights):
            model._parallelize(parallelism_context=None)

        self.assertIs(model.tok_embeddings.weight, model.lm_head.weight)


if __name__ == "__main__":
    unittest.main()

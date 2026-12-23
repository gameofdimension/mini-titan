# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the per-microbatch FLOPs estimator.

Adapted from ``tests/unit_tests/cpu/models/common/test_flops_estimators.py``
upstream at qwen3-repro (51bb731d4); the recorded Qwen3 constant is theirs.
"""

import unittest

import torch
from torch import nn

from torchtitan.models.common.attention import InnerAttention
from torchtitan.models.common.config_utils import make_gqa_config
from torchtitan.models.common.flops import (
    active_parameter_flops_per_token,
    get_parameter_counts,
)
from torchtitan.models.deepseek_v3 import build_model_config as build_deepseek_v3
from torchtitan.models.deepseek_v4 import build_model_config as build_deepseek_v4
from torchtitan.models.kimi_k3 import build_model_config as build_kimi_k3
from torchtitan.models.qwen3 import build_model_config as build_qwen3
from torchtitan.observability.metrics import compute_training_performance_metrics

SEQ_LEN = 128


def _build(build_model_config, flavor="debugmodel"):
    config = build_model_config(flavor, seq_len=SEQ_LEN)
    with torch.device("meta"):
        model = config.build()
    return config, model


def _full_context(num_tokens):
    # Every query attends to SEQ_LEN keys, so the estimate matches the former
    # full-length per-token formula.
    return {
        "input": torch.empty(num_tokens, dtype=torch.long),
        "positions": torch.full((num_tokens,), SEQ_LEN - 1),
        "padding_mask": torch.zeros(num_tokens, dtype=torch.bool),
    }


def _attention_flops_per_key(attention):
    return 6 * attention.n_heads * 2 * attention.head_dim


class TestDecoderFlopsEstimator(unittest.TestCase):
    def test_qwen3_full_context_matches_upstream_recorded_value(self) -> None:
        config, model = _build(build_qwen3)
        estimate = config.build_flops_estimator(model, seq_len=SEQ_LEN)
        # Recorded by upstream's test_text_estimates_preserve_main.
        self.assertEqual(estimate(_full_context(256)), 217_093_632 * 256)

    def test_attention_counts_each_query_at_its_document_position(self) -> None:
        config, model = _build(build_qwen3)
        estimate = config.build_flops_estimator(model, seq_len=SEQ_LEN)
        # Two packed documents of lengths 3 and 2, then one padding token. The
        # five real queries attend to 1 + 2 + 3 + 1 + 2 = 9 keys in total.
        inputs = {
            "input": torch.empty(6),
            "positions": torch.tensor([0, 1, 2, 0, 1, 2]),
            "padding_mask": torch.tensor([False] * 5 + [True]),
        }
        expected = 5 * active_parameter_flops_per_token(model)
        for layer in config.layers:
            expected += 9 * _attention_flops_per_key(layer.attention)
        self.assertEqual(estimate(inputs), expected)
        # Counting the padded query adds one parameter pass plus its 3 keys.
        unpadded = {**inputs, "padding_mask": torch.zeros(6, dtype=torch.bool)}
        self.assertEqual(
            estimate(unpadded) - estimate(inputs),
            active_parameter_flops_per_token(model)
            + 3
            * sum(_attention_flops_per_key(layer.attention) for layer in config.layers),
        )

    def test_parameter_counts_include_embeddings_and_deduplicate_tied_weights(
        self,
    ) -> None:
        model = nn.Module()
        model.embedding = nn.Embedding(8, 4)
        model.lm_head = nn.Linear(4, 8, bias=False)
        self.assertEqual(get_parameter_counts(model), (64, 64))
        self.assertEqual(active_parameter_flops_per_token(model), 6 * 32)
        model.embedding.weight = model.lm_head.weight
        self.assertEqual(get_parameter_counts(model), (32, 32))
        self.assertEqual(active_parameter_flops_per_token(model), 6 * 32)

    def test_gqa_attention_without_quadratic_kernel_is_not_estimated(self) -> None:
        attention = make_gqa_config(
            dim=64,
            n_heads=4,
            wqkv_param_init={"weight": nn.init.normal_},
            wo_param_init={"weight": nn.init.normal_},
            inner_attention=InnerAttention.Config(),
            rope=None,
        )
        with self.assertRaises(NotImplementedError):
            attention.flops(torch.zeros(3, dtype=torch.long))


class TestLegacyModelsKeepPerTokenEstimate(unittest.TestCase):
    def test_models_without_attention_flops_opt_out_at_build_time(self) -> None:
        for build_model_config in (
            build_deepseek_v3,
            build_deepseek_v4,
            build_kimi_k3,
        ):
            with self.subTest(builder=build_model_config.__module__):
                config, model = _build(build_model_config)
                with self.assertRaises(NotImplementedError):
                    config.build_flops_estimator(model, seq_len=SEQ_LEN)
                # The per-token estimate they fall back to is still there.
                nparams, flops_per_token = config.get_nparams_and_flops(
                    model, SEQ_LEN
                )
                self.assertGreater(nparams, 0)
                self.assertGreater(flops_per_token, 0)


class TestTrainingPerformanceMetrics(unittest.TestCase):
    def test_mfu_uses_the_interval_flops(self) -> None:
        metrics = compute_training_performance_metrics(
            num_tokens=1000,
            elapsed_time=2.0,
            non_data_parallel_size=1,
            num_flops=0.5e12,
            gpu_peak_flops=119.5e12,
            has_quantization=False,
        )
        self.assertAlmostEqual(metrics["tokens_per_second"], 500.0)
        self.assertAlmostEqual(metrics["tflops"], 0.25)
        self.assertAlmostEqual(metrics["mfu_percent"], 100 * 0.25e12 / 119.5e12)


if __name__ == "__main__":
    unittest.main()

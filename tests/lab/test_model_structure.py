"""Constructor-only tests for the pinned dense MiniMind model."""

import unittest

import torch

from lab.inspect_model import build_model, fingerprints, parameter_breakdown


class ModelStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model()

    @classmethod
    def tearDownClass(cls):
        del cls.model

    def test_cpu_and_configuration(self):
        model = self.model
        self.assertEqual(type(model).__name__, "MiniMindForCausalLM")
        self.assertEqual(type(model.model).__name__, "MiniMindModel")
        self.assertEqual({p.device.type for p in model.parameters()}, {"cpu"})
        self.assertEqual({p.dtype for p in model.parameters()}, {torch.float32})
        expected = {
            "model_type": "minimind", "vocab_size": 6400, "hidden_size": 768,
            "num_hidden_layers": 8, "num_attention_heads": 8,
            "num_key_value_heads": 4, "head_dim": 96, "intermediate_size": 2432,
            "hidden_act": "silu", "rms_norm_eps": 1e-6, "dropout": 0.0,
            "max_position_embeddings": 32768, "rope_theta": 1e6,
            "inference_rope_scaling": False, "rope_scaling": None,
            "tie_word_embeddings": True, "use_moe": False,
        }
        self.assertEqual({key: getattr(model.config, key) for key in expected}, expected)
        self.assertEqual(len(model.model.layers), 8)

    def test_dense_grouped_query_blocks(self):
        for layer in self.model.model.layers:
            self.assertEqual(type(layer.mlp).__name__, "FeedForward")
            attention = layer.self_attn
            self.assertEqual(type(attention).__name__, "Attention")
            self.assertTrue(attention.is_causal)
            self.assertEqual(
                (attention.n_local_heads, attention.n_local_kv_heads,
                 attention.head_dim, attention.n_rep),
                (8, 4, 96, 2),
            )
        self.assertFalse(any(type(m).__name__ == "MOEFeedForward" for m in self.model.modules()))

    def test_counts_match_m0_arithmetic(self):
        params = list(self.model.parameters())
        self.assertEqual(len(params), 90)
        self.assertEqual(sum(p.numel() for p in params), 63_912_192)
        self.assertEqual(sum(p.numel() for p in params if p.requires_grad), 63_912_192)
        self.assertEqual(sum(p.numel() for p in params if not p.requires_grad), 0)
        self.assertEqual(
            [sum(p.numel() for p in layer.parameters()) for layer in self.model.model.layers],
            [7_374_528] * 8,
        )
        self.assertEqual(
            {row["component"]: row["unique_elements"] for row in parameter_breakdown(self.model)},
            {
                "token_embedding": 4_915_200, "query_projection": 4_718_592,
                "key_projection": 2_359_296, "value_projection": 2_359_296,
                "attention_output_projection": 4_718_592, "attention_norm": 1_536,
                "gate_projection": 14_942_208, "up_projection": 14_942_208,
                "down_projection": 14_942_208, "block_norm": 12_288,
                "final_norm": 768, "output_projection": 0,
            },
        )

    def test_parameter_shapes(self):
        self.assertEqual(list(self.model.model.embed_tokens.weight.shape), [6400, 768])
        self.assertEqual(list(self.model.model.norm.weight.shape), [768])
        expected = {
            "self_attn.q_proj.weight": (768, 768), "self_attn.k_proj.weight": (384, 768),
            "self_attn.v_proj.weight": (384, 768), "self_attn.o_proj.weight": (768, 768),
            "self_attn.q_norm.weight": (96,), "self_attn.k_norm.weight": (96,),
            "mlp.gate_proj.weight": (2432, 768), "mlp.up_proj.weight": (2432, 768),
            "mlp.down_proj.weight": (768, 2432), "input_layernorm.weight": (768,),
            "post_attention_layernorm.weight": (768,),
        }
        for layer in self.model.model.layers:
            self.assertEqual({n: tuple(p.shape) for n, p in layer.named_parameters()}, expected)

    def test_weight_tying_and_state_dict(self):
        embed, head = self.model.model.embed_tokens.weight, self.model.lm_head.weight
        self.assertIs(embed, head)
        self.assertEqual(embed.untyped_storage().data_ptr(), head.untyped_storage().data_ptr())
        self.assertEqual(list(head.shape), [6400, 768])
        self.assertIsNone(self.model.lm_head.bias)
        self.assertEqual(
            [name for name, p in self.model.named_parameters() if p is embed],
            ["model.embed_tokens.weight"],
        )
        state = self.model.state_dict()
        self.assertEqual(state["model.embed_tokens.weight"].data_ptr(), state["lm_head.weight"].data_ptr())

    def test_rope_buffers(self):
        buffers = dict(self.model.named_buffers())
        self.assertEqual(set(buffers), {"model.freqs_cos", "model.freqs_sin"})
        state = self.model.state_dict()
        for name, buffer in buffers.items():
            self.assertNotIn(name, state)
            self.assertEqual(tuple(buffer.shape), (32768, 96))
            self.assertEqual(buffer.dtype, torch.float32)
            self.assertEqual(buffer.device.type, "cpu")
            self.assertFalse(buffer.requires_grad)
            self.assertTrue(torch.isfinite(buffer).all().item())
        self.assertEqual(buffers["model.freqs_cos"][0].unique().tolist(), [1.0])
        self.assertEqual(buffers["model.freqs_sin"][0].unique().tolist(), [0.0])

    def test_initialized_parameters_are_finite(self):
        for name, param in self.model.named_parameters():
            self.assertTrue(torch.isfinite(param.detach()).all().item(), name)
        self.assertTrue((self.model.model.norm.weight == 1).all().item())
        self.assertAlmostEqual(self.model.lm_head.weight.detach().std().item(), 0.02, delta=0.001)


class SeedTests(unittest.TestCase):
    def test_same_seed_reproduces_selected_tensors(self):
        # Only fingerprints survive each construction.
        first = fingerprints(build_model(42))
        second = fingerprints(build_model(42))
        different = fingerprints(build_model(43))
        self.assertEqual(first, second)
        self.assertNotEqual(first["model.embed_tokens.weight"], different["model.embed_tokens.weight"])
        self.assertEqual(first["model.norm.weight"], different["model.norm.weight"])
        self.assertEqual(first["model.freqs_cos"], different["model.freqs_cos"])

"""CPU checks for the native dense model's forward outputs and shapes."""

import unittest

import torch

from lab.inspect_forward import (
    EXPECTED_IDS,
    SHAPE_CASES,
    parameter_fingerprints,
    run_forward,
    synthetic_ids,
    trace_forward,
)
from lab.inspect_model import build_model
from lab.inspect_tokenizer import TEXT_CASES, load_tokenizer


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model().eval()
        cls.before = parameter_fingerprints(cls.model)
        ids = load_tokenizer().encode(TEXT_CASES["english"], add_special_tokens=False)
        cls.input_ids = torch.tensor([ids], dtype=torch.long, device="cpu")
        cls.output, cls.shapes, _ = trace_forward(cls.model, cls.input_ids)

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.output

    def test_native_output_for_pinned_input(self):
        output = self.output
        self.assertEqual(self.input_ids.tolist(), [EXPECTED_IDS])
        self.assertEqual(self.input_ids.dtype, torch.int64)
        self.assertEqual(type(output).__name__, "MoeCausalLMOutputWithPast")
        self.assertEqual(tuple(output.logits.shape), (1, 10, 6400))
        self.assertEqual(output.logits.dtype, torch.float32)
        self.assertEqual(output.logits.device.type, "cpu")
        self.assertTrue(torch.isfinite(output.logits).all().item())
        self.assertEqual(tuple(output.hidden_states.shape), (1, 10, 768))
        self.assertTrue(torch.isfinite(output.hidden_states).all().item())
        self.assertIsNone(output.loss)
        self.assertEqual(output.aux_loss.item(), 0.0)
        self.assertEqual(output.past_key_values, [None] * 8)

    def test_projection_norm_and_block_shapes(self):
        expected = {
            "model.embed_tokens": [1, 10, 768],
            "model.norm": [1, 10, 768],
            "lm_head": [1, 10, 6400],
        }
        block_shapes = {
            "self_attn.q_proj": [1, 10, 768],
            "self_attn.k_proj": [1, 10, 384],
            "self_attn.v_proj": [1, 10, 384],
            "self_attn.q_norm": [1, 10, 8, 96],
            "self_attn.k_norm": [1, 10, 4, 96],
            "self_attn.o_proj": [1, 10, 768],
            "mlp.gate_proj": [1, 10, 2432],
            "mlp.up_proj": [1, 10, 2432],
            "mlp.down_proj": [1, 10, 768],
        }
        for index in range(8):
            prefix = f"model.layers.{index}"
            expected[prefix] = [1, 10, 768]
            expected.update({f"{prefix}.{name}": shape for name, shape in block_shapes.items()})
        self.assertEqual(self.shapes, expected)

    def test_requested_batch_and_sequence_dimensions(self):
        for batch, length in SHAPE_CASES:
            with self.subTest(batch=batch, length=length):
                ids = synthetic_ids(batch, length)
                self.assertEqual(tuple(ids.shape), (batch, length))
                output = run_forward(self.model, ids)
                self.assertEqual(tuple(output.logits.shape), (batch, length, 6400))
                self.assertEqual(tuple(output.hidden_states.shape), (batch, length, 768))
                self.assertTrue(torch.isfinite(output.logits).all().item())
                self.assertTrue(torch.isfinite(output.hidden_states).all().item())

    def test_last_position_probability_normalization(self):
        probabilities = self.output.logits[0, -1].softmax(dim=-1)
        self.assertEqual(tuple(probabilities.shape), (6400,))
        self.assertTrue(torch.isfinite(probabilities).all().item())
        self.assertTrue((probabilities >= 0).all().item())
        self.assertAlmostEqual(probabilities.sum().item(), 1.0, delta=1e-6)

    def test_repeated_forward_outputs_are_exact(self):
        first = run_forward(self.model, self.input_ids)
        second = run_forward(self.model, self.input_ids)
        self.assertTrue(torch.equal(self.output.logits, first.logits))
        self.assertTrue(torch.equal(first.logits, second.logits))
        self.assertTrue(torch.equal(first.hidden_states, second.hidden_states))

    def test_parameter_contents_are_unchanged(self):
        self.assertEqual(len(self.before), 90)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 63_912_192)
        run_forward(self.model, self.input_ids)
        self.assertEqual(self.before, parameter_fingerprints(self.model))

    def test_forward_creates_no_gradients(self):
        output = run_forward(self.model, self.input_ids)
        self.assertFalse(self.model.training)
        self.assertFalse(output.logits.requires_grad)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

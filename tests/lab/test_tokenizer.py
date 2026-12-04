"""Regression checks for the pinned MiniMind tokenizer assets and behavior."""

import hashlib
import unittest

from lab.inspect_tokenizer import MODEL_DIR, chat_cases, load_tokenizer


# Canonical LF digests recorded by M0, before the runtime experiments.
ASSET_HASHES = {
    "tokenizer.json": "71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668",
    "tokenizer_config.json": "d7cd6a60c9f191c4f9ffec69b2eb289ad2f960366724f328b681ae1e46e4c110",
}
USER_TURN = "<|im_start|>user\nPing?<|im_end|>\n"
ASSISTANT_PREFIX = "<|im_start|>assistant\n"
EMPTY_THINKING = "<think>\n\n</think>\n\n"


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer()

    def test_assets_match_m0(self):
        for name, expected in ASSET_HASHES.items():
            with self.subTest(asset=name):
                raw = (MODEL_DIR / name).read_bytes()
                self.assertEqual(hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), expected)

    def test_local_class_and_vocabulary(self):
        tokenizer = self.tokenizer
        self.assertEqual(type(tokenizer).__name__, "PreTrainedTokenizerFast")
        self.assertTrue(tokenizer.is_fast)
        self.assertEqual(tokenizer.vocab_size, 6400)
        self.assertEqual(len(tokenizer), 6400)
        self.assertEqual(sorted(tokenizer.get_vocab().values()), list(range(6400)))

    def test_special_token_roles(self):
        for role, token, token_id in (
            ("bos", "<|im_start|>", 1), ("eos", "<|im_end|>", 2),
            ("pad", "<|endoftext|>", 0), ("unk", "<|endoftext|>", 0),
        ):
            with self.subTest(role=role):
                self.assertEqual(getattr(self.tokenizer, role + "_token"), token)
                self.assertEqual(getattr(self.tokenizer, role + "_token_id"), token_id)

    def test_added_tokens_and_decode_filter(self):
        tokenizer = self.tokenizer
        added = tokenizer.added_tokens_decoder
        self.assertEqual(set(added), set(range(36)))
        self.assertEqual({i for i, token in added.items() if token.special}, set(range(21)))
        self.assertEqual(set(tokenizer.all_special_ids), set(range(21)))
        for token_id, marker in enumerate((
            "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>",
        ), start=21):
            with self.subTest(marker=marker):
                self.assertEqual(tokenizer.encode(marker, add_special_tokens=False), [token_id])
                self.assertEqual(tokenizer.decode([1, token_id, 2], skip_special_tokens=True), marker)

    def test_no_automatic_bos_or_eos(self):
        # The pinned vocabulary maps the literal 'a' to 100; no post-processor wraps it.
        self.assertEqual(self.tokenizer.encode("a", add_special_tokens=True), [100])
        self.assertEqual(self.tokenizer.encode("", add_special_tokens=True), [])
        self.assertEqual(self.tokenizer.num_special_tokens_to_add(), 0)
        self.assertEqual(self.tokenizer.encode("<|im_start|>a<|im_end|>"), [1, 100, 2])

    def test_plain_text_round_trip_and_determinism(self):
        tokenizer = self.tokenizer
        for text in (" Hi  月光. ", "வணக்கம்", "🙂𠮷e\u0301", "a\r\n\tb", ""):
            with self.subTest(text=text):
                ids = tokenizer.encode(text, add_special_tokens=False)
                self.assertEqual(ids, tokenizer.encode(text, add_special_tokens=False))
                self.assertTrue(all(0 < token_id < 6400 for token_id in ids))
                self.assertEqual(tokenizer.decode(ids, skip_special_tokens=False), text)

    def test_pinned_byte_level_merge(self):
        # The pinned merge table includes ('Ġ', 't'), with Ġ representing a space byte.
        self.assertEqual(self.tokenizer.tokenize(" t"), ["Ġt"])
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(" t")), " t")

    def test_padding_and_truncation(self):
        tokenizer = self.tokenizer
        self.assertEqual(tokenizer.model_max_length, 131072)
        self.assertEqual((tokenizer.padding_side, tokenizer.truncation_side), ("right", "right"))
        self.assertEqual(tokenizer("a").input_ids, [100])
        batch = tokenizer("a", padding="max_length", max_length=3)
        self.assertEqual(batch.input_ids, [100, 0, 0])
        self.assertEqual(batch.attention_mask, [1, 0, 0])
        self.assertEqual(tokenizer("a b", truncation=True, max_length=1).input_ids, [100])

    def test_chat_role_markers_and_generation(self):
        tokenizer = self.tokenizer
        user = [{"role": "user", "content": "Ping?"}]
        self.assertEqual(tokenizer.apply_chat_template(user, tokenize=False), USER_TURN)
        self.assertEqual(
            tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True),
            USER_TURN + ASSISTANT_PREFIX + EMPTY_THINKING,
        )
        self.assertEqual(
            tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True, open_thinking=True),
            USER_TURN + ASSISTANT_PREFIX + "<think>\n",
        )

    def test_chat_assistant_and_tool_rendering(self):
        tokenizer = self.tokenizer
        cases = {name: (messages, options) for name, messages, options in chat_cases()}
        messages, options = cases["reasoning-content"]
        self.assertEqual(
            tokenizer.apply_chat_template(messages, tokenize=False, **options),
            USER_TURN + ASSISTANT_PREFIX + "<think>\nEcho the cue.\n</think>\n\nPong.<|im_end|>\n",
        )
        messages, options = cases["tool"]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, **options)
        self.assertTrue(rendered.startswith("<|im_start|>system\n"))
        self.assertIn('\n<tool_call>\n{"name": "lookup_color", "arguments": {}}\n</tool_call>', rendered)
        self.assertTrue(rendered.endswith(
            "<|im_start|>user\n<tool_response>\nblue\n</tool_response><|im_end|>\n"
        ))

    def test_chat_template_tokenization_matches_manual_encoding(self):
        tokenizer = self.tokenizer
        for name, messages, options in chat_cases():
            with self.subTest(chat=name):
                text = tokenizer.apply_chat_template(messages, tokenize=False, **options)
                ids = tokenizer.apply_chat_template(messages, tokenize=True, **options)
                self.assertEqual(ids, tokenizer.encode(text, add_special_tokens=False))
                self.assertEqual(tokenizer.decode(ids, skip_special_tokens=False), text)
                self.assertEqual(ids[0], 1)
                self.assertTrue(all(0 <= token_id < 6400 for token_id in ids))

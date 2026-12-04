"""Print deterministic, local-only MiniMind tokenizer observations as JSON lines."""

import json
import os
from pathlib import Path
from importlib.metadata import version


MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
TEXT_CASES = {
    "english": "Rain taps the glass.",
    "chinese": "月光落在窗边。",
    "mixed": "Open 窗户, please.",
    "tamil": "வணக்கம்!",
    "code": "def inc(x):\n    return x + 1",
    "math": "3.14 * 2 = 6.28; √9 = 3",
    "punctuation": "Wait… “yes?!”",
    "emoji": "🙂👩‍🔬",
    "spaces": "  a   b  ",
    "newline-tab": "x\r\n\ty\n",
    "empty": "",
    "rare-and-combining": "𠮷 e\u0301 é",
    "literal-markers": "<|endoftext|><|im_start|><think><|im_end|>",
}
MARKERS = (
    "<|im_start|>system\n", "<|im_start|>user\n", "<|im_start|>assistant\n",
    "<|im_end|>\n", "<think>", "</think>", "<tools>", "</tools>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
)


def load_tokenizer():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=False
    )


def chat_cases():
    user = {"role": "user", "content": "Ping?"}
    system = {"role": "system", "content": "Be brief."}
    reply = {"role": "assistant", "content": "Pong."}
    follow_up = {"role": "user", "content": "Again?"}
    reasoning = dict(reply, reasoning_content="Echo the cue.")
    tool = {
        "type": "function",
        "function": {
            "name": "lookup_color",
            "description": "Return a color.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "lookup_color", "arguments": {}}}],
    }
    return (
        ("user", [user], {}),
        ("system-user", [system, user], {}),
        ("reply", [user, reply], {}),
        ("multi-turn", [system, user, reply, follow_up], {}),
        ("generation-default", [user], {"add_generation_prompt": True}),
        ("generation-thinking", [user], {"add_generation_prompt": True, "open_thinking": True}),
        ("reasoning-content", [user, reasoning], {}),
        ("tool", [user, call, {"role": "tool", "content": "blue"}], {"tools": [tool]}),
    )


def emit(**record):
    print(json.dumps(record, ensure_ascii=False))


def main():
    tokenizer = load_tokenizer()
    vocab = tokenizer.get_vocab()
    added = tokenizer.added_tokens_decoder
    emit(
        kind="metadata", tokenizer_class=type(tokenizer).__name__,
        versions={name: version(name) for name in ("transformers", "tokenizers", "jinja2")},
        base_size=tokenizer.vocab_size, total_size=len(tokenizer),
        id_range=[min(vocab.values()), max(vocab.values())],
        roles={role: [getattr(tokenizer, role + "_token"), getattr(tokenizer, role + "_token_id")]
               for role in ("bos", "eos", "pad", "unk")},
        added=len(added), added_special=[i for i, token in added.items() if token.special],
        all_special_ids=sorted(tokenizer.all_special_ids),
        model_max_length=tokenizer.model_max_length, padding_side=tokenizer.padding_side,
        truncation_side=tokenizer.truncation_side,
        inserted_specials=tokenizer.num_special_tokens_to_add(),
    )
    for name, text in TEXT_CASES.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        emit(
            kind="text", name=name, text=text, ids=ids,
            tokens=tokenizer.convert_ids_to_tokens(ids), token_count=len(ids),
            characters=len(text), utf8_bytes=len(text.encode("utf-8")),
            decoded=decoded, exact=decoded == text,
            unk_id_hits=ids.count(tokenizer.unk_token_id),
            same_with_auto_specials=ids == tokenizer.encode(text, add_special_tokens=True),
        )
    for name, messages, options in chat_cases():
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, **options)
        ids = tokenizer.apply_chat_template(messages, tokenize=True, **options)
        emit(
            kind="chat", name=name, rendered=rendered, ids=ids,
            token_count=len(ids),
            matches_manual=ids == tokenizer.encode(rendered, add_special_tokens=False),
            decoded_exact=tokenizer.decode(ids, skip_special_tokens=False) == rendered,
        )
    emit(kind="markers", ids={marker: tokenizer.encode(marker, add_special_tokens=False)
                             for marker in MARKERS})
    emit(
        kind="length",
        plain=dict(tokenizer("a b")),
        padded=dict(tokenizer("a b", padding="max_length", max_length=5)),
        truncated=dict(tokenizer("a b", truncation=True, max_length=1)),
    )
    emoji_ids = tokenizer.encode("🙂", add_special_tokens=False)
    literal_ids = tokenizer.encode(TEXT_CASES["literal-markers"], add_special_tokens=False)
    emit(
        kind="edges",
        pre_tokens=tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str("Rain taps!"),
        emoji_ids=emoji_ids,
        emoji_piece_decodes=[tokenizer.decode([i]) for i in emoji_ids],
        literal_markers_skipped=tokenizer.decode(literal_ids, skip_special_tokens=True),
    )


if __name__ == "__main__":
    main()

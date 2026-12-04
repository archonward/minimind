# M1.2 — Tokenizer fundamentals and runtime validation

**Date** 4 December 2026 (Singapore)  
**Scope** Bundled tokenizer inspection and synthetic Windows CPU checks. The owner accepted M1.1 at `48c16a6696e00ff40b95200a853af492f6a7d26e` and authorized M1.2. The upstream source baseline is `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`.

## 1. From text to token IDs

A tokenizer converts a string to a sequence of integers from a fixed vocabulary. The model consumes those IDs. A token can represent a word, a fragment, whitespace, a byte fragment, or a control marker. Decoding maps the IDs back to text.

### What the pinned source specifies

1. The byte-level pre-tokenizer uses a regex to divide ordinary input into chunks. It represents the UTF-8 bytes in each chunk using a reversible 256-symbol alphabet. Some symbols look like unusual letters. For instance, `Ġ` represents a space and `Ċ` a line feed. The assets disable prefix-space insertion and have no normalizer.
2. Byte-pair encoding (BPE) starts with byte symbols in each chunk. It repeatedly joins eligible adjacent pairs by their rank in the stored merge list. Each final symbol or merged piece maps to its stored vocabulary ID. The bundle has 6,400 vocabulary entries and 6,108 ranked merge rules. For example, its sixth rule joins `Ġ` and `t`. The BPE model sets `byte_fallback=false` and has no model-level unknown token. Byte coverage comes from the byte alphabet itself.
3. The byte-level decoder reassembles bytes from the token pieces and decodes UTF-8. Added-token literals, such as `<|im_start|>`, are recognized as units by the tokenizer before normal BPE handling. The `special` flag governs filtering during special-skipping decode.
4. The asset has no post-processor, and the wrapper configuration disables automatic BOS and EOS insertion and decoding cleanup. The backend has no persistent padding or truncation configuration. The wrapper publishes `model_max_length=131072`.

For an **illustrative BPE example**, suppose a made-up vocabulary starts with the symbols `n e s t`. If the learned pair `e + s → es` ranks before the pair `n + es → nes`, an encoder might transform `n e s t → n es t → nes t`. These are hypothetical rules. The actual MiniMind `Ġ + t → Ġt` rule is anchored in its asset and checked by the tests.

The upstream training example seeds its BPE trainer with the byte alphabet, reserves 36 entries, learns merges from text and writes to `model_learn_tokenizer/`. It accepts pretraining `text` or dialogue `content` fields. Its reserved list is later split into special and ordinary added tokens. M1.2 inspected that code only.

| Upstream call site | Source behavior |
| --- | --- |
| `trainer/trainer_utils.py`, `init_model` | Loads `AutoTokenizer.from_pretrained(tokenizer_path)` with default `../model` and then constructs the model. The M1.2 loader calls Transformers directly with a resolved local path, `local_files_only=True`, and `trust_remote_code=False`. |
| `dataset/lm_dataset.py`, `PretrainDataset` | Tokenizes up to `max_length - 2` with automatic special tokens disabled, wraps IDs explicitly with BOS and EOS, then pads with ID 0. |
| `dataset/lm_dataset.py`, `SFTDataset` | Parses tool JSON where needed, renders the chat, applies upstream chat preprocessing/postprocessing, tokenizes, slices on the right and pads. The source forms assistant and end-of-message marker sequences by encoding complete text markers. SFT label masking is reserved for M1.6. |

### What the runtime confirmed

| Check | Observed on CPython 3.10.22, Transformers 4.57.6, Tokenizers 0.22.2 and Jinja2 3.1.2 |
| --- | --- |
| Loader and vocabulary | `PreTrainedTokenizerFast`, base size and total length both 6,400, IDs contiguous from 0 to 6,399 |
| BOS and EOS | `<\|im_start\|>` = 1, `<\|im_end\|>` = 2 |
| PAD and UNK wrapper roles | `<\|endoftext\|>` = 0 for both |
| Added tokens | 36 entries already present in the base vocabulary. IDs 0–20 are special. IDs 21–26 are ordinary added tool/thinking delimiters. IDs 27–35 are ordinary reserved buffer entries. |
| Automatic wrapping | `num_special_tokens_to_add()` returned 0. All 13 text cases produced identical IDs with `add_special_tokens=True` and `False`. A literal marker still encodes to its ID. |
| Default length handling | Right padding and right truncation when requested. The plain call on `"a b"` returned IDs `[100, 363]`, mask `[1, 1]`. Explicit max-length padding to 5 returned IDs `[100, 363, 0, 0, 0]`, mask `[1, 1, 0, 0, 0]`. Explicit truncation to 1 returned `[100]`, mask `[1]`. |

The runtime exposes the configured maximum of 131,072. This is tokenizer metadata. The upstream model's positional cache and the two trainer sequence lengths are separate settings. Likewise, the wrapper's UNK alias is an exposed ID, while the backend BPE has no unknown-token entry. In these tests the only occurrence of ID 0 in raw encoding came from explicitly spelling the PAD/UNK literal. Padding also uses ID 0 when requested. Neither observation indicates a failed text encoding.

The pre-tokenizer returned `[["Rain", [0, 4]], ["Ġtaps", [4, 9]], ["!", [9, 10]]]` for `"Rain taps!"`. BPE can split each chunk further. For instance, the English example below uses `Ġt`, `ap`, and `s` for the second word and its preceding space.

## 2. Synthetic encoding and decoding

Each record below shows the case, input, counts in **tokens / Unicode code points / UTF-8 bytes**, IDs, and token representations. The quoted strings escape whitespace and selected invisible or combining characters for readability. **Every decoded output exactly matched its quoted input** with `skip_special_tokens=False`. ID 0 was absent except in `literal-markers`, where it occurred once because the input contains the literal `<|endoftext|>`.

```text
english
"Rain taps the glass."
10/20/20
[85,740,297,1175,118,309,492,111,1388,49]
["R","ain","Ġt","ap","s","Ġthe","Ġg","l","ass","."]

chinese
"月光落在窗边。"
7/7/21
[1728,1221,2669,369,4905,1902,302]
["æľĪ","åħī","èĲ½","åľ¨","çªĹ","è¾¹","ãĢĤ"]

mixed
"Open 窗户, please."
8/16/20
[82,3559,256,4905,690,47,1765,49]
["O","pen","Ġ","çªĹ","æĪ·",",","Ġplease","."]

tamil
"வணக்கம்!"
22/8/22
[192,142,149,192,142,132,192,142,279,192,143,271,192,142,279,192,142,142,192,143,271,36]
["à","®","µ","à","®","£","à","®","ķ","à","¯","į","à","®","ķ","à","®","®","à","¯","į","!"]

code
"def inc(x):\n    return x + 1"
11/28/28
[2092,353,102,43,123,1647,725,1398,1390,754,482]
["def","Ġin","c","(","x","):","ĊĠĠĠ","Ġreturn","Ġx","Ġ+","Ġ1"]

math
"3.14 * 2 = 6.28; √9 = 3"
16/23/25
[54,49,3095,1741,546,450,1322,49,5966,62,4888,266,284,60,450,707]
["3",".","14","Ġ*","Ġ2","Ġ=","Ġ6",".","28",";","Ġâ","Ī","ļ","9","Ġ=","Ġ3"]

punctuation
"Wait… “yes?!”"
12/13/19
[90,100,338,462,135,256,683,124,329,66,36,684]
["W","a","it","âĢ","¦","Ġ","âĢľ","y","es","?","!","âĢĿ"]

emoji
"🙂👩\u200d🔬"
11/4/15
[4544,283,260,4544,275,138,462,271,4544,278,141]
["ðŁ","Ļ","Ĥ","ðŁ","ĳ","©","âĢ","į","ðŁ","Ķ","¬"]

spaces
"  a   b  "
5/9/9
[256,299,332,363,332]
["Ġ","Ġa","ĠĠ","Ġb","ĠĠ"]

newline-tab
"x\r\n\ty\n"
6/6/6
[123,237,234,233,124,234]
["x","č","Ċ","ĉ","y","Ċ"]

empty
""
0/0/0
[]
[]

rare-and-combining
"𠮷 e\u0301 é"
9/6/11
[208,290,142,151,413,172,259,256,3006]
["ð","ł","®","·","Ġe","Ì","ģ","Ġ","Ã©"]

literal-markers
"<|endoftext|><|im_start|><think><|im_end|>"
4/42/42
[0,1,25,2]
["<|endoftext|>","<|im_start|>","<think>","<|im_end|>"]
```

The sample preserves CRLF, tabs, leading and trailing spaces, repeated spaces, and the distinct composed and decomposed spellings of `é`. Python's character count here uses code points, so a user-perceived emoji or letter can contribute several to that count. UTF-8 code points can also span several tokens. Encoding `🙂` alone yielded `[4544, 283, 260]`. The full sequence decoded to the emoji, while decoding each of those IDs alone yielded `�` three times. Full-sequence decoding or a byte-aware streaming buffer preserves the original boundaries. With `skip_special_tokens=True`, the literal-marker case decoded to `<think>` as expected. These examples establish behavior for the chosen strings and do not measure model capability or typical tokenization efficiency for any language.

## 3. Chat-template experiments

The Jinja template serializes role/content records into plain text before tokenization. It uses `<|im_start|>` plus the role and a line feed as an opening, and `<|im_end|>\n` to end a completed message. An assistant response includes a reasoning block, using explicit `reasoning_content` when supplied. The template can also parse inline thinking markup in assistant content. Generation requests end with an open assistant turn. The default generation prompt includes an empty closed thinking block. `open_thinking=True` leaves the thinking block open.

All eight runtime cases produced the same IDs with `apply_chat_template(tokenize=True)` and with `tokenize=False` followed by `encode(..., add_special_tokens=False)`. All eight rendered strings also survived a full decode with special tokens retained. The actual strings and IDs for the seven shorter cases follow. Each quoted string preserves the exact newline layout.

```text
user (9 tokens)
"<|im_start|>user\nPing?<|im_end|>\n"
[1,832,311,234,83,350,66,2,234]

system-user (21 tokens)
"<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nPing?<|im_end|>\n"
[1,118,4849,234,69,104,363,809,3225,49,2,234,1,832,311,234,83,350,66,2,234]

reply (25 tokens)
"<|im_start|>user\nPing?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nPong.<|im_end|>\n"
[1,832,311,234,83,350,66,2,234,1,1388,570,811,234,25,234,234,26,234,234,83,1377,49,2,234]

multi-turn (47 tokens)
"<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nPing?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nPong.<|im_end|>\n<|im_start|>user\nAgain?<|im_end|>\n"
[1,118,4849,234,69,104,363,809,3225,49,2,234,1,832,311,234,83,350,66,2,234,1,1388,570,811,234,25,234,234,26,234,234,83,1377,49,2,234,1,832,311,234,68,106,740,66,2,234]

generation-default (20 tokens)
"<|im_start|>user\nPing?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
[1,832,311,234,83,350,66,2,234,1,1388,570,811,234,25,234,234,26,234,234]

generation-thinking (16 tokens)
"<|im_start|>user\nPing?<|im_end|>\n<|im_start|>assistant\n<think>\n"
[1,832,311,234,83,350,66,2,234,1,1388,570,811,234,25,234]

reasoning-content (31 tokens)
"<|im_start|>user\nPing?<|im_end|>\n<|im_start|>assistant\n<think>\nEcho the cue.\n</think>\n\nPong.<|im_end|>\n"
[1,832,311,234,83,350,66,2,234,1,1388,570,811,234,25,234,72,4165,309,317,922,49,234,26,234,234,83,1377,49,2,234]
```

The tool case rendered a system instruction with the provided function schema, an assistant call, and a tool response framed as a user turn. It used 241 tokens. The inspector reports the complete ID array. The rendered text below ends with a newline after the final marker.

```text
<|im_start|>system
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "lookup_color", "description": "Return a color.", "parameters": {"type": "object", "properties": {}}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
Ping?<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
{"name": "lookup_color", "arguments": {}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
blue
</tool_response><|im_end|>
```

The following standalone marker encodings make the boundaries visible. The opening and closing message markers are individual special tokens, but a complete role prefix contains multiple IDs. Thinking and tool-call delimiters are single ordinary added tokens. The schema wrapper `<tools>` and its closing tag split into multiple tokens.

```text
"<|im_start|>system\n"  [1,118,4849,234]
"<|im_start|>user\n"  [1,832,311,234]
"<|im_start|>assistant\n"  [1,1388,570,811,234]
"<|im_end|>\n"  [2,234]
"<think>"  [25]
"</think>"  [26]
"<tools>"  [63,2263,4605,65]
"</tools>"  [4573,2263,4605,65]
"<tool_call>"  [21]
"</tool_call>"  [22]
"<tool_response>"  [23]
"</tool_response>"  [24]
```

## 4. Reproduction and validation

From the repository root, run the approved venv directly. The inspector sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before importing Transformers and passes `local_files_only=True`. Output is JSON lines on stdout, with no result artifact required.

```powershell
& .\lab\env\windows-cpu\.venv\Scripts\python.exe -X utf8 -B -m lab.inspect_tokenizer
& .\lab\env\windows-cpu\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests/lab -p test_tokenizer.py -v
```

The inspector completed 13 raw text cases and eight chat cases. **11 unittest tests passed**. Assertions cover the canonical M0 asset digests, concrete vocabulary IDs and bounds, added-token filtering, a merge in the pinned table, repeated encoding, tested Unicode round trips, independent expected Jinja strings, and padding/truncation. Chat API parity checks compare the two call paths and are backed by explicit expected strings for the role, reasoning, generation and tool cases.

### Source and artifact verification

| Asset | Canonical upstream SHA-256 (LF) | Observed Windows worktree SHA-256 (CRLF) |
| --- | --- | --- |
| `model/tokenizer.json` | `71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668` | `8bf5868abfc7ea919186b57e2b411adefe3b0922b53052c5839937e166b9d395` |
| `model/tokenizer_config.json` | `d7cd6a60c9f191c4f9ffec69b2eb289ad2f960366724f328b681ae1e46e4c110` | `e42b762555734279158ca292431c831fa387c48c35d9b1b205f4fc6c83b79d34` |

The decoded template field's UTF-8 SHA-256 matched M0 at `97c6a9ef3f8d35044f435bb7773f1af160a7328ab6e8d2e9d67702941320a711`. The accepted Lab lock still hashes to `3a7aee1241806dd58931e999a44776422df71d0d81630ca8c36a2002f1b3f1f7`. Scoped Git comparisons against the upstream baseline and M1.1 verified the upstream model, tokenizer, trainer and loader files. The environment configuration and lock matched M1.1. Git ignore and status checks confirmed the proposed changes are trackable and generated runtime and cache directories remain ignored.

**Inspected files**  
`AGENTS.md`, `docs/PROJECT_PLAN.md`, `docs/M0_AUDIT.md`, `docs/M1_1_ENVIRONMENT.md`, `docs/README.md`, the setup and tokenizer sections of upstream `README_en.md`, `model/tokenizer.json`, `model/tokenizer_config.json`, `trainer/train_tokenizer.py`, `dataset/lm_dataset.py`, and `trainer/trainer_utils.py`. The accepted `lab/env/windows-cpu/uv.lock` was fingerprinted and checked against Git.

**Changed files**  
Added `lab/inspect_tokenizer.py`, `tests/lab/test_tokenizer.py`, and this handover. Updated `docs/PROJECT_PLAN.md` and `docs/README.md`. Git remains on `master` at the M1.1 commit. The two progress files are modified and the three new files are untracked. The index is unchanged.

## 5. Owner learning review

### Questions

1. Why can a token ID correspond to less than one Unicode character?
2. What is the difference between the vocabulary and the ranked merge table?
3. How can the tokenizer have 36 added tokens and still report a total length of 6,400?
4. Why does plain encoding with automatic special tokens enabled produce no extra BOS or EOS, while a rendered chat contains both?
5. What is the difference between the completed assistant turn, the default generation prompt, and the open-thinking prompt?

### Answers

1. Byte-level BPE operates on byte symbols. A single Unicode code point can contain several UTF-8 bytes, and some of its bytes can end up in different tokens.
2. The vocabulary assigns IDs to final token pieces. The ranked merge table tells BPE which adjacent pieces may combine and in what priority order.
3. The 36 entries are already present in the base vocabulary. The added-token registry tells the tokenizer how to match them and which of them to treat as special.
4. The tokenizer has no automatic wrapping processor. The Jinja template explicitly inserts the message marker strings, which the tokenizer recognizes when encoding the resulting text.
5. A completed turn contains its response and closing message marker. The default generation prompt opens the assistant turn and supplies a closed empty thinking block. The open-thinking prompt stops after the opening thinking delimiter and newline.

## 6. Handover boundary

Dataset-level schema and representative corpus token counts remain for an approved data milestone. SFT label-mask correctness, model context behavior and model runtime are outside this evidence. The next owner decisions are to complete the learning review and explicitly approve M1.3. No model was instantiated, no forward or backward pass ran, and no dependencies, assets, corpora or checkpoints were downloaded. M1.3 was not started.

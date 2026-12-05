"""Trace a short, local CPU forward pass through the random MiniMind baseline."""

import hashlib
import json
from contextlib import ExitStack
from time import perf_counter

import torch

from lab.inspect_model import SEED, build_model
from lab.inspect_tokenizer import TEXT_CASES, load_tokenizer


EXPECTED_IDS = [85, 740, 297, 1175, 118, 309, 492, 111, 1388, 49]
SHAPE_CASES = ((1, 1), (1, 4), (1, 10), (2, 4))
BLOCK_MODULES = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.q_norm", "self_attn.k_norm", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def parameter_fingerprints(model):
    return {
        name: hashlib.sha256(parameter.detach().numpy()).hexdigest()
        for name, parameter in model.named_parameters()
    }


@torch.inference_mode()
def run_forward(model, input_ids):
    return model(input_ids=input_ids, use_cache=False)


def trace_forward(model, input_ids):
    shapes = {}

    def record(name):
        def hook(_module, _inputs, output):
            # MiniMindBlock returns (hidden_states, present_key_value).
            tensor = output[0] if isinstance(output, tuple) else output
            shapes[name] = list(tensor.shape)

        return hook

    names = ["model.embed_tokens", "model.norm", "lm_head"]
    for index in range(len(model.model.layers)):
        prefix = f"model.layers.{index}"
        names.append(prefix)
        names.extend(f"{prefix}.{suffix}" for suffix in BLOCK_MODULES)

    with ExitStack() as hooks:
        for name in names:
            handle = model.get_submodule(name).register_forward_hook(record(name))
            hooks.callback(handle.remove)
        start = perf_counter()
        output = run_forward(model, input_ids)
        seconds = perf_counter() - start
    return output, shapes, seconds


def synthetic_ids(batch, length):
    return torch.arange(10, 10 + batch * length, dtype=torch.long, device="cpu").reshape(batch, length)


def output_details(output):
    return {
        "logits_shape": list(output.logits.shape),
        "hidden_shape": list(output.hidden_states.shape),
        "logits_finite": torch.isfinite(output.logits).all().item(),
        "hidden_finite": torch.isfinite(output.hidden_states).all().item(),
    }


def main():
    model = build_model(seed=SEED).eval()
    tokenizer = load_tokenizer()
    text = TEXT_CASES["english"]
    ids = tokenizer.encode(text, add_special_tokens=False)
    if ids != EXPECTED_IDS:
        raise ValueError(f"Input IDs differ from M1.2: {ids}")
    input_ids = torch.tensor([ids], dtype=torch.long, device="cpu")
    before = parameter_fingerprints(model)
    first, shapes, seconds = trace_forward(model, input_ids)

    repeated = run_forward(model, input_ids)
    exact = torch.equal(first.logits, repeated.logits)
    max_error = (first.logits - repeated.logits).abs().max().item()
    cases = []
    for batch, length in SHAPE_CASES:
        synthetic = synthetic_ids(batch, length)
        cases.append({"input_shape": list(synthetic.shape), **output_details(run_forward(model, synthetic))})
    after = parameter_fingerprints(model)

    last_logits = first.logits[0, -1]
    probabilities = last_logits.softmax(dim=-1)
    values, top_ids = last_logits.topk(5)
    top_ids = top_ids.tolist()
    report = {
        "seed": SEED,
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "text": text,
        "input_ids": input_ids.tolist(),
        "input_shape": list(input_ids.shape),
        "input_dtype": str(input_ids.dtype),
        "output_type": type(first).__name__,
        "output_keys": list(first.keys()),
        "loss_is_none": first.loss is None,
        "no_cache_slot_count": len(first.past_key_values),
        "all_cache_slots_none": all(item is None for item in first.past_key_values),
        "aux_loss": first.aux_loss.item(),
        "logits_dtype": str(first.logits.dtype),
        "logits_device": str(first.logits.device),
        "logits_requires_grad": first.logits.requires_grad,
        "first_forward_seconds_with_hooks": seconds,
        **output_details(first),
        "hook_shapes": shapes,
        "last_position": {
            "shape": list(last_logits.shape),
            "probability_sum": probabilities.sum().item(),
            "probabilities_finite": torch.isfinite(probabilities).all().item(),
            "top_five": [
                {"id": token_id, "token": tokenizer.convert_ids_to_tokens(token_id),
                 "logit": logit, "probability": probabilities[token_id].item()}
                for token_id, logit in zip(top_ids, values.tolist())
            ],
        },
        "synthetic_cases": cases,
        "repeat_exact": exact,
        "repeat_max_abs_logit_difference": max_error,
        "fingerprinted_parameter_tensors": len(before),
        "fingerprinted_parameter_elements": sum(p.numel() for p in model.parameters()),
        "parameter_fingerprints_match": before == after,
        "parameters_with_gradients": sum(p.grad is not None for p in model.parameters()),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

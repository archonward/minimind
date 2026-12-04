"""Inspect the native, randomly initialized dense baseline on CPU."""

import ctypes
import hashlib
import json
import os
import platform
from importlib.metadata import version
from time import perf_counter

import torch


BASELINE_ARGS = {"hidden_size": 768, "num_hidden_layers": 8, "use_moe": False}
SEED = 42
CONFIG_FIELDS = (
    "model_type", "vocab_size", "hidden_size", "num_hidden_layers", "use_moe",
    "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
    "hidden_act", "rms_norm_eps", "dropout", "max_position_embeddings", "rope_theta",
    "inference_rope_scaling", "rope_scaling", "flash_attn", "tie_word_embeddings",
    "bos_token_id", "eos_token_id",
)
BLOCK_COMPONENTS = {
    "query_projection": ("self_attn.q_proj.weight",),
    "key_projection": ("self_attn.k_proj.weight",),
    "value_projection": ("self_attn.v_proj.weight",),
    "attention_output_projection": ("self_attn.o_proj.weight",),
    "attention_norm": ("self_attn.q_norm.weight", "self_attn.k_norm.weight"),
    "gate_projection": ("mlp.gate_proj.weight",),
    "up_projection": ("mlp.up_proj.weight",),
    "down_projection": ("mlp.down_proj.weight",),
    "block_norm": ("input_layernorm.weight", "post_attention_layernorm.weight"),
}
SAMPLES = (
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.layers.0.self_attn.q_norm.weight",
    "model.layers.0.input_layernorm.weight",
    "model.norm.weight",
    "model.freqs_cos",
    "model.freqs_sin",
)


def model_classes():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    return MiniMindConfig, MiniMindForCausalLM


def build_model(seed=SEED):
    config_class, model_class = model_classes()
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return model_class(config_class(**BASELINE_ARGS))


def sample_tensors(model):
    tensors = dict(model.named_parameters())
    tensors.update(model.named_buffers())
    return {name: tensors[name].detach() for name in SAMPLES}


def fingerprints(model):
    return {
        name: hashlib.sha256(tensor.numpy()).hexdigest()
        for name, tensor in sample_tensors(model).items()
    }


def tensor_details(tensor):
    tensor = tensor.detach()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "elements": tensor.numel(),
        "bytes": tensor.numel() * tensor.element_size(),
    }


def parameter_breakdown(model):
    embed = model.model.embed_tokens.weight
    head = model.lm_head.weight
    components = [
        {"component": "token_embedding", **tensor_details(embed), "unique_elements": embed.numel()}
    ]
    blocks = [dict(block.named_parameters()) for block in model.model.layers]
    for name, paths in BLOCK_COMPONENTS.items():
        per_block = [sum(block[path].numel() for path in paths) for block in blocks]
        components.append({
            "component": name,
            "shapes": [list(blocks[0][path].shape) for path in paths],
            "elements_per_block": per_block,
            "unique_elements": sum(per_block),
        })
    components.extend([
        {"component": "final_norm", **tensor_details(model.model.norm.weight),
         "unique_elements": model.model.norm.weight.numel()},
        {"component": "output_projection", **tensor_details(head),
         "unique_elements": 0 if head is embed else head.numel()},
    ])
    return components


def windows_working_set():
    """Return OS-reported current and lifetime peak process working set."""
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("page_faults", wintypes.DWORD),
            *[(field, ctypes.c_size_t) for field in (
                "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )],
        ]

    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = wintypes.HANDLE
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    read.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.size = ctypes.sizeof(counters)
    if not read(handle(), ctypes.byref(counters), counters.size):
        return None
    return {"current": counters.working_set, "process_peak": counters.peak_working_set}


def inspect(model):
    named_parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    state = model.state_dict()
    embed_name, head_name = "model.embed_tokens.weight", "lm_head.weight"
    embed, head = model.model.embed_tokens.weight, model.lm_head.weight
    samples = {}
    for name, tensor in sample_tensors(model).items():
        std, mean = torch.std_mean(tensor, correction=0)
        samples[name] = {
            **tensor_details(tensor), "mean": mean.item(), "std": std.item(),
            "min": tensor.min().item(), "max": tensor.max().item(),
            "finite": torch.isfinite(tensor).all().item(),
        }
    parameters = list(named_parameters.values())
    elements = sum(p.numel() for p in parameters)
    trainable = sum(p.numel() for p in parameters if p.requires_grad)
    return {
        "config": {key: getattr(model.config, key) for key in CONFIG_FIELDS},
        "classes": [type(model).__name__, type(model.model).__name__],
        "blocks": len(model.model.layers),
        "dense_mlp_classes": sorted({type(layer.mlp).__name__ for layer in model.model.layers}),
        "moe_modules": sum(type(module).__name__ == "MOEFeedForward" for module in model.modules()),
        "parameters": {"tensors": len(parameters), "unique": elements, "trainable": trainable,
                       "non_trainable": elements - trainable,
                       "devices": sorted({str(p.device) for p in parameters}),
                       "bytes": sum(p.numel() * p.element_size() for p in parameters)},
        "block_elements": [sum(p.numel() for p in block.parameters()) for block in model.model.layers],
        "components": parameter_breakdown(model),
        "buffers": {"count": len(buffers), "bytes": sum(b.numel() * b.element_size() for b in buffers.values()),
                    "tensors": {name: {**tensor_details(buf), "in_state_dict": name in state}
                                for name, buf in buffers.items()}},
        "raw_weight_bytes": {"fp32": elements * 4, "fp16": elements * 2, "int8": elements},
        "weight_tying": {
            "same_parameter_object": embed is head,
            "same_storage": embed.untyped_storage().data_ptr() == head.untyped_storage().data_ptr(),
            "embedding_shape": list(embed.shape), "output_shape": list(head.shape),
            "unique_names": [name for name, param in named_parameters.items() if param is embed],
            "state_dict_names": [name for name in (embed_name, head_name) if name in state],
            "state_dict_shared_storage": state[embed_name].data_ptr() == state[head_name].data_ptr(),
        },
        "samples": samples,
    }


def main():
    model_classes()  # Exclude imports from constructor timing.
    before = windows_working_set()
    start = perf_counter()
    model = build_model()
    seconds = perf_counter() - start
    after = windows_working_set()
    report = inspect(model)
    first = fingerprints(model)
    del model

    repeated = fingerprints(build_model(SEED))
    different = fingerprints(build_model(SEED + 1))
    report.update(
        runtime={"python": platform.python_version(), "torch": torch.__version__,
                 "transformers": version("transformers"), "torch_threads": torch.get_num_threads()},
        construction_seconds=seconds,
        windows_working_set_bytes={"before": before, "after": after},
        reproducibility={
            "seed": SEED, "comparison_seed": SEED + 1, "fingerprints": first,
            "same_seed_all_match": first == repeated,
            "different_seed_changed": [name for name in first if first[name] != different[name]],
            "different_seed_unchanged": [name for name in first if first[name] == different[name]],
        },
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

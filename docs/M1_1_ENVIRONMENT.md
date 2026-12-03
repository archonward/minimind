# M1.1 Windows CPU environment handover

**Date** 3 December 2026 (Singapore)  
**Scope** Setup of an isolated Windows x64 CPU environment, dependency verification, and import smoke checks. The owner approved the specified CPython and wheel downloads. M1.2 requires separate approval.

## Starting point and decisions

The session began on `master` with a clean worktree at accepted M0 commit `8a8e9ec1077c3e7a65dd68c1cdd8b8df48193487`. Its parent, `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`, is the source baseline. Both commits were used for the final source comparison.

The Windows 11 x64 host had 31.71 GiB RAM (11.47 GiB available) and 394.42 GiB free on the workspace volume at inspection time. PATH Python was CPython 3.13.3 under `%LOCALAPPDATA%\Programs\Python\Python313`, with Torch 2.12.1+cpu and CUDA unavailable. The uv-managed Python inventory also showed CPython 3.11.17 and a second discovery path for the same version under `%APPDATA%\uv\python`. There was no local 3.10 interpreter, active virtual environment, or MiniMind checkout venv. These existing environments were left in place.

CPython 3.10.22 preserves the upstream 3.10 line and uses the approved newer patch from the installed uv 0.13.1 catalog. The upstream NumPy 1.26.4 pin has a Windows x64 wheel for CPython 3.10. PyTorch, Transformers, Tokenizers and Jinja2 cover the model and bundled tokenizer paths. NumPy, Datasets and PyArrow support the shared trainer and loader paths. Optional reporting, serving, visualization, RL and other upstream extras are outside this lock. The pinned model paths were inspected in `model/model_minimind.py`, `dataset/lm_dataset.py`, `trainer/train_pretrain.py`, `trainer/train_full_sft.py`, and `trainer/trainer_utils.py`, alongside the upstream English README and requirements and the Lab plan and handover.

The Lab project in [lab/env/windows-cpu](../lab/env/windows-cpu/pyproject.toml) uses the official CPU index only for Torch and PyPI for all other packages. Its resolution and required environments are Windows AMD64. No approved direct pin changed. The lock has SHA-256 `3a7aee1241806dd58931e999a44776422df71d0d81630ca8c36a2002f1b3f1f7` as written in this checkout. Use a separately resolved Linux/CUDA environment once the cluster Python, driver and runtime are authorized and known. [NumPy release files](https://pypi.org/project/numpy/1.26.4/#files) · [PyTorch CPU index](https://download.pytorch.org/whl/cpu/torch/) · [uv PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/)

## Installation and recreation

Run these PowerShell commands from the repository root using uv **0.13.1**. The first setup ran `uv lock` once to create the retained lock. A recreation from the retained files uses the same commands and skips that one-time resolution step. The network is needed for a cold runtime/package cache. After the managed runtime is installed, `UV_PYTHON_DOWNLOADS=never` blocks any additional implicit interpreter downloads in that shell.

```powershell
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.lab-local\python'
$env:UV_CACHE_DIR = Join-Path $PWD '.lab-local\uv-cache'
$minimindTemp = Join-Path $PWD '.lab-local\tmp'
New-Item -ItemType Directory -Force -Path $minimindTemp | Out-Null
$env:TEMP = $minimindTemp
$env:TMP = $minimindTemp

uv python install 3.10.22 --no-bin --no-registry
$env:UV_PYTHON_DOWNLOADS = 'never'

# One-time lock creation, already performed for this revision.
uv lock --project lab/env/windows-cpu --python 3.10.22 --no-build

uv sync --project lab/env/windows-cpu --python 3.10.22 --locked --no-build
# Additional offline verification after the first successful sync.
uv sync --project lab/env/windows-cpu --python 3.10.22 --locked --offline --no-build
uv pip check --python lab/env/windows-cpu/.venv/Scripts/python.exe
```

The environment interpreter is `lab/env/windows-cpu/.venv/Scripts/python.exe`. The managed base interpreter is `.lab-local/python/cpython-3.10.22-windows-x86_64-none/python.exe`. The uv cache and temporary files are under `.lab-local/uv-cache/` and `.lab-local/tmp/`. The import checks set `HF_HOME` to `.lab-local/hf-cache`. The managed Python command disables executable shims and registry entries. No global interpreter, package installation, or PATH was changed.

uv reported a 21.0 MiB runtime archive. It reported 190.3 MiB for the nine wheels whose individual sizes appeared in its download progress, including 117.2 MiB for Torch. That subtotal excludes smaller wheels, metadata, and any retries. After installation, recursive file lengths were 731.5 MiB for the venv, 114.1 MiB for the base runtime, and 748.4 MiB for the uv cache. The temporary directory was empty. These are logical sizes. The venv and cache may share hardlinked files.

The default sandbox could locate but could not execute the WinGet `uv.exe`. The scoped approved execution mode allowed the version check, install, and consistency checks. During the first sync, Windows returned access-denied errors on a temporary uv cache directory rename. uv retried and completed successfully. The exact process or condition holding the path was unverified. The subsequent locked offline sync was clean. No import errors or package changes were needed.

## Resolved packages

The lock contains one virtual Lab project record and **44 installed distributions**. All installed versions matched the registry entries in [uv.lock](../lab/env/windows-cpu/uv.lock), and those entries recorded wheel SHA-256 hashes. Bold names are the seven direct dependencies.

| Distribution | Version | Distribution | Version |
| --- | --- | --- | --- |
| aiohappyeyeballs | 2.7.1 | **numpy** | 1.26.4 |
| aiohttp | 3.14.5 | packaging | 26.4 |
| aiosignal | 1.4.0 | pandas | 2.3.3 |
| async-timeout | 5.0.1 | propcache | 0.5.4 |
| attrs | 26.1.0 | **pyarrow** | 20.0.0 |
| certifi | 2026.11.20 | python-dateutil | 3.0.0 |
| charset-normalizer | 3.5.3 | pytz | 2026.6 |
| colorama | 0.4.6 | pyyaml | 6.0.4 |
| **datasets** | 3.6.0 | regex | 2026.9.29 |
| dill | 0.3.8 | requests | 2.34.2 |
| filelock | 4.1.0 | safetensors | 0.8.0 |
| frozenlist | 1.8.0 | setuptools | 81.0.0 |
| fsspec | 2025.3.0 | six | 1.17.0 |
| huggingface-hub | 0.36.2 | sympy | 1.14.0 |
| idna | 3.20 | **tokenizers** | 0.22.2 |
| **jinja2** | 3.1.2 | **torch** | 2.12.1+cpu |
| markupsafe | 3.0.4 | tqdm | 4.70.1 |
| mpmath | 1.3.0 | **transformers** | 4.57.6 |
| multidict | 7.1.0 | typing-extensions | 4.16.0 |
| multiprocess | 0.70.16 | tzdata | 2026.6 |
| networkx | 3.4.2 | urllib3 | 2.8.0 |
| xxhash | 4.1.0 | yarl | 1.25.1 |

## Runtime validation

From the repository root, the approved checks used the venv executable directly. Offline flags were set in the validation shell, and each upstream module import ran in a fresh process. Both trainer modules guard their executable training paths under `if __name__ == "__main__"`. Import-time settings such as the trainer warning filter and dataset tokenizer-parallelism environment variable remained within the check processes.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:HF_HOME = Join-Path $PWD '.lab-local\hf-cache'
$minimindPython = '.\lab\env\windows-cpu\.venv\Scripts\python.exe'
@'
import importlib
import importlib.metadata
import sys

print("Python", sys.version.split()[0], sys.executable, flush=True)
assert sys.version_info[:3] == (3, 10, 22)
assert sys.prefix != sys.base_prefix

expected = {
    "datasets": "3.6.0", "pyarrow": "20.0.0", "numpy": "1.26.4",
    "torch": "2.12.1+cpu", "transformers": "4.57.6",
    "tokenizers": "0.22.2", "jinja2": "3.1.2",
}
for name, version in expected.items():
    importlib.import_module(name)
    installed = importlib.metadata.version(name)
    assert installed == version, (name, installed)
    print(name, installed, flush=True)

import torch
print("torch.version.cuda", torch.version.cuda)
print("torch.backends.cuda.is_built()", torch.backends.cuda.is_built())
print("torch.cuda.is_available()", torch.cuda.is_available())
assert torch.version.cuda is None and not torch.backends.cuda.is_built()
assert not torch.cuda.is_available()
a = torch.tensor([[1, 2], [3, 4]], device="cpu")
b = torch.tensor([[5, 6], [7, 8]], device="cpu")
c = a @ b
print("CPU matmul", c.device, c.tolist())
assert c.device.type == "cpu" and c.tolist() == [[19, 22], [43, 50]]
'@ | & $minimindPython -B -
if ($LASTEXITCODE) { throw "CPU validation failed ($LASTEXITCODE)" }
foreach ($minimindModule in @('model.model_minimind','dataset.lm_dataset','trainer.trainer_utils','trainer.train_pretrain','trainer.train_full_sft')) {
    & $minimindPython -B -c 'import importlib,sys; name=sys.argv[1]; mod=importlib.import_module(name); print(name, mod.__file__)' $minimindModule
    if ($LASTEXITCODE) { throw "Import failed for $minimindModule ($LASTEXITCODE)" }
}
```

Observed output for the interpreter, package imports, and tensor checks:

```text
Python 3.10.22 C:\Users\arthu_\Downloads\minimind\lab\env\windows-cpu\.venv\Scripts\python.exe
datasets 3.6.0
pyarrow 20.0.0
numpy 1.26.4
torch 2.12.1+cpu
transformers 4.57.6
tokenizers 0.22.2
jinja2 3.1.2
torch.version.cuda None
torch.backends.cuda.is_built() False
torch.cuda.is_available() False
CPU matmul cpu [[19, 22], [43, 50]]
```

All five upstream imports resolved to these checkout paths, shown relative to the repository root:

```text
model.model_minimind      model/model_minimind.py
dataset.lm_dataset        dataset/lm_dataset.py
trainer.trainer_utils     trainer/trainer_utils.py
trainer.train_pretrain    trainer/train_pretrain.py
trainer.train_full_sft    trainer/train_full_sft.py
```

The initial locked sync installed 44 packages into a new venv. The second, offline locked sync reported `Resolved 45 packages` and `Checked 44 packages` with no changes. `uv pip check` reported `All installed packages are compatible`.

## Git exclusions and source integrity

`git check-ignore -v --no-index` matched all representative generated paths:

| Check | Verified paths |
| --- | --- |
| venv, runtime and local caches | `.venv/Scripts/python.exe`, `lab/env/windows-cpu/.venv/Scripts/python.exe`, and probes under `.lab-local/python/`, `.lab-local/uv-cache/` and `.lab-local/tmp/` |
| dataset, logs and checkpoints | `dataset/pretrain_t2t_mini.jsonl`, `dataset/sft_t2t_mini.jsonl`, `logs/train.log`, and `checkpoints/pretrain_768_resume.pth` |
| model weights | `.pth`, `.pt`, `.safetensors`, `.bin`, and `.gguf` probes under `model/`, plus `out/pretrain_768.pth` |
| upstream exclusions | The original `__pycache__/`, `*.pyc`, `.DS_Store`, `out`, `website/`, and `docs-minimind/` rules were retained. |

The inverse `git check-ignore -v --no-index` check returned exit 1 with no matches for `model/tokenizer.json`, `model/tokenizer_config.json`, `dataset/lm_dataset.py`, the three Lab dependency files, this handover, and a prospective `tests/lab/test_shapes.py`. `git ls-files` confirmed both tokenizer files remain tracked. Git status showed the config and docs as eligible for tracking and kept the actual runtime and venv out of untracked results.

`git diff --exit-code <sha> -- model dataset trainer scripts README_en.md requirements.txt LICENSE eval_llm.py` passed with each of the upstream and M0 SHAs. `git diff --cached --exit-code` confirmed that the index was unchanged.

## Changes and remaining work

- Added `lab/env/windows-cpu/pyproject.toml`, `lab/env/windows-cpu/.python-version`, `lab/env/windows-cpu/uv.lock` and `docs/M1_1_ENVIRONMENT.md`.
- Updated `.gitignore`, `docs/PROJECT_PLAN.md` and `docs/README.md`.
- Created the ignored project venv and local runtime/cache directories. No datasets, weights or checkpoints were acquired or generated. Nothing was staged, committed, or pushed.

M1.1 verifies installation, dependency consistency, imports, and a basic CPU operation. Model instantiation, tokenizer behavior, forward and backward checks, training, inference, and Linux/CUDA compatibility remain untested. The broader M1 remains open. No M1.2 work was started.

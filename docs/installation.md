# Installation

SLE Trajectory Reasoning supports Python 3.10 through 3.12. Use a virtual
environment so the optional ML and RAG stacks do not conflict with system
packages.

## Core And CLI Demo

The editable install is the recommended development setup. It installs the
core dependencies and three commands while keeping code and resources linked to
the checkout.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .

sle-trajectory-demo --no-llm
```

If PowerShell activation is restricted, call the environment directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\sle-trajectory-demo.exe --no-llm
```

### macOS Or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .

sle-trajectory-demo --no-llm
```

## Optional Features

Install only the capability needed for the task:

| Capability | Editable install | Requirements-file equivalent |
|---|---|---|
| Core engine and CLI Demo | `python -m pip install -e .` | `python -m pip install -r requirements.txt` |
| Streamlit Demo | `python -m pip install -e ".[demo]"` | `python -m pip install -r requirements-demo.txt` |
| ML training and evaluation | `python -m pip install -e ".[ml]"` | `python -m pip install -r requirements-ml.txt` |
| Local RAG | `python -m pip install -e ".[rag]"` | `python -m pip install -r requirements-rag.txt` |

For more than one extra, combine names:

```powershell
python -m pip install -e ".[demo,ml]"
```

The ML requirements intentionally pin compiled numerical packages to the
versions used for the checked-in engineering baselines. The core dependencies
use compatible version ranges.

## Verify The Environment

```powershell
python -m unittest discover -s tests -v
sle-trajectory-demo --no-llm --out-dir build/e2e/quickstart
sle-trajectory-batch --no-llm --strict
```

All generated outputs are written below `build/`, which is ignored by Git.

## LLM Configuration

The offline Demo is deterministic and requires no API credentials. Live report
rendering uses an OpenAI-compatible endpoint:

```powershell
$env:LLM_BASE_URL = "http://localhost:8000/v1"
$env:LLM_MODEL_NAME = "local-model"
$env:LLM_API_KEY = "EMPTY"
sle-trajectory-demo
```

On macOS or Linux, use `export NAME=value` instead of `$env:NAME = value`.
Never commit API keys, patient data, downloaded datasets, model artifacts, or
licensed guideline text.

## Common Problems

- Run commands from the repository root; examples, profiles, and output paths
  are resolved from the checkout.
- If `sle-trajectory-demo` is not found, reactivate the virtual environment or
  run `python scripts/run_sle_e2e_demo.py --no-llm`.
- If an ML wheel is unavailable for a newer Python release, use Python 3.12,
  which is the environment used for the repository verification workflow.
- A missing local model is not a core-install failure. Model routing remains
  visible, and the deterministic backbone still runs.

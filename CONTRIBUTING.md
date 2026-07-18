# Contributing

Thank you for improving SLE Trajectory Reasoning. This is research software in
a safety-sensitive domain, so changes should remain testable, auditable, and
explicit about evidence limitations.

## Development Setup

Use Python 3.10 through 3.12 in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[demo]"
```

See [docs/installation.md](docs/installation.md) for macOS/Linux commands and
the ML or RAG extras.

## Before Opening A Pull Request

Run the offline verification suite from the repository root:

```powershell
python -m unittest discover -s tests -v
python scripts/check_text_encoding.py --root .
sle-trajectory-demo --no-llm --out-dir build/contributing/e2e
sle-trajectory-batch --no-llm --strict --out-dir build/contributing/batch
```

Pull requests should:

- explain the user-visible or contract-level behavior change
- include focused tests for rules, adapters, routing, or guardrails that change
- preserve intermediate audit artifacts and deterministic offline behavior
- state the population, provenance, and limitations of new data/model claims
- update schemas, examples, and documentation when a contract changes
- avoid unrelated generated files or formatting churn

## Safety And Data Rules

Never commit protected health information, patient identifiers, API keys,
private datasets, model weights, RAG indexes, or guideline text without explicit
redistribution rights. Synthetic fixtures must be clearly labeled and must not
be derived from an identifiable patient.

Changes must not turn model output into a final diagnosis or prescriptive
treatment advice. Keep infection uncertainty, missing evidence, model version,
population boundaries, and review gates visible in structured output.

## Licensing

By submitting a contribution, you agree that it may be distributed under the
repository's [Apache License 2.0](LICENSE).

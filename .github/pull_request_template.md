## Summary

Describe the problem and the behavior or contract changed by this pull request.

## Verification

- [ ] `python -m unittest discover -s tests -v`
- [ ] `python scripts/check_text_encoding.py --root .`
- [ ] `sle-trajectory-demo --no-llm`
- [ ] `sle-trajectory-batch --no-llm --strict`

## Safety And Data Checklist

- [ ] No PHI, patient identifiers, secrets, private data, large artifacts, or restricted guideline text are included.
- [ ] New model/data claims identify provenance, population, metrics, and limitations.
- [ ] Report changes preserve diagnostic uncertainty and avoid prescriptive treatment or dosing.
- [ ] Schema, example, and documentation changes are included when contracts change.

## Generated Artifacts

Summarize relevant audit output or explain why the Demo does not apply. Do not
attach artifacts containing sensitive data.

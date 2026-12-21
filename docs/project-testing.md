# Project testing

The current test commands and verified counts are maintained in [`../README.md`](../README.md).

```bash
python -m unittest discover -s tests -p "test_*.py" -v
cd src/ui
npm test
npm run build
```

Python tests use the standard library `unittest` suite and avoid real OpenAI calls. Frontend tests use Node's built-in test runner. `scripts/run_e2e_test.sh` is an opt-in smoke test that requires a valid OpenAI key and Docker or a running local backend. A passing unit or frontend suite does not prove external-provider availability.

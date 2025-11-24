# Tests

Simple test suite to ensure CI requirements are met.

## Run Tests

```bash
pytest tests/ -v
```

## What's Tested

### `test_ci.py` - CI Requirements
- ✅ README.md exists
- ✅ notebooks/solution.ipynb exists
- ✅ All 10 figures exist in figs/
- ✅ results.json exists with correct format
- ✅ No duplicate files in wrong locations

### `test_imports.py` - Basic Import
- ✅ Package can be imported

**Total: 6 tests (~2 seconds)**

All tests validate your submission will pass the professor's CI.

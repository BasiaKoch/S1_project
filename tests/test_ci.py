"""Test CI requirements - ensures submission will pass professor's CI"""
import json
from pathlib import Path

# Get project root directory (parent of tests/)
PROJECT_ROOT = Path(__file__).parent.parent


def test_readme_exists():
    """CI requires README.md"""
    assert (PROJECT_ROOT / "README.md").exists(), "README.md is missing"


def test_solution_notebook_exists():
    """CI requires notebooks/solution.ipynb"""
    assert (PROJECT_ROOT / "notebooks" / "solution.ipynb").exists(), \
        "notebooks/solution.ipynb is missing"


def test_all_figures_exist():
    """CI requires all 10 figure PDFs in figs/"""
    required_figures = [
        "Figure1.1.pdf", "Figure1.2.pdf", "Figure1.3.pdf", "Figure1.4.pdf",
        "Figure2.1.pdf", "Figure2.2.pdf", "Figure3.1.pdf", "Figure3.2.pdf",
        "Figure4.1.pdf", "Figure4.2.pdf",
    ]

    for fig_name in required_figures:
        fig_path = PROJECT_ROOT / "figs" / fig_name
        assert fig_path.exists(), f"figs/{fig_name} is missing"


def test_results_json_exists_and_valid():
    """CI requires results.json with correct format at root"""
    results_path = PROJECT_ROOT / "results.json"
    assert results_path.exists(), "results.json is missing"

    # Check format
    with open(results_path, "r") as f:
        results = json.load(f)

    # Check structure
    required_methods = ["sample_ests", "individual_fits", "simultaneous_fit"]
    required_params = ["lb", "dE", "a", "b", "c"]

    for method in required_methods:
        assert method in results, f"Missing '{method}' in results.json"
        assert "values" in results[method], f"Missing 'values' in {method}"
        assert "errors" in results[method], f"Missing 'errors' in {method}"

        for param in required_params:
            # Check parameter exists
            assert param in results[method]["values"], \
                f"Missing '{param}' in {method}.values"
            assert param in results[method]["errors"], \
                f"Missing '{param}' in {method}.errors"

            # Check not NaN
            value = results[method]["values"][param]
            error = results[method]["errors"][param]
            assert value != "NaN", f"{method}.values.{param} is NaN"
            assert error != "NaN", f"{method}.errors.{param} is NaN"
            assert isinstance(value, (int, float)), \
                f"{method}.values.{param} is not a number"
            assert isinstance(error, (int, float)), \
                f"{method}.errors.{param} is not a number"


def test_no_duplicate_files():
    """Ensure no duplicate results.json or figs/ in notebooks/"""
    assert not (PROJECT_ROOT / "notebooks" / "results.json").exists(), \
        "Duplicate results.json in notebooks/ - should only be at root"
    assert not (PROJECT_ROOT / "notebooks" / "figs").exists(), \
        "Duplicate figs/ in notebooks/ - should only be at root"

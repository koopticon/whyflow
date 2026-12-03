# Contributing to whyflow

Thanks for wanting to help. Bug reports, ideas and pull requests are all welcome. If you're unsure whether
something fits, open an [issue](https://github.com/koopticon/whyflow/issues) first and ask.

## Set up

```bash
git clone https://github.com/koopticon/whyflow
cd whyflow
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check .            # style and common mistakes
pytest                  # all tests should pass
python demo/build.py    # the examples still run (optional, CI does it too)
```

Work on a branch, one change per pull request, and add a test for anything new. CI runs the tests on Python
3.11 to 3.13 and builds the demo site.

## Style

- **Messages a person can act on.** Every check explains its verdict in plain words and says what to do next.
  If an error message would confuse someone in week three of Statistical Rethinking, rewrite it.
- **The report is one file.** No new runtime dependencies for drawing; charts are SVG written in Python.
- **Honest limits.** If something isn't supported, say so in the README's "Current limits".

## Releasing (maintainers)

1. Bump `version` in `pyproject.toml` and `CITATION.cff`, and add a section to `CHANGELOG.md`.
2. Merge to `main`, then create a GitHub Release with a tag like `v0.2.0`.
3. The `publish` workflow builds the package and uploads it to PyPI with Trusted Publishing (no tokens).

# Contributing

Thanks for your interest in contributing.

## Getting Started

1. Fork the repository.
2. Create a feature branch from `main`.
3. Set up a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

4. Run checks before opening a PR:

```bash
make check
```

## Pull Request Guidelines

- Keep PRs focused and small when possible.
- Include a short description of what changed and why.
- Add or update tests for behavior changes.
- Update `README.md` when user-facing behavior changes.

## Reporting Bugs

When filing an issue, include:

- OS and Python version
- Exact command used
- Input image characteristics
- Error trace or screenshot

## Code Style

- Use `ruff` for linting.
- Prefer clear, small functions with explicit names.
- Avoid introducing heavy dependencies unless required.

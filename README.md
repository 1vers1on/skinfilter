# SkinFilter

A Python beauty-filter app that works in two modes:

- CLI mode: process a local image file
- Web mode: launch a mobile-friendly interface (including iOS camera capture in Safari)

The filtering pipeline in `main.py` applies skin-aware foundation and concealer effects using OpenCV and NumPy, with optional person segmentation via MediaPipe.

## Features

- Skin-region detection using multiple color spaces (RGB, YCrCb, HSV, LAB)
- Detail-preserving smoothing (foundation)
- Blemish reduction and tone blending (concealer)
- Optional person segmentation (MediaPipe)
- Responsive web UI for desktop and mobile capture
- No external services required

## Requirements

- Python 3.10+
- Linux, macOS, or Windows

## Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Optional (better person masking):

```bash
pip install -r requirements-optional.txt
```

### 3. Run web mode

```bash
python main.py --web --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser.

## CLI Usage

```bash
python main.py input.jpg output.jpg --foundation 55 --concealer 50 --max-side 1600
```

Arguments:

- `input`: input image path
- `output`: output image path
- `--foundation`: 0-100 (default: 55)
- `--concealer`: 0-100 (default: 50)
- `--max-side`: longest processing side; `0` keeps original size (default: 1600)

## Web Mode Usage

```bash
python main.py --web --host 0.0.0.0 --port 8000 --max-side 1600
```

Useful flags:

- `--host`: bind address (default: `127.0.0.1`)
- `--port`: server port (default: `8000`)
- `--max-side`: default processing size used by the UI

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── Makefile
├── README.md
├── main.py
├── pyproject.toml
├── requirements-dev.txt
├── requirements-optional.txt
└── requirements.txt
```

## Development

Install dev tools:

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

Run quality checks:

```bash
make check
```

## Notes

- If MediaPipe is not installed or unavailable, the app still runs and falls back to a full-frame person mask.
- Pillow is used as a fallback decoder for image formats OpenCV cannot decode directly.

## License

This project is licensed under the MIT License. See `LICENSE`.

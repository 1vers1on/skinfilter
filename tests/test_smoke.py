from pathlib import Path


def test_main_exists() -> None:
    assert Path("main.py").exists()

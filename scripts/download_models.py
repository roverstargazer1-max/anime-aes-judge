"""Run the download command directly from a source checkout."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anime_aes_judge.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["download", *sys.argv[1:]]))

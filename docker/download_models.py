"""Download the whisper models into src/scripts/whisper.cpp/models if they're missing.

Run inside the container (docker-up.sh does this for you on first start):
  docker compose run --rm --no-deps app python docker/download_models.py
Same models and sources as setup.sh: whisper large-v3 (~3 GB) and the Silero VAD model.
"""
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "src" / "scripts" / "whisper.cpp" / "models"
MODELS = {
    "ggml-large-v3.bin": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
    "ggml-silero-v6.2.0.bin": "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin",
}


def download(url: str, dest: Path) -> None:
    partial = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as fh:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    partial.replace(dest)  # only a complete file gets the real name


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        dest = MODELS_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  {name}: already there")
            continue
        print(f"Downloading {name} ...")
        download(url, dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

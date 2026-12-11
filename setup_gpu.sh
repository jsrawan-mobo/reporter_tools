#!/usr/bin/env bash
# setup_gpu.sh -- make whisper.cpp (transcription) run on your GPU.
#
#   ./setup_gpu.sh           find your GPU, build a GPU version of whisper if needed, test it, switch to it
#   ./setup_gpu.sh --check   only report: which GPU, and whether whisper uses it now (changes nothing)
#   ./setup_gpu.sh --cpu     switch back to the normal (CPU) build
#
# Run ./setup.sh first (it builds the normal version and downloads the models).
#
# What it does per computer
#   Mac (Apple Silicon M1/M2/M3/M4)  Metal. setup.sh already builds with Metal, so usually just confirms it.
#   Linux / WSL2 + NVIDIA card       CUDA. Needs the NVIDIA driver and the CUDA toolkit (nvcc).
#   Linux + AMD / Intel GPU          Vulkan. Needs the Vulkan SDK (libvulkan-dev, glslc).
#   Windows                          Run this inside WSL2 (Ubuntu); see the Windows note printed by the script.
#   No usable GPU                    Nothing changes; whisper keeps running on the CPU.
#
# The GPU build goes into src/scripts/whisper.cpp/build-gpu/. The normal build in build/ is kept,
# so --cpu always switches back. Nothing outside src/scripts/whisper.cpp is changed.
#
# Docker: containers on a Mac can't use the GPU at all. On Windows/Linux with NVIDIA, Docker needs a
# CUDA-based image and `docker run --gpus all` (NVIDIA Container Toolkit) -- see the note in Dockerfile.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="$ROOT/src/scripts/whisper.cpp"
CPU_REL="./build/bin/whisper-cli"
GPU_REL="./build-gpu/bin/whisper-cli"
SAMPLE="$W/samples/jfk.wav"

say()  { printf '%s\n' "$*"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

MODE="setup"
case "${1:-}" in
  "") ;;
  --check) MODE="check" ;;
  --cpu) MODE="cpu" ;;
  -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) die "Unknown option: $1 (use --check, --cpu or no option)" ;;
esac

[[ -d "$W" && -x "$W/$CPU_REL" ]] || die "whisper.cpp isn't built yet. Run ./setup.sh first."

MODEL="$W/models/ggml-large-v3.bin"
if [[ ! -f "$MODEL" ]]; then
  MODEL="$(ls "$W"/models/ggml-*.bin 2>/dev/null | grep -v -e silero -e for-tests | head -1 || true)"
fi
[[ -n "$MODEL" && -f "$MODEL" ]] || die "No whisper model in $W/models. Run ./setup.sh first."

# ---- which GPU, which backend ---------------------------------------------
OS="$(uname -s)"
BACKEND="none"
NOTE=""
case "$OS" in
  Darwin)
    if [[ "$(uname -m)" == "arm64" ]]; then
      BACKEND="metal"
    else
      NOTE="Intel Mac: whisper.cpp has no supported GPU path here; staying on the CPU."
    fi
    ;;
  Linux)
    grep -qi microsoft /proc/version 2>/dev/null && NOTE="Running inside WSL2."
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
      BACKEND="cuda"
    elif command -v vulkaninfo >/dev/null 2>&1 && vulkaninfo --summary >/dev/null 2>&1; then
      BACKEND="vulkan"
    fi
    ;;
  MINGW*|MSYS*|CYGWIN*)
    say "Windows detected (Git Bash). whisper.cpp's GPU build is easiest inside WSL2:"
    say "  1. Install the latest NVIDIA driver for Windows (it includes WSL2 GPU support)."
    say "  2. In PowerShell (admin): wsl --install -d Ubuntu   then open Ubuntu."
    say "  3. Inside Ubuntu: clone this repo, run ./setup.sh, then ./setup_gpu.sh"
    say "Or use Docker Desktop with an NVIDIA GPU (see the GPU note in Dockerfile)."
    exit 0
    ;;
esac

current_target() { readlink "$W/main" 2>/dev/null || echo "(no main link)"; }

# Runs the 11-second sample; prints "<backend or cpu> <seconds>".
probe() {
  local bin="$1" start end log
  start=$(date +%s)
  log="$("$W/$bin" -m "$MODEL" -f "$SAMPLE" -l en -nt 2>&1 || true)"
  end=$(date +%s)
  local used="cpu"
  if   grep -qiE "ggml_cuda_init: found [1-9]" <<<"$log"; then used="cuda"
  elif grep -qiE "ggml_vulkan: Found [1-9]"    <<<"$log"; then used="vulkan"
  elif grep -qiE "ggml_metal_device_init|ggml_metal_init" <<<"$log"; then used="metal"
  fi
  grep -q "ask not what your country" <<<"$log" || used="failed"
  echo "$used $((end - start))"
}

say "Computer:  $OS $(uname -m)${NOTE:+  ($NOTE)}"
case "$BACKEND" in
  metal)  say "GPU:       Apple Silicon (Metal)" ;;
  cuda)   say "GPU:       $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) (CUDA)" ;;
  vulkan) say "GPU:       Vulkan-capable GPU" ;;
  none)   say "GPU:       none usable found" ;;
esac
say "whisper:   main -> $(current_target)"

# ---- --check / --cpu -------------------------------------------------------
if [[ "$MODE" == "cpu" ]]; then
  ln -sfn "$CPU_REL" "$W/main"
  say "Switched back: main -> $CPU_REL"
  exit 0
fi

if [[ "$MODE" == "check" ]]; then
  say "Testing the current whisper on an 11-second sample (model: $(basename "$MODEL")) ..."
  read -r used secs <<<"$(probe "$(current_target)")"
  say "Result:    whisper uses: $used   (${secs}s)"
  exit 0
fi

# ---- setup -----------------------------------------------------------------
if [[ "$BACKEND" == "none" ]]; then
  say "No supported GPU, so nothing to change. whisper keeps running on the CPU."
  exit 0
fi

if [[ "$BACKEND" == "metal" ]]; then
  read -r used secs <<<"$(probe "$CPU_REL")"
  if [[ "$used" == "metal" ]]; then
    ln -sfn "$CPU_REL" "$W/main"
    say "Already on the GPU: the normal build uses Metal (${secs}s for the sample). Nothing to change."
    exit 0
  fi
  FLAGS=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON)
elif [[ "$BACKEND" == "cuda" ]]; then
  if ! command -v nvcc >/dev/null 2>&1; then
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
      export PATH="/usr/local/cuda/bin:$PATH"
    else
      die "NVIDIA GPU found but the CUDA toolkit (nvcc) isn't installed.
  Ubuntu/WSL2:  sudo apt install nvidia-cuda-toolkit
  or install it from https://developer.nvidia.com/cuda-downloads, then run this again."
    fi
  fi
  FLAGS=(-DGGML_CUDA=ON)
else
  command -v glslc >/dev/null 2>&1 || die "Vulkan GPU found but glslc isn't installed: sudo apt install libvulkan-dev glslc"
  FLAGS=(-DGGML_VULKAN=ON)
fi

say "Building whisper with ${BACKEND} into build-gpu/ (a few minutes; the normal build is kept) ..."
cd "$W"
rm -rf build-gpu
cmake -B build-gpu "${FLAGS[@]}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build-gpu --config Release -j --target whisper-cli >/dev/null

say "Testing it on an 11-second sample ..."
read -r cpu_used cpu_secs <<<"$(probe "$CPU_REL")"
read -r gpu_used gpu_secs <<<"$(probe "$GPU_REL")"
if [[ "$gpu_used" != "$BACKEND" ]]; then
  die "The GPU build ran but didn't use the GPU (it reported: $gpu_used). Kept the CPU version.
  Check the driver / toolkit install, then run ./setup_gpu.sh again."
fi

ln -sfn "$GPU_REL" "$W/main"
say "Done. whisper now runs on the GPU ($BACKEND): sample took ${gpu_secs}s (CPU: ${cpu_secs}s)."
say "main -> $GPU_REL.  Switch back any time: ./setup_gpu.sh --cpu"

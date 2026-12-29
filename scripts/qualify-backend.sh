#!/bin/sh
# Run in a prepared environment. Keep the CPU development lock unchanged.
set -eu
if [ "$#" -ne 1 ]; then
    echo "usage: scripts/qualify-backend.sh cpu|cuda|mps" >&2
    exit 2
fi
case "$1" in
    cpu|cuda|mps) ;;
    *) echo "unsupported qualification device: $1" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
if [ -n "${LIBTORCH_BYPASS_VERSION_CHECK+x}" ]; then
    echo "qualification requires the native version check" >&2
    exit 2
fi
export LIBTORCH_USE_PYTORCH=1 PYTORCH_ENABLE_MPS_FALLBACK=0 RUSTTORCH_REQUIRE_DEVICE="$1"
# Use the same interpreter as torch-sys. A cached torch-sys build may still
# point at an earlier wheel when a runner switches between CPU and CUDA.
python_bin=python3
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) python_bin=python ;;
    *) if [ -n "${VIRTUAL_ENV+x}" ]; then python_bin=python; fi ;;
esac
details=$("$python_bin" - <<'PY'
import hashlib
from pathlib import Path
import torch

lib = Path(torch.__file__).resolve().parent / "lib"
key = (str(lib), torch.__version__, torch.version.git_version, torch.version.cuda,
       torch.version.hip, torch._C._GLIBCXX_USE_CXX11_ABI)
print(hashlib.sha256(repr(key).encode()).hexdigest()[:20])
print(lib)
PY
)
build=$(printf '%s\n' "$details" | head -n 1)
torch_lib=$(printf '%s\n' "$details" | tail -n 1)
export CARGO_TARGET_DIR="$PWD/target/qualification-builds/$build"
case "$(uname -s)" in
    Darwin) export DYLD_LIBRARY_PATH="$torch_lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" ;;
    Linux) export LD_LIBRARY_PATH="$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    *) export PATH="$torch_lib:$PATH" ;;
esac
# A fresh directory prevents an earlier passing report surviving a failed run.
mkdir -p target
run=$(mktemp -d "target/qualification-$1.XXXXXXXX")
"$python_bin" scripts/pytorch_behavior.py --run --require-device "$1" --output "$run/behavior.json"
cargo test --locked -p rusttorch --test hardware --test backend_parity --test amp \
    --test nn_sequence --test deployment -- --nocapture
cargo test --locked -p rusttorch --features native-runtime --test native_runtime -- --nocapture
if [ "$1" = cuda ]; then
    cargo test --locked -p rusttorch-data --test pin_memory -- --nocapture
fi
echo "Qualified $1. Paired observations: $run/behavior.json"

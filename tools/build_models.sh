#!/usr/bin/env bash
# Build on the target Jetson using the original checkpoints in this project.
set -euo pipefail

if (( $# != 3 )); then
    echo "Usage: bash tools/build_models.sh ONDEVICE_PYTHON SYSTEM_TRT_PYTHON MODEL_OUT" >&2
    exit 2
fi

ondevice_python=$1
system_python=$2
tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
model_out=$(realpath -m -- "$3")
model_parent=$(dirname -- "$model_out")
if [[ -z "$3" || "$model_out" == "/" || "$tools_dir/" == "$model_out/"* ]]; then
    echo "Choose a dedicated model output directory: $model_out" >&2
    exit 2
fi
mkdir -p -- "$model_parent"
stage=$(mktemp -d -- "$model_parent/.erp-model-build.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -- "$stage/engines" "$stage/build"
export PYTHONDONTWRITEBYTECODE=1

"$ondevice_python" "$tools_dir/build_trt_superpoint.py" --output "$stage/engines"
"$ondevice_python" "$tools_dir/export_trt_lightglue.py" \
    --weights "$stage/build/lightglue_weights.npz" --output "$stage/engines"
"$system_python" "$tools_dir/build_trt_lightglue.py" \
    --weights "$stage/build/lightglue_weights.npz" --output "$stage/engines"

# Readers can hold a shared flock on MODEL_OUT's parent across lazy engine loads.
# Keep the exclusive lock for publication only. Both paths are on the same filesystem.
"$system_python" - "$stage/engines" "$model_out" <<'PY'
import ctypes
import fcntl
import os
from pathlib import Path
import shutil
import stat
import sys

new, active = map(Path, sys.argv[1:])
assets = {"superpoint.engine", "lightglue_heads.bin", *(f"lightglue_{i}.engine" for i in range(9))}
for name in sorted(assets):
    path = new / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Incomplete model set: {name}")
with (new / "lightglue_heads.bin").open("rb") as heads:
    if heads.read(8) != b"ERPLG001" or os.fstat(heads.fileno()).st_size != 2386316:
        raise RuntimeError("Invalid native LightGlue control weights")

directory_fd = os.open(active.parent, os.O_RDONLY | os.O_DIRECTORY)
try:
    fcntl.flock(directory_fd, fcntl.LOCK_EX)
    if active.exists():
        if not active.is_dir() or active.is_symlink():
            raise ValueError(f"Expected a model output directory: {active}")
        # Preserve files a user placed next to these models. The builders never open
        # these files or any files in the old generation for writing.
        for entry in active.iterdir():
            if entry.name in assets:
                if entry.is_dir() and not entry.is_symlink():
                    raise ValueError(f"Refusing to replace a directory with a model: {entry}")
                continue
            target = new / entry.name
            if entry.is_symlink():
                target.symlink_to(os.readlink(entry))
            elif entry.is_dir():
                shutil.copytree(entry, target, symlinks=True, copy_function=os.link)
            elif entry.is_file():
                os.link(entry, target)
            else:
                raise ValueError(f"Unexpected special file in model directory: {entry}")
        os.chmod(new, stat.S_IMODE(active.stat().st_mode))
        # Linux renameat2 exchanges two populated directories in one filesystem operation.
        rename = ctypes.CDLL(None, use_errno=True).renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(-100, os.fsencode(new), -100, os.fsencode(active), 2) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(active))
    else:
        os.rename(new, active)
finally:
    os.close(directory_fd)
print(f"Published 10 TensorRT engines and native LightGlue weights in {active}", flush=True)
PY

"""Build the fixed-resolution SuperPoint CNN for the native CUDA pre/postprocessor."""
import argparse
import fcntl
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


def import_tensorrt():
    try:
        import tensorrt
    except ModuleNotFoundError:
        # JetPack installs this CPython extension in the matching system interpreter's directory.
        sys.path.append(f"/usr/lib/python{sys.version_info.major}.{sys.version_info.minor}/dist-packages")
        import tensorrt
    return tensorrt


def serialize_engine(weights, workspace_mib):
    trt = import_tensorrt()
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024**2)
    image = net.add_input("image", trt.float16, (1, 1, 768, 1024))
    linear = 1 << int(trt.TensorFormat.LINEAR)
    image.allowed_formats = linear
    arrays = {name: tensor.cpu().numpy().astype(np.float16) for name, tensor in weights.items()}

    def convolution(x, name, *, relu=True):
        w, b = arrays[f"{name}.weight"], arrays[f"{name}.bias"]
        layer = net.add_convolution_nd(x, b.size, w.shape[2:], w, b)
        layer.name = name
        layer.padding_nd = tuple(k // 2 for k in w.shape[2:])
        output = layer.get_output(0)
        if relu:
            act = net.add_activation(output, trt.ActivationType.RELU)
            act.name = name + "_relu"
            output = act.get_output(0)
        return output

    x = image
    for stage in range(1, 5):
        x = convolution(convolution(x, f"conv{stage}a"), f"conv{stage}b")
        if stage < 4:
            pool = net.add_pooling_nd(x, trt.PoolingType.MAX, (2, 2))
            pool.name = f"pool{stage}"
            pool.stride_nd = (2, 2)
            x = pool.get_output(0)
    for head, name in (("P", "scores"), ("D", "dense")):
        output = convolution(convolution(x, f"conv{head}a"), f"conv{head}b", relu=False)
        output.name = name
        net.mark_output(output)
        output.allowed_formats = linear
    with open("/tmp/erp-trt-builder.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"Building {trt.__version__} SuperPoint FP16 ({workspace_mib} MiB workspace)", flush=True)
        result = builder.build_serialized_network(net, config)
    if result is None:
        raise RuntimeError("TensorRT failed to build SuperPoint")
    return bytes(result)


def save_atomically(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="."+path.name+".", delete=False) as tmp:
        name = Path(tmp.name)
    try:
        write(name)
        name.chmod(0o644)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=root / "models/torch_home/hub/checkpoints/superpoint_v1.pth")
    parser.add_argument("--output", type=Path, default=root / "models/trt")
    parser.add_argument("--workspace-mib", type=int, default=384)
    args = parser.parse_args()
    if args.workspace_mib < 1:
        parser.error("workspace must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    engine = serialize_engine(checkpoint, args.workspace_mib)
    save_atomically(args.output / "superpoint.engine", lambda path: path.write_bytes(engine))
    print(f"Wrote {args.output / 'superpoint.engine'}", flush=True)


if __name__ == "__main__":
    main()

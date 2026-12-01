"""Compare native LightGlue TensorRT engines with the eager Python reference on real photos."""
import argparse
import copy
import json
from pathlib import Path
import sys


def parse_args():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Directory of input JPG files")
    parser.add_argument("--reference", type=Path, default=project,
                        help="Project containing third_party/LightGlue and the offline checkpoints")
    directory = parser.add_mutually_exclusive_group()
    directory.add_argument("--engines", type=Path, help="Directory containing lightglue_0.engine through lightglue_8.engine")
    directory.add_argument("--models", type=Path, help="Model root containing the trt/ engine directory")
    parser.add_argument("--output", type=Path, help="Write the pair-level results as JSON")
    args = parser.parse_args()
    if args.engines is None:
        args.engines = (args.models or project / "models") / "trt"
    return args


def validate(args):
    import cv2
    import torch

    sys.path.append(f"/usr/lib/python{sys.version_info.major}.{sys.version_info.minor}/dist-packages")
    import tensorrt as trt

    sys.path.insert(0, str(args.reference / "third_party/LightGlue"))
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import numpy_image_to_torch

    hub = args.reference / "models/torch_home/hub"
    for filename in ("superpoint_v1.pth", f"superpoint_lightglue_{LightGlue.version.replace('.', '-')}.pth"):
        checkpoint = hub / "checkpoints" / filename
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing offline reference checkpoint: {checkpoint}")
    torch.hub.set_dir(str(hub))
    paths = [args.engines / f"lightglue_{i}.engine" for i in range(9)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing TensorRT engine: {path}")

    class TensorRTBlock(torch.nn.Module):
        """Run the serialized layer and compare its outputs on the exact same descriptors."""
        def __init__(self, index, runtime, reference, trace):
            super().__init__()
            self.index = index
            self.reference = reference
            self.trace = trace
            self.engine = runtime.deserialize_cuda_engine(paths[index].read_bytes())
            if self.engine is None:
                raise RuntimeError(f"Cannot deserialize {paths[index]}")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f"Cannot create TensorRT context for layer {index}")

        def forward(self, desc0, desc1, encoding0, encoding1, mask0=None, mask1=None):
            if mask0 is not None or mask1 is not None:
                raise ValueError("The serialized layers require unpadded feature sequences")
            inputs = [tensor.float().contiguous() for tensor in (desc0, desc1, encoding0, encoding1)]
            outputs = tuple(torch.empty_like(tensor) for tensor in inputs[:2])
            for name, tensor in zip(("d0", "d1", "e0", "e1"), inputs):
                if not self.context.set_input_shape(name, tuple(tensor.shape)):
                    raise RuntimeError(f"Unsupported shape in layer {self.index}: {name} {tuple(tensor.shape)}")
            for name, tensor in zip(("d0", "d1", "e0", "e1", "out0", "out1"), [*inputs, *outputs]):
                if not self.context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"Cannot bind {name} in layer {self.index}")
            if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
                raise RuntimeError(f"TensorRT inference failed in layer {self.index}")
            expected = self.reference(*inputs)
            error = torch.cat([(out - ref).abs().flatten() for out, ref in zip(outputs, expected)])
            self.trace.append(dict(layer=self.index, points=[desc0.size(1), desc1.size(1)],
                                   mean=float(error.mean()), max=float(error.max()),
                                   rms=float(error.square().mean().sqrt())))
            return outputs

    with torch.inference_mode():
        detector = SuperPoint(max_num_keypoints=2048).eval().cuda()
        reference = LightGlue(features="superpoint").eval().cuda()
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        trace = []
        matcher = copy.deepcopy(reference)
        matcher.transformers = torch.nn.ModuleList([
            TensorRTBlock(i, runtime, block, trace) for i, block in enumerate(reference.transformers)
        ])

        images = []
        for path in sorted(args.images.glob("*.jpg")):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot decode {path}")
            rgb = numpy_image_to_torch(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                features = detector.extract(rgb)
            if features["keypoints"].size(1) >= 8:
                features["descriptors"] = features["descriptors"].float()
                images.append((path.name, features))
        if len(images) < 2:
            raise ValueError("Need at least two images with eight or more keypoints")
        images.sort(key=lambda entry: entry[1]["keypoints"].size(1))
        high = images[-1]
        pairs = [(images[0], images[1]), (images[len(images) // 2], high), (images[-2], high), (high, high)]
        results = []
        for (name0, a), (name1, b) in pairs:
            data = {"image0": a, "image1": b}
            baseline = reference(data)
            trace.clear()
            prediction = matcher(data)
            actual = set(map(tuple, prediction["matches"][0].cpu().tolist()))
            truth = set(map(tuple, baseline["matches"][0].cpu().tolist()))
            detail = dict(images=[name0, name1], points=[a["keypoints"].size(1), b["keypoints"].size(1)],
                          stage0_error={key: trace[0][key] for key in ("mean", "max", "rms")},
                          reference_stop=baseline["stop"], trt_stages=[[x["layer"], *x["points"]] for x in trace],
                          stage_errors=trace.copy(), matches_ref=len(truth), matches_trt=len(actual),
                          same=len(actual & truth))
            results.append(detail)
            print(json.dumps(detail), flush=True)
        # Release TRT contexts and engines while their runtime and logger are alive.
        del matcher
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    validate(parse_args())

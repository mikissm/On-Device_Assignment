"""Extract the pretrained LightGlue transformer and native FP32 control weights offline."""
import argparse
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=project,
                        help="Project containing third_party/LightGlue and the offline checkpoints")
    parser.add_argument("--weights", type=Path, default=project/"build"/"lightglue_weights.npz")
    parser.add_argument("--output", type=Path, default=project/"models"/"trt")
    args = parser.parse_args()
    hub = args.reference/"models"/"torch_home"/"hub"
    if not (hub/"checkpoints/superpoint_lightglue_v0-1_arxiv.pth").is_file():
        raise FileNotFoundError("missing offline LightGlue checkpoint")
    torch.hub.set_dir(str(hub))
    sys.path.insert(0, str(args.reference/"third_party/LightGlue"))
    from lightglue import LightGlue
    source = LightGlue(features="superpoint").eval()
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    with args.weights.with_suffix(".npz.tmp").open("wb") as out:
        np.savez(out, **{k:v.detach().numpy() for k,v in source.transformers.state_dict().items()})
    os.replace(out.name, args.weights)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/"lightglue_heads.bin"
    with path.with_suffix(".tmp").open("wb") as out:
        # Header and all tensors are little-endian. Matrix layout is row-major [out,in].
        out.write(struct.pack("<8sIIIfffI", b"ERPLG001", 9, 256, 32,
                              source.conf.depth_confidence, 1-source.conf.width_confidence,
                              source.conf.filter_threshold,
                              source.pruning_keypoint_thresholds["flash"]))

        def tensor(x):
            out.write(x.detach().contiguous().numpy().astype("<f4", copy=False).tobytes())

        tensor(source.confidence_thresholds)
        tensor(source.posenc.Wr.weight)
        for i, assignment in enumerate(source.log_assignment):
            tensor(assignment.final_proj.weight)
            tensor(assignment.final_proj.bias)
            tensor(assignment.matchability.weight)
            tensor(assignment.matchability.bias)
            if i < len(source.token_confidence):
                tensor(source.token_confidence[i].token[0].weight)
                tensor(source.token_confidence[i].token[0].bias)
    os.replace(out.name, path)
    print(f"Prepared {path} and {args.weights}", flush=True)


if __name__ == "__main__":
    main()

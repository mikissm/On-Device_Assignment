"""Build dynamic FP16 LightGlue transformer stages on the target Jetson (system Python)."""
import argparse
import fcntl
import os
import time
from pathlib import Path

import numpy as np
import tensorrt as trt


class Block:
    def __init__(self, network, weights, layer):
        self.net = network
        self.weights = {name.split(".", 1)[1]: weights[name]
                        for name in weights.files if name.startswith(f"{layer}.")}
        # TensorRT keeps a pointer to each NumPy weight until the network has been built.
        self.arrays = []
        self.constants = {}
        self.mm = trt.MatrixOperation
        self.ew = trt.ElementWiseOperation

    def constant(self, value):
        array = np.asarray(value)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self.arrays.append(array)
        return self.net.add_constant(array.shape, array).get_output(0)

    def weight(self, name, transform):
        if name not in self.constants:
            self.constants[name] = self.constant(transform(self.weights[name]))
        return self.constants[name]

    def cast(self, tensor, dtype):
        return self.net.add_cast(tensor, dtype).get_output(0)

    def element(self, a, b, op):
        return self.net.add_elementwise(a, b, op).get_output(0)

    def linear(self, x, prefix, selector=None):
        # A [1,Fout,Fin] constant broadcasts the leading image-batch dimension.
        key = prefix + ".weight"
        sel = slice(None) if selector is None else selector
        tag = "" if selector is None else str(selector.start)
        if key + tag not in self.constants:
            self.constants[key+tag] = self.constant(self.weights[key][sel][None].astype(np.float16))
            bias = self.weights[prefix+".bias"][sel][None,None].astype(np.float16)
            self.constants[prefix+".bias"+tag] = self.constant(bias)
        weight = self.constants[key+tag]
        y = self.net.add_matrix_multiply(x, self.mm.NONE, weight, self.mm.TRANSPOSE).get_output(0)
        return self.element(y, self.constants[prefix+".bias"+tag], self.ew.SUM)

    def heads(self, x):
        shape = self.net.add_shuffle(x)
        shape.reshape_dims = (1, -1, 4, 64)
        shape.second_transpose = (0, 2, 1, 3)
        return shape.get_output(0)

    def unheads(self, x):
        shape = self.net.add_shuffle(x)
        shape.first_transpose = (0, 2, 1, 3)
        shape.reshape_dims = (1, -1, 256)
        return shape.get_output(0)

    def attention(self, q, k, v):
        scaled = self.element(q, self.scale, self.ew.PROD)
        attn = self.net.add_attention(scaled, k, v, trt.AttentionNormalizationOp.SOFTMAX, False)
        # Enables the reference BMM-softmax-BMM path for shapes without a fused SM87 kernel.
        attn.decomposable = True
        return self.unheads(attn.get_output(0))

    def rotary(self, x, cos, sin):
        rotated = self.net.add_gather(x, self.swap, 3).get_output(0)
        signed = self.element(rotated, self.sign, self.ew.PROD)
        return self.element(self.element(x, cos, self.ew.PROD),
                            self.element(signed, sin, self.ew.PROD), self.ew.SUM)

    def feed_forward(self, x, message, prefix):
        merged = self.net.add_concatenation([x, message])
        merged.axis = 2
        a = self.linear(merged.get_output(0), prefix+".ffn.0")
        # Accumulate the LayerNorm statistics in FP32; the original eps is 1e-5.
        gain = self.weight(prefix+".ffn.1.weight", lambda p: p.reshape(1,1,-1).astype(np.float32))
        bias = self.weight(prefix+".ffn.1.bias", lambda p: p.reshape(1,1,-1).astype(np.float32))
        norm = self.net.add_normalization_v2(self.cast(a, trt.float32), gain, bias, 1 << 2)
        norm.epsilon = 1e-5
        gelu = self.net.add_activation(norm.get_output(0), trt.ActivationType.GELU_ERF).get_output(0)
        delta = self.linear(self.cast(gelu, trt.float16), prefix+".ffn.3")
        return self.element(x, delta, self.ew.SUM)

    def self_attention(self, x, embedding):
        cos, sin = (self.net.add_gather(embedding, self.constant(np.array(i, np.int32)), 0).get_output(0)
                    for i in (0, 1))
        # Wqkv stores output channels in (head, head_dim, qkv) order.
        q, k, v = (self.heads(self.linear(x, "self_attn.Wqkv", slice(i,None,3))) for i in range(3))
        context = self.attention(self.rotary(q, cos, sin), self.rotary(k, cos, sin), v)
        return self.feed_forward(x, self.linear(context, "self_attn.out_proj"), "self_attn")

    def construct(self, profile):
        self.scale = self.constant(np.full((1,1,1,1), 1 / np.sqrt(64), np.float16))
        self.swap = self.constant(np.arange(64, dtype=np.int32) ^ 1)
        self.sign = self.constant(np.tile(np.array([-1,1], np.float16), 32).reshape(1,1,1,64))
        sides = []
        for i, sequence in enumerate(("M","N")):
            dname, ename = f"d{i}", f"e{i}"
            d = self.net.add_input(dname, trt.float32, (1,-1,256))
            e = self.net.add_input(ename, trt.float32, (2,1,1,-1,64))
            d.set_dimension_name(1, sequence)
            e.set_dimension_name(3, sequence)
            profile.set_shape(dname, (1,1,256), (1,256,256), (1,2048,256))
            profile.set_shape(ename, (2,1,1,1,64), (2,1,1,256,64), (2,1,1,2048,64))
            sides.append(self.self_attention(self.cast(d, trt.float16), self.cast(e, trt.float16)))
        qk = [self.heads(self.linear(x, "cross_attn.to_qk")) for x in sides]
        values = [self.heads(self.linear(x, "cross_attn.to_v")) for x in sides]
        for i in (0,1):
            other = 1-i
            context = self.attention(qk[i], qk[other], values[other])
            y = self.feed_forward(sides[i], self.linear(context, "cross_attn.to_out"), "cross_attn")
            out = self.cast(y, trt.float32)
            out.name = f"out{i}"
            self.net.mark_output(out)


def build_layer(weights, i, destination, cache_path, level):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    profile = builder.create_optimization_profile()
    graph = Block(net, weights, i)
    graph.construct(profile)
    config = builder.create_builder_config()
    config.add_optimization_profile(profile)
    config.builder_optimization_level = level
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 128 << 20)
    config.max_aux_streams = 0
    previous = cache_path.read_bytes() if cache_path.exists() else b""
    cache = config.create_timing_cache(previous)
    config.set_timing_cache(cache, False)
    start = time.monotonic()
    serialized = builder.build_serialized_network(net, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT could not build LightGlue stage {i}")
    path = destination/f"lightglue_{i}.engine"
    temp = path.with_suffix(".tmp")
    temp.write_bytes(bytes(serialized))
    os.replace(temp, path)
    cache_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    print(f"stage {i}: {path.stat().st_size} bytes, {time.monotonic()-start:.1f} s", flush=True)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=project/"build/lightglue_weights.npz")
    parser.add_argument("--output", type=Path, default=project/"models/trt")
    parser.add_argument("--layers", nargs="+", type=int, choices=range(9), default=list(range(9)))
    parser.add_argument("--optimization-level", type=int, choices=range(6), default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache_path = args.weights.parent/"lightglue_timing.cache"
    with np.load(args.weights) as weights:
        for i in args.layers:
            with open("/tmp/erp-trt-builder.lock", "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                build_layer(weights, i, args.output, cache_path, args.optimization_level)


if __name__ == "__main__":
    main()

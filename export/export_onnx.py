"""Export TripoSR to two ONNX models for the C++ program.

    python export_onnx.py [--out ../models] [--fp32]

Writes encoder.onnx (+ .data) and query.onnx (+ .data), and model.json with what the C++ program
needs to know. The encoder is half precision unless --fp32 is given (837 MB against 1,675 MB, and
about twice as fast, with results a little further from PyTorch's: see the README). The query is
always float32.

Needs a CUDA GPU and the packages in requirements.txt. Downloads TripoSR (1.68 GB) from Hugging Face
on the first run.
"""
import argparse
import json
import os
import subprocess
import time

import torch

import triposr_model as tm


def repo_commit():
    """This repository's commit, with "-dirty" when the working tree has changes: what made the models."""
    def git(*args):
        return subprocess.run(["git"] + list(args), cwd=tm.HERE, capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "HEAD")
    if not commit:
        return "unknown"
    return commit + ("-dirty" if git("status", "--porcelain") else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(tm.HERE, "..", "models"))
    ap.add_argument("--fp32", action="store_true", help="a float32 encoder instead of half precision")
    ap.add_argument("--opset", type=int, default=18)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    half = not a.fp32

    m = tm.load("cuda")
    if half:
        m = m.half()          # the query below is made from its own float32 copy of the decoder
    enc = tm.Encoder(m, half=half).eval()
    query = tm.Query(tm.load("cuda") if half else m).eval()
    rgb = torch.full((1, tm.IMAGE_SIZE, tm.IMAGE_SIZE, 3), 0.5, device="cuda")
    with torch.no_grad():
        code = enc(rgb)
    print("triplanes", tuple(code.shape))

    t = time.time()
    torch.onnx.export(enc, (rgb,), os.path.join(out, "encoder.onnx"), input_names=["rgb"],
                      output_names=["triplane"], opset_version=a.opset, dynamo=True, external_data=True)
    print("encoder exported in %.0f s" % (time.time() - t))
    n = torch.export.Dim("n", min=1, max=2 ** 24)
    torch.onnx.export(query, (torch.zeros(65536, 3, device="cuda"), code), os.path.join(out, "query.onnx"),
                      input_names=["positions", "triplane"], output_names=["density", "color"],
                      opset_version=a.opset, dynamo=True, dynamic_shapes=({0: n}, None), external_data=True)
    info = {
        "image_size": tm.IMAGE_SIZE,
        "radius": query.radius,
        "density_threshold": tm.DENSITY_THRESHOLD,
        "triplane_shape": list(code.shape),
        "encoder_precision": "float16" if half else "float32",
        "query_precision": "float32",
        "inputs": {"encoder": "rgb: float32 [1, 512, 512, 3], 0..1, the object centered on 50% gray",
                   "query": "positions: float32 [N, 3] in (-radius, radius); triplane: the encoder's output"},
        "outputs": {"encoder": "triplane: float32 [3, C, H, W]",
                    "query": "density: float32 [N] (surface at density_threshold); color: float32 [N, 3], 0..1"},
        "source": {"exporter": "image-to-mesh-onnx@%s" % repo_commit(),
                   "triposr": "%s@%s" % (tm.TRIPOSR_REPO, tm.TRIPOSR_REV),
                   "dino": "%s@%s" % (tm.DINO_REPO, tm.DINO_REV), "torch": torch.__version__,
                   "opset": a.opset},
    }
    with open(os.path.join(out, "model.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    for f in sorted(os.listdir(out)):
        print("%10.1f MB  %s" % (os.path.getsize(os.path.join(out, f)) / 2 ** 20, f))


if __name__ == "__main__":
    main()

"""Compare the C++ program's density and color grids with PyTorch's (float32), on the same input.

    python check.py <rgb.bin> <out_prefix> --grid 128

out_prefix: what image_to_mesh_onnx wrote (<out_prefix>_density.bin, <out_prefix>_color.bin), run with
the same --grid. Needs a CUDA GPU and the packages in requirements.txt.
"""
import argparse

import numpy as np
import torch

import triposr_model as tm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rgb")
    ap.add_argument("out_prefix")
    ap.add_argument("--grid", type=int, default=128)
    a = ap.parse_args()
    n = a.grid
    rgb = torch.from_numpy(np.fromfile(a.rgb, np.float32).reshape(1, tm.IMAGE_SIZE, tm.IMAGE_SIZE, 3)).cuda()
    m = tm.load("cuda")
    enc, query = tm.Encoder(m).eval(), tm.Query(m).eval()
    pts = tm.grid_points(n, query.radius, "cuda")
    with torch.no_grad():
        code = enc(rgb)
        d_ref, c_ref = [], []
        for i in range(0, len(pts), 262144):
            d, c = query(pts[i:i + 262144], code)
            d_ref.append(d.cpu()); c_ref.append(c.cpu())
    d_ref, c_ref = torch.cat(d_ref).numpy(), torch.cat(c_ref).numpy()
    d = np.fromfile(a.out_prefix + "_density.bin", np.float32)
    c = np.fromfile(a.out_prefix + "_color.bin", np.float32).reshape(-1, 3)
    if d.shape != d_ref.shape:
        raise SystemExit("the C++ grid has %d points, not %d^3: run both with the same --grid" % (d.size, n))
    t = tm.DENSITY_THRESHOLD
    inside, inside_ref = d > t, d_ref > t
    rel = np.abs(d - d_ref) / np.maximum(np.abs(d_ref), 1e-6)
    ce = np.abs(c - c_ref)
    print("grid %d^3: inside/outside differs at %d of %d inside points (%.3f%%)"
          % (n, int((inside != inside_ref).sum()), int(inside_ref.sum()),
             100.0 * (inside != inside_ref).sum() / max(1, inside_ref.sum())))
    print("density, relative difference: median %.4f, 99th percentile %.4f" % (np.median(rel), np.percentile(rel, 99)))
    print("color (0..1): median %.4f, 99th percentile %.4f, max %.4f" % (np.median(ce), np.percentile(ce, 99), ce.max()))


if __name__ == "__main__":
    main()

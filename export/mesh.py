"""Turn the C++ program's grids into a mesh: an OBJ with a color per vertex.

    python mesh.py <out_prefix> --grid 256 [--obj out.obj]

Marching cubes (scikit-image, BSD) at TripoSR's surface level, density 25, in TripoSR's coordinates:
the object fits in a cube of +-0.87. Triangles face outward. Only numpy and scikit-image are needed.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_prefix")
    ap.add_argument("--grid", type=int, default=256)
    ap.add_argument("--models", default=os.path.join(HERE, "..", "models"))
    ap.add_argument("--obj")
    a = ap.parse_args()
    from skimage.measure import marching_cubes
    info = json.load(open(os.path.join(a.models, "model.json")))
    n, r, level = a.grid, float(info["radius"]), float(info["density_threshold"])
    d = np.fromfile(a.out_prefix + "_density.bin", np.float32).reshape(n, n, n)
    c = np.fromfile(a.out_prefix + "_color.bin", np.float32).reshape(n, n, n, 3)
    verts, faces, _, _ = marching_cubes(d, level)
    ijk = np.clip(np.rint(verts).astype(int), 0, n - 1)
    colors = c[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    verts = verts * (2 * r / (n - 1)) - r                     # grid index -> TripoSR's coordinates
    a_, b_, c_ = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    if np.einsum("ij,ij->i", a_, np.cross(b_, c_)).sum() < 0:  # inside out: turn every triangle
        faces = faces[:, ::-1]
    path = a.obj or a.out_prefix + ".obj"
    with open(path, "w") as fh:
        for v, col in zip(verts, colors):
            fh.write("v %.6f %.6f %.6f %.4f %.4f %.4f\n" % (v[0], v[1], v[2], col[0], col[1], col[2]))
        for f in faces + 1:
            fh.write("f %d %d %d\n" % (f[0], f[1], f[2]))
    print("wrote %s: %d vertices, %d triangles" % (path, len(verts), len(faces)))


if __name__ == "__main__":
    main()

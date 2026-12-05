"""Turn a picture into the C++ program's input, the way TripoSR prepares one. No PyTorch.

    python prepare_image.py <picture> [--out ../out/rgb.bin] [--no-cut] [--ratio 0.85]

1. Cut the object out of its background with U²-Net (downloaded once, 176 MB, Apache-2.0), unless the
   picture already has a transparent background or --no-cut is given.
2. Crop to the object, pad it square and then to `ratio` of the frame (TripoSR's resize_foreground).
3. Put it on 50% gray and resize to 512 x 512.

Writes rgb.bin (1 x 512 x 512 x 3 float32, 0..1) and, next to it, rgb.png to look at.
"""
import argparse
import hashlib
import os
import urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 512
U2NET_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
U2NET_SHA256 = "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"
U2NET_SIZE = 320


def u2net_path(models):
    path = os.path.join(models, "u2net.onnx")
    if os.path.isfile(path):
        return path
    os.makedirs(models, exist_ok=True)
    print("downloading U²-Net:", U2NET_URL)
    tmp = path + ".part"
    urllib.request.urlretrieve(U2NET_URL, tmp)
    with open(tmp, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    if digest != U2NET_SHA256:
        os.remove(tmp)
        raise RuntimeError("u2net.onnx did not match its SHA-256 (%s)" % digest)
    os.replace(tmp, path)
    return path


def cut_out(rgb, models):
    """An RGBA picture: rgb with U²-Net's mask of the object as its alpha."""
    import onnxruntime as ort
    sess = ort.InferenceSession(u2net_path(models), providers=["CPUExecutionProvider"])
    a = np.asarray(rgb.resize((U2NET_SIZE, U2NET_SIZE), Image.LANCZOS), np.float32)
    a = a / max(float(a.max()), 1e-6)
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    pred = sess.run(None, {sess.get_inputs()[0].name: a.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
    mask = Image.fromarray(np.clip(pred * 255.0, 0, 255).astype(np.uint8), "L").resize(rgb.size, Image.LANCZOS)
    out = rgb.copy()
    out.putalpha(mask)
    return out


def resize_foreground(rgba, ratio):
    """Crop to the object, pad it square, then pad so it fills `ratio` of the frame
    (after TripoSR's tsr.utils.resize_foreground, MIT)."""
    a = np.asarray(rgba)
    ys, xs = np.where(a[..., 3] > 0)
    if len(ys) == 0:
        raise ValueError("no object found in the picture")
    fg = a[ys.min():ys.max(), xs.min():xs.max()]
    size = max(fg.shape[0], fg.shape[1])
    h0, w0 = (size - fg.shape[0]) // 2, (size - fg.shape[1]) // 2
    fg = np.pad(fg, ((h0, size - fg.shape[0] - h0), (w0, size - fg.shape[1] - w0), (0, 0)))
    new = int(size / ratio)
    p0 = (new - size) // 2
    return Image.fromarray(np.pad(fg, ((p0, new - size - p0), (p0, new - size - p0), (0, 0))))


def prepare(path, cut=True, ratio=0.85, models=None):
    """The 512 x 512 x 3 float32 array the encoder takes."""
    im = Image.open(path)
    has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    if has_alpha and np.asarray(im.convert("RGBA"))[..., 3].min() < 255:
        rgba = im.convert("RGBA")                      # already cut out: use it as it is
    elif cut:
        rgba = cut_out(im.convert("RGB"), models or os.path.join(HERE, "..", "models"))
    else:
        rgba = im.convert("RGBA")
    rgba = resize_foreground(rgba, ratio)
    a = np.asarray(rgba, np.float32) / 255.0
    rgb = a[..., :3] * a[..., 3:4] + 0.5 * (1.0 - a[..., 3:4])
    img = Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8))
    img = img.resize((SIZE, SIZE), Image.BILINEAR)    # PIL's bilinear is antialiased, like TripoSR's
    return np.asarray(img, np.float32) / 255.0, img


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("picture")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out", "rgb.bin"))
    ap.add_argument("--no-cut", action="store_true", help="the picture is already on a plain background")
    ap.add_argument("--ratio", type=float, default=0.85, help="how much of the frame the object fills")
    ap.add_argument("--models", default=os.path.join(HERE, "..", "models"))
    a = ap.parse_args()
    rgb, img = prepare(a.picture, cut=not a.no_cut, ratio=a.ratio, models=a.models)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rgb[None].astype(np.float32).tofile(a.out)
    img.save(os.path.splitext(a.out)[0] + ".png")
    print("wrote", os.path.abspath(a.out), rgb.shape)


if __name__ == "__main__":
    main()

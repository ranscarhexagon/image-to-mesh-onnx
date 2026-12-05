"""Gather the exported models into a folder to upload as a GitHub release.

    python release.py [--models ../models] [--out ../release] [--tag models-v1] [--allow-dirty]

Writes, in --out: the five model files, LICENSE-TripoSR.txt, SHA256SUMS and RELEASE_NOTES.md (the
release's description). Refuses models exported from a working tree with changes, since no commit
could then say what made them; --allow-dirty is for trying it out. Never change a published tag's
files: a new export gets a new tag.
"""
import argparse
import hashlib
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = ["encoder.onnx", "encoder.onnx.data", "query.onnx", "query.onnx.data", "model.json"]

LICENSE_HEADER = """\
encoder.onnx, encoder.onnx.data, query.onnx and query.onnx.data are TripoSR's weights
(huggingface.co/stabilityai/TripoSR, revision {rev}), converted to ONNX by image-to-mesh-onnx.
TripoSR's license, which covers them, follows. The model card says the model was trained on a curated
subset of Objaverse (CC-BY) and asks that it not be used to make harmful or infringing content.

"""


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def notes(tag, info, rows):
    src = info["source"]
    lines = [
        "TripoSR's weights in ONNX, for image-to-mesh-onnx: a float16 image encoder and a "
        "float32 query model, run with ONNX Runtime's CUDA provider.",
        "",
        "| File | Size | SHA-256 |",
        "|---|---|---|",
    ]
    lines += ["| `%s` | %s | `%s` |" % (name, size_text(size), digest) for name, size, digest in rows]
    lines += [
        "",
        "Keep each `.onnx` file next to its `.onnx.data`: the first refers to the second by name.",
        "",
        "| | |",
        "|---|---|",
        "| Exported by | `%s` |" % src["exporter"],
        "| TripoSR | `%s` (MIT) |" % src["triposr"],
        "| DINO | `%s` (Apache-2.0) |" % src["dino"],
        "| PyTorch, ONNX opset | %s, %s |" % (src["torch"], src["opset"]),
        "| Input | %s |" % info["inputs"]["encoder"],
        "| Surface | density %g, inside a cube of +-%g |" % (info["density_threshold"], info["radius"]),
        "",
        "License: TripoSR's MIT license, in `LICENSE-TripoSR.txt`. Tag: `%s`." % tag,
        "",
    ]
    return "\n".join(lines)


def size_text(n):
    return "%.1f MB" % (n / 1e6) if n >= 1e6 else "%.1f kB" % (n / 1e3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=os.path.join(HERE, "..", "models"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "release"))
    ap.add_argument("--tag", default="models-v1")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    models, out = os.path.abspath(a.models), os.path.abspath(a.out)
    for name in MODEL_FILES:
        if not os.path.isfile(os.path.join(models, name)):
            raise SystemExit("%s is missing: run export_onnx.py first" % os.path.join(models, name))
    with open(os.path.join(models, "model.json")) as fh:
        info = json.load(fh)
    exporter = info.get("source", {}).get("exporter", "unknown")
    if (exporter.endswith("-dirty") or exporter.endswith("@unknown")) and not a.allow_dirty:
        raise SystemExit("the models were exported by %s: commit, export again, then release" % exporter)

    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    rows = []
    for name in MODEL_FILES:
        src, dst = os.path.join(models, name), os.path.join(out, name)
        shutil.copyfile(src, dst)
        digest = sha256(dst)
        if digest != sha256(src):
            raise SystemExit("%s changed while it was copied" % name)
        rows.append((name, os.path.getsize(dst), digest))

    rev = info["source"]["triposr"].split("@")[-1]
    with open(os.path.join(HERE, "tsr", "LICENSE")) as fh:
        mit = fh.read()
    with open(os.path.join(out, "LICENSE-TripoSR.txt"), "w", newline="\n") as fh:
        fh.write(LICENSE_HEADER.format(rev=rev) + mit)
    rows.append(("LICENSE-TripoSR.txt", os.path.getsize(os.path.join(out, "LICENSE-TripoSR.txt")),
                 sha256(os.path.join(out, "LICENSE-TripoSR.txt"))))

    with open(os.path.join(out, "SHA256SUMS"), "w", newline="\n") as fh:
        fh.writelines("%s  %s\n" % (digest, name) for name, _, digest in rows)
    with open(os.path.join(out, "RELEASE_NOTES.md"), "w", newline="\n", encoding="utf-8") as fh:
        fh.write(notes(a.tag, info, rows))
    for name, size, digest in rows:
        print("%12s  %s  %s" % (size_text(size), digest, name))
    dirty = exporter.endswith(("-dirty", "@unknown"))
    print("\nwrote %s for tag %s%s" % (out, a.tag, "; NOT FOR UPLOAD: exported by " + exporter if dirty else ""))


if __name__ == "__main__":
    main()

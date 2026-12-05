# image-to-mesh-onnx

Single image to 3D mesh with ONNX Runtime on CUDA, from C++. No Python or PyTorch at run time.
Uses [TripoSR](https://github.com/VAST-AI-Research/TripoSR) (MIT).

**Experimental.** Windows x64 and NVIDIA GPUs only, for now.

## What is here

| Folder | What it does | Needs |
|---|---|---|
| `export/` | Exports TripoSR to two ONNX models, once | Python, PyTorch, a CUDA GPU |
| `cpp/` | `image_to_mesh_onnx`: a prepared picture in, density and color grids out | ONNX Runtime, CUDA 13, cuDNN 9 |
| `export/prepare_image.py` | Cuts the object out of a picture and prepares the program's input | Python, ONNX Runtime (no PyTorch) |
| `export/mesh.py` | Turns the grids into an OBJ with a color per vertex | Python, scikit-image |
| `export/check.py` | Compares the program's grids with PyTorch's | The export's packages |

TripoSR runs in two parts, and the export keeps them apart:

- **encoder.onnx**, `rgb` float32 [1, 512, 512, 3] → `triplane` float32 [3, 40, 64, 64]. Its weights are
  float16 (837 MB): twice as fast as float32, and the grids barely change.
- **query.onnx**, `positions` float32 [N, 3] and `triplane` → `density` [N] and `color` [N, 3]. Float32,
  because float16 makes it slower, not faster, on ONNX Runtime's CUDA provider.

`models/model.json` records the sizes, the surface level (density 25), the cube the object fits in
(±0.87) and the exact model revisions.

## Requirements

- Windows x64 with an NVIDIA GPU and driver 580 or newer (for CUDA 13).
- Visual Studio 2022 and CMake 3.20 or newer, for the program.
- Python 3.10–3.13 for the scripts.
- CUDA 13 and cuDNN 9 DLLs. They are not part of ONNX Runtime. The simplest way to get them is
  pip's: `pip install onnxruntime-gpu[cuda,cudnn]==1.32.0` puts them in the environment's
  `site-packages/nvidia/cu13/bin/x86_64` and `site-packages/nvidia/cudnn/bin`. NVIDIA's CUDA Toolkit
  and cuDNN installers work too.

## Steps

```bat
rem 1. Python environment, for the export and the scripts
python -m venv .venv
.venv\Scripts\pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r export\requirements.txt

rem 2. Export (downloads TripoSR's weights from Hugging Face, about 1.7 GB; writes models\)
cd export
..\.venv\Scripts\python export_onnx.py

rem 3. Prepare a picture (downloads U²-Net, 176 MB, the first time it cuts a background out)
..\.venv\Scripts\python prepare_image.py my_picture.jpg --out ..\out\rgb.bin

rem 4. Build and run the program (CMake downloads ONNX Runtime 1.32.0 from NuGet and checks its hash)
cd ..\cpp
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
set NV=..\.venv\Lib\site-packages\nvidia
build\Release\image_to_mesh_onnx.exe --models ..\models --input ..\out\rgb.bin --out ..\out\rgb ^
    --grid 256 --cuda-dir %NV%\cu13\bin\x86_64 --cuda-dir %NV%\cudnn\bin

rem 5. Mesh: writes ..\out\rgb.obj
cd ..\export
..\.venv\Scripts\python mesh.py ..\out\rgb --grid 256

rem Optional: compare with PyTorch (run the program with --grid 128 first)
..\.venv\Scripts\python check.py ..\out\rgb.bin ..\out\rgb --grid 128
```

The program's options:

| Option | Meaning |
|---|---|
| `--models <dir>` | The export's folder: `encoder.onnx`, `query.onnx`, `model.json` |
| `--input <file>` | 1 × 512 × 512 × 3 float32, 0..1, as `prepare_image.py` writes it |
| `--out <prefix>` | Writes `<prefix>_density.bin` (grid³ float32) and `<prefix>_color.bin` (grid³ × 3 float32) |
| `--grid <n>` | Points along each side of the cube, default 256. x varies slowest, z fastest |
| `--tf32 0\|1` | TensorFloat-32 on the GPU, default 1. Off is slower and a little closer to PyTorch |
| `--cuda-dir <dir>` | A folder of CUDA or cuDNN DLLs to put first on PATH. Repeat as needed |

ONNX Runtime's own DLLs are copied next to the program by the build. Keep them there: Windows 11 has
an older `onnxruntime.dll` in System32, which would otherwise be loaded first.

## Measured

On an NVIDIA RTX 5000 Ada Generation Laptop GPU, 256³ grid, warm (a cold run's first encoder call
adds about 0.4 s of cuDNN setup):

| | Encoder | Density and color, 256³ | Grid points on the other side of the surface from PyTorch float32 |
|---|---|---|---|
| PyTorch float32 | 0.29 s | 0.68 s | — |
| This program | 0.14 s | 1.3–1.4 s | about 0.1 % of the inside points |

Loading the two models takes 0.7–0.9 s. On disk: the models, 0.84 GB; ONNX Runtime, 0.2 GB; CUDA and
cuDNN, about 1.0 GB. PyTorch with CUDA is about 4 GB.

## Limitations

- NVIDIA and CUDA only. There is no CPU or DirectML path yet.
- The mesh is made in Python (`mesh.py`); a marching cubes in the program is still to come.
- `mesh.py` gives each vertex the color of its nearest grid point. Asking the query model at the
  vertices themselves would be sharper.
- Picture preparation is in Python (`prepare_image.py`), though it needs no PyTorch.
- TripoSR makes one object, seen from the front, on a plain background. It guesses the back.

## Releasing the models

The models are published as GitHub release assets, so a program can download them without exporting
them itself. The export is byte-for-byte repeatable: the same commit and package versions give the
same files.

1. Commit, then export from the clean working tree: `model.json` records the commit.
2. `python release.py --tag models-v<n>` gathers `release\`: the five model files,
   `LICENSE-TripoSR.txt`, `SHA256SUMS` and `RELEASE_NOTES.md`. It refuses models exported from a
   working tree with changes.
3. Create the release with that tag, `RELEASE_NOTES.md` as its description and every file in
   `release\` except the notes as its assets. For example:
   `gh release create models-v1 --title "Models v1" --notes-file release\RELEASE_NOTES.md release\*.onnx release\*.data release\model.json release\LICENSE-TripoSR.txt release\SHA256SUMS`

A published tag's files never change: programs pin them by SHA-256. A new export gets a new tag.

## Licenses

This repository is MIT (see `LICENSE`). It downloads, and does not contain, TripoSR's weights, DINO's
configuration, U²-Net and ONNX Runtime. `export/tsr` is TripoSR's MIT code, trimmed; see
`export/tsr/UPSTREAM.md`. See `THIRD_PARTY_NOTICES.md` for each one's terms.

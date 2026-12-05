# tsr: TripoSR's model code, trimmed

- **Source:** https://github.com/VAST-AI-Research/TripoSR, commit `107cefd` (the `tsr/` package)
- **License:** MIT, Copyright (c) 2024 Tripo AI & Stability AI. See `LICENSE` in this folder.
- **The weights** are not here. `export_onnx.py` downloads them from
  https://huggingface.co/stabilityai/TripoSR at revision `5b521936b01fbe1890f6f9baed0254ab6351c04a`.
  They are MIT too. The model card says they were trained on a curated CC-BY subset of Objaverse.

## Why it is copied here

TripoSR is not published on PyPI and has no `setup.py`, so pip cannot install it. It is only used to
export the model; nothing here runs at inference time.

## What was changed

Only cuts, which drop dependencies the export does not need. No model code was changed.

| File | Change | Why |
|---|---|---|
| `bake_texture.py` | removed | Texture baking needs moderngl and xatlas |
| `models/isosurface.py` | removed | It needs torchmcubes (MPL-2.0, compiled). This repo meshes the density grid itself |
| `system.py` | removed `import trimesh`, the isosurface import, `isosurface_helper`, `set_marching_cubes_resolution` and `extract_mesh` | The same |
| `utils.py` | removed `import imageio`, `import rembg`, `import trimesh`, `remove_background`, `save_video` and `to_gradio_3d_orientation` | `prepare_image.py` cuts the background out with U²-Net itself; there are no videos |
| `models/tokenizers/image.py` | reads DINO's `config.json` from a local folder when given one, else from Hugging Face as before | So the export can work from downloaded files |

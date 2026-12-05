# Third-party notices

What this repository uses, contains or downloads, and under which terms.

| Component | Used for | Where it comes from | License |
|---|---|---|---|
| TripoSR code | Exporting the model | Copied, trimmed, in `export/tsr` (commit `107cefd`) | MIT, Copyright (c) 2024 Tripo AI & Stability AI |
| TripoSR weights | The models | Downloaded: huggingface.co/stabilityai/TripoSR, revision `5b52193` | MIT |
| DINO ViT-B/16 configuration | Building TripoSR's image encoder | Downloaded: huggingface.co/facebook/dino-vitb16, revision `f205d5d` | Apache-2.0 |
| U²-Net (`u2net.onnx`) | Cutting the object out of a picture | Downloaded: rembg's v0.0.0 release, checked by SHA-256 | Apache-2.0 |
| ONNX Runtime 1.32.0 (with its CUDA provider) | Running the models | Downloaded by CMake from NuGet, checked by SHA-256 | MIT, Copyright (c) Microsoft Corporation |
| NVIDIA CUDA 13 and cuDNN 9 runtime | ONNX Runtime's CUDA provider | Installed by the user (pip or NVIDIA) | NVIDIA's license agreements |
| PyTorch | Exporting and checking only | pip | BSD-3-Clause |
| transformers, huggingface_hub | Exporting only | pip | Apache-2.0 |
| omegaconf | Exporting only | pip | BSD-3-Clause |
| einops | Exporting only | pip | MIT |
| onnx, onnxscript | Exporting only | pip | Apache-2.0, MIT |
| NumPy, Pillow, scikit-image | The scripts | pip | BSD-3-Clause, MIT-CMU, BSD-3-Clause |

## About TripoSR's weights

TripoSR's model card says the model was trained on a curated subset of Objaverse, whose objects
are licensed CC-BY. The card also asks that the model not be used to make content that is harmful,
offensive or infringes others' rights. Please respect that.

## About the exported models

The ONNX files that `export_onnx.py` writes are TripoSR's weights in another format. They are
covered by TripoSR's MIT license; keep its notice with them when you pass them on.

## About NVIDIA's DLLs

CUDA and cuDNN are not open source. Anyone who ships them with a program must follow NVIDIA's
redistribution terms: see the CUDA Toolkit EULA and the cuDNN license agreement.

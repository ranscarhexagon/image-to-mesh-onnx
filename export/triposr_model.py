"""TripoSR at pinned revisions, and the two halves this repo exports: the encoder (picture -> triplanes)
and the query (points + triplanes -> density and color)."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                     # for tsr/

TRIPOSR_REPO = "stabilityai/TripoSR"
TRIPOSR_REV = "5b521936b01fbe1890f6f9baed0254ab6351c04a"      # MIT
DINO_REPO = "facebook/dino-vitb16"
DINO_REV = "f205d5d8e640a89a2b8ef0369670dfc37cc07fc2"         # Apache-2.0; only its config.json is used
IMAGE_SIZE = 512
DENSITY_THRESHOLD = 25.0                     # TripoSR's own surface level


def download():
    """(config.yaml, model.ckpt, DINO's folder): from Hugging Face's cache, downloading them once."""
    from huggingface_hub import hf_hub_download
    config = hf_hub_download(TRIPOSR_REPO, "config.yaml", revision=TRIPOSR_REV)
    ckpt = hf_hub_download(TRIPOSR_REPO, "model.ckpt", revision=TRIPOSR_REV)
    dino = os.path.dirname(hf_hub_download(DINO_REPO, "config.json", revision=DINO_REV))
    return config, ckpt, dino


def load(device="cuda"):
    """TripoSR in eval mode, float32, on device."""
    from omegaconf import OmegaConf
    from tsr.system import TSR
    config, ckpt, dino = download()
    cfg = OmegaConf.load(config)
    OmegaConf.resolve(cfg)
    cfg.image_tokenizer.pretrained_model_name_or_path = dino      # the DINO weights are inside model.ckpt
    m = TSR(cfg)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    m.renderer.set_chunk_size(0)
    return m.to(device).eval()


class Encoder(torch.nn.Module):
    """rgb (1, 512, 512, 3), floats 0..1, the object centered on gray -> triplanes (3, C, H, W).
    half=True: half-precision weights and math, float32 in and out."""

    def __init__(self, m, half=False):
        super().__init__()
        self.m, self.half_ = m, half

    def forward(self, rgb):
        m = self.m
        x = rgb.half() if self.half_ else rgb
        tokens_in = m.image_tokenizer(x.permute(0, 3, 1, 2)[:, None])                 # B Nv C Nt
        tokens_in = tokens_in.permute(0, 1, 3, 2).reshape(1, -1, tokens_in.shape[2])   # B (Nv Nt) C
        tokens = m.backbone(m.tokenizer(1), encoder_hidden_states=tokens_in)
        code = m.post_processor(m.tokenizer.detokenize(tokens))[0]
        return code.float() if self.half_ else code


class Query(torch.nn.Module):
    """positions (N, 3) in (-radius, radius) and triplanes (3, C, H, W) -> density (N), color (N, 3) in 0..1.
    Float32: its weights are tiny, and ONNX Runtime has no fast half-precision GridSample on CUDA."""

    def __init__(self, m):
        super().__init__()
        self.decoder = m.decoder
        self.radius = float(m.renderer.cfg.radius)
        self.bias = float(m.renderer.cfg.density_bias)

    def forward(self, positions, triplane):
        x = positions / self.radius                                                    # -> (-1, 1)
        idx = torch.stack((x[:, [0, 1]], x[:, [0, 2]], x[:, [1, 2]]), dim=0)[:, None]  # 3 1 N 2
        out = torch.nn.functional.grid_sample(triplane, idx, align_corners=False, mode="bilinear")
        out = out[:, :, 0, :].permute(2, 0, 1).reshape(positions.shape[0], -1)          # N (3 C)
        net = self.decoder(out)
        return torch.exp(net["density"][:, 0] + self.bias), torch.sigmoid(net["features"])


def grid_points(n, radius, device="cpu"):
    """n^3 points over (-radius, radius), x slowest and z fastest: the order the C++ program uses."""
    lin = torch.linspace(-radius, radius, n, device=device)
    return torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), -1).reshape(-1, 3)

"""Projected intermediate patch tokens from official OpenAI CLIP ViTs."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def configure_backend_precision(precision=None):
    """Apply the declared process-wide Torch precision policy before loading a model."""
    precision = {} if precision is None else precision
    matmul = precision.get("cuda_matmul_allow_tf32", False)
    cudnn = precision.get("cudnn_allow_tf32", True)
    if not isinstance(matmul, bool) or not isinstance(cudnn, bool):
        raise ValueError("TF32 precision options must be booleans")
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = cudnn


class GenericClassCenterClip:
    """Load a pinned OpenAI CLIP ViT and expose normalized patch embeddings."""

    def __init__(self, root, specification, device="cuda:0", precision=None):
        configure_backend_precision(precision)
        from ._vendor.clip_model import build_model

        checkpoint = Path(specification["checkpoint"]).expanduser().resolve()
        actual = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if actual != specification["sha256"]:
            raise ValueError(f"CLIP checksum mismatch for {checkpoint}: {actual}")
        # Identical pinned-JIT -> official build_model path used by clip.load(jit=False).
        # No tokenizer or torchvision preprocessing is imported: this method uses prepare().
        scripted = torch.jit.load(str(checkpoint), map_location="cpu").eval()
        self.model = build_model(scripted.state_dict()).to(device)
        del scripted
        self.model = self.model.float().eval().requires_grad_(False)
        self.device = device
        self.input_resolution = int(self.model.visual.input_resolution)
        self.patch_size = int(self.model.visual.conv1.kernel_size[0])
        self.patch_grid = self.input_resolution // self.patch_size
        self.depth = len(self.model.visual.transformer.resblocks)
        self.embedding_dim = int(self.model.visual.proj.shape[1])
        expected = {
            "transformer_depth": self.depth,
            "patch_size": self.patch_size,
            "patch_grid": self.patch_grid,
            "embedding_dim": self.embedding_dim,
        }
        for key, value in expected.items():
            if int(specification[key]) != value:
                raise ValueError(f"Architecture mismatch for {key}: {specification[key]} != {value}")
        if self.input_resolution != 224:
            raise ValueError(f"Only the frozen 224px protocol is supported, got {self.input_resolution}")
        self.mean = torch.tensor(
            [0.48145466, 0.4578275, 0.40821073], device=device
        )[None, :, None, None]
        self.std = torch.tensor(
            [0.26862954, 0.26130258, 0.27577711], device=device
        )[None, :, None, None]
        self.max_reference_error = 0.0

    @staticmethod
    def resize(image):
        image = image if isinstance(image, Image.Image) else Image.fromarray(image)
        return np.asarray(
            image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8
        )

    def prepare(self, images):
        array = np.stack([self.resize(image) for image in images])
        x = torch.from_numpy(array.copy()).permute(0, 3, 1, 2).to(
            self.device, dtype=torch.float32
        ) / 255.0
        return (x - self.mean) / self.std

    def initial_tokens(self, x):
        visual = self.model.visual
        z = visual.conv1(x).reshape(x.shape[0], visual.conv1.out_channels, -1).permute(0, 2, 1)
        cls = visual.class_embedding.to(z.dtype) + torch.zeros(
            z.shape[0], 1, z.shape[-1], dtype=z.dtype, device=z.device
        )
        z = torch.cat([cls, z], dim=1)
        return visual.ln_pre(z + visual.positional_embedding.to(z.dtype)).permute(1, 0, 2)

    @staticmethod
    def block_forward(block, z):
        q = block.ln_1(z)
        attended, _ = block.attn(q, q, q, need_weights=False, attn_mask=None)
        z = z + attended
        return z + block.mlp(block.ln_2(z))

    def project(self, z):
        visual = self.model.visual
        projected = visual.ln_post(z.permute(1, 0, 2))
        if visual.proj is not None:
            projected = projected @ visual.proj
        return projected / projected.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    @torch.no_grad()
    def layer_patches_batch(self, images, layer):
        if not images:
            return np.empty(
                (0, self.patch_grid ** 2, self.embedding_dim), dtype=np.float16
            )
        layer = int(layer)
        if not 1 <= layer <= self.depth:
            raise ValueError(f"Layer {layer} outside 1..{self.depth}")
        x = self.prepare(images)
        z = self.initial_tokens(x)
        captured = None
        for index, block in enumerate(self.model.visual.transformer.resblocks, start=1):
            z = self.block_forward(block, z)
            if index == layer:
                captured = self.project(z)[:, 1:].detach().cpu().numpy().astype(np.float16)
        reference = self.model.encode_image(x).float()
        reference /= reference.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        error = float((self.project(z)[:, 0] - reference).abs().max().item())
        self.max_reference_error = max(self.max_reference_error, error)
        if error > 2e-5:
            raise RuntimeError(f"Manual ViT forward differs from encode_image: {error}")
        return captured

    @torch.no_grad()
    def forward_to_layer(self, tensor, layer):
        """CUDA timing path returning projected patch tokens without CPU transfer."""
        z = self.initial_tokens(tensor)
        for index, block in enumerate(self.model.visual.transformer.resblocks, start=1):
            z = self.block_forward(block, z)
            if index == int(layer):
                return self.project(z)[:, 1:]
        raise ValueError(layer)

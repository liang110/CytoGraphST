"""Concentric three-scale (32, 112 and 448 um) Phikon-v2 visual feature extraction."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cytographst.data.nuclei_morph import extract_stain_od_from_crops


class PhikonV2Extractor(nn.Module):
    """Extract 1,024-dimensional Phikon-v2 CLS embeddings with optional BF16 inference on CUDA.

    The study used owkin/phikon-v2 at revision 2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd.
    Pass that commit as revision to select the study weights.
    """

    def __init__(
        self, repo_id: str = "owkin/phikon-v2", device: str = "cuda", *, revision: str | None = None
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.input_size = 224
        self.model = AutoModel.from_pretrained(repo_id, revision=revision).eval().to(self.device)
        self.register_buffer(
            "_mean",
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            persistent=False,
        )

    @torch.inference_mode()
    def encode_rgb_batch(self, crops_rgb: np.ndarray, use_bf16: bool = True) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(crops_rgb)).to(self.device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        if x.shape[-2] != self.input_size or x.shape[-1] != self.input_size:
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        x = (x - self._mean) / self._std
        amp_dtype = torch.bfloat16 if (use_bf16 and self.device.type == "cuda") else torch.float32
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_bf16):
            feats = self.model(pixel_values=x).last_hidden_state[:, 0, :]
        return feats.float().cpu().numpy().astype(np.float16)


class SlideImageReader:
    """Read TIFF or OME-TIFF crops in physical coordinates and pad each RGB channel with 240."""

    def __init__(self, image_path: str | Path, mpp: float = 0.2125) -> None:
        import tifffile

        self.image_path = Path(image_path)
        self.mpp = float(mpp)
        with tifffile.TiffFile(str(self.image_path)) as tif:
            arr = tif.series[0].levels[0].asarray()
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.transpose(arr[:3], (1, 2, 0))
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        self._rgb = np.ascontiguousarray(arr, dtype=np.uint8)
        self.height, self.width = self._rgb.shape[:2]

    def crop_um(self, cx_um: float, cy_um: float, fov_um: float, target_px: int = 224) -> np.ndarray:
        half_px = max(int(round(0.5 * fov_um / self.mpp)), 1)
        box_px = half_px * 2
        x0 = int(round(cx_um / self.mpp)) - half_px
        y0 = int(round(cy_um / self.mpp)) - half_px
        x1, y1 = x0 + box_px, y0 + box_px

        canvas = np.full((box_px, box_px, 3), 240, dtype=np.uint8)
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x1, self.width), min(y1, self.height)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self._rgb[sy0:sy1, sx0:sx1]
        if box_px != target_px:
            from PIL import Image

            canvas = np.asarray(Image.fromarray(canvas).resize((target_px, target_px), Image.Resampling.BILINEAR))
        return canvas


def extract_triscale_phikon_features(
    image_path: str | Path,
    coords_um: np.ndarray,
    *,
    mpp: float = 0.2125,
    fovs_um: tuple[float, float, float] = (32.0, 112.0, 448.0),
    batch_size: int = 64,
    repo_id: str = "owkin/phikon-v2",
    device: str = "cuda",
    revision: str | None = None,
) -> dict[str, np.ndarray]:
    """Extract concentric 32, 112 and 448 um Phikon-v2 embeddings and 5D H&E stain statistics."""
    reader = SlideImageReader(image_path, mpp=mpp)
    encoder = PhikonV2Extractor(repo_id=repo_id, device=device, revision=revision)
    n = len(coords_um)
    feats = [np.zeros((n, 1024), dtype=np.float16) for _ in range(3)]
    stain_5d = np.zeros((n, 5), dtype=np.float32)

    for st in range(0, n, batch_size):
        en = min(st + batch_size, n)
        pts = coords_um[st:en]
        for s_idx, fov in enumerate(fovs_um):
            crops = np.stack([reader.crop_um(float(x), float(y), fov) for x, y in pts], axis=0)
            if s_idx == 0:
                stain_5d[st:en] = extract_stain_od_from_crops(crops)
            feats[s_idx][st:en] = encoder.encode_rgb_batch(crops)

    return {
        "feat_cell": feats[0],
        "feat_niche": feats[1],
        "feat_macro": feats[2],
        "stain_5d": stain_5d,
    }

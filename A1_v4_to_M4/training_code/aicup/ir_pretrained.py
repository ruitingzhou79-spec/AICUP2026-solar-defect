"""Frozen local pretrained vision features for RGB module crops.

Input crops retain their existing information: resizing 64x32 to 112x112 does
not recover high-resolution pixels. No dataset labels or fitted normalisation
statistics enter the encoder. Model downloads and remote code are disabled.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch


DEFAULT_MODEL_DIR = (Path.home() / ".cache/huggingface/hub/models--facebook--dinov2-small/snapshots/"
                     "ed25f3a31f01632728cabb09d1542f84ab7b0056")
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)
FEATURE_DIM = 768
MOBILENET_WEIGHTS = Path(__file__).resolve().parents[1] / ".runtime/ir_pretrained/mobilenet_v3_small-047dcff4.pth"


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_images(images):
    if not isinstance(images, np.ndarray) or images.dtype != np.uint8:
        raise ValueError("Images must be a uint8 NumPy array; implicit range conversion is forbidden")
    if images.ndim != 4 or images.shape[-1] != 3 or min(images.shape[1:3]) < 2:
        raise ValueError("Expected RGB images with shape (N, H>=2, W>=2, 3)")


def image_array_sha256(images):
    validate_images(images)
    contiguous = np.ascontiguousarray(images)
    h = hashlib.sha256(str((contiguous.shape, contiguous.dtype.str)).encode("ascii"))
    h.update(memoryview(contiguous).cast("B"))
    return h.hexdigest()


def palette_images(images, name):
    """Apply a fixed synthetic palette only to grayscale crops; retain real RGB."""
    validate_images(images)
    if name == "original":
        return images
    if name not in ("inferno", "magma"):
        raise ValueError(f"Unsupported palette: {name}")
    result = images.copy()
    gray_rows = (images.max(3).astype(np.int16) - images.min(3).astype(np.int16)).mean((1, 2)) < 3.825
    if gray_rows.any():
        selected = images[gray_rows]
        gray = np.rint(selected.astype(np.float32).mean(3)).astype(np.uint8)
        cmap = cv2.COLORMAP_INFERNO if name == "inferno" else cv2.COLORMAP_MAGMA
        lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cmap)[:, 0, ::-1]
        colored = lut[gray].copy()
        colored[selected.max(3) <= 5] = 0
        result[gray_rows] = colored
    return result


class FrozenEncoder:
    def __init__(self, model_dir=None, *, backbone="dinov2_small", size=None, batch=32, device="cpu", threads=4):
        if backbone not in ("dinov2_small", "mobilenet_v3_small"):
            raise ValueError("Backbone must be dinov2_small or mobilenet_v3_small")
        size = (112 if backbone == "dinov2_small" else 128) if size is None else size
        if isinstance(size, bool) or not isinstance(size, int) or size < 14:
            raise ValueError("Encoder size must be an integer >=14")
        if backbone == "dinov2_small" and size % 14:
            raise ValueError("DINOv2 size must be a multiple of its 14-pixel patch size")
        if min(batch, threads) <= 0:
            raise ValueError("Batch size and CPU threads must be positive")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        torch.set_num_threads(threads)
        self.device, self.size, self.batch, self.backbone = torch.device(device), size, batch, backbone
        if backbone == "dinov2_small":
            model_dir = Path(model_dir or DEFAULT_MODEL_DIR).resolve()
            weights, config = model_dir / "model.safetensors", model_dir / "config.json"
            if not weights.is_file() or not config.is_file():
                raise FileNotFoundError(f"Local DINOv2 config.json and model.safetensors required: {model_dir}")
            import transformers
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True,
                trust_remote_code=False, use_safetensors=True).to(self.device).eval()
            if self.model.config.model_type != "dinov2" or self.model.config.hidden_size != 384 or self.model.config.patch_size != 14:
                raise ValueError("This encoder requires the 384-dimensional DINOv2-small/14 backbone")
            self.feature_dim = FEATURE_DIM
            identity = {"encoder": "facebook/dinov2-small", "feature": "concat(last_hidden_state.CLS, mean_patch_tokens)",
                        "config_sha256": sha256_file(config), "transformers_version": transformers.__version__}
        else:
            weights = Path(model_dir or MOBILENET_WEIGHTS).resolve()
            if not weights.is_file():
                raise FileNotFoundError(f"Local pretrained MobileNetV3-small weights required: {weights}")
            weights_hash = sha256_file(weights)
            if not weights_hash.startswith("047dcff4"):
                raise ValueError("Expected torchvision MobileNetV3-small ImageNet1K_V1 weights with SHA256 prefix 047dcff4")
            import torchvision
            from torchvision.models import mobilenet_v3_small

            full_model = mobilenet_v3_small(weights=None)
            full_model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
            self.model = full_model.features.to(self.device).eval()
            self.feature_dim = 576
            identity = {"encoder": "torchvision/mobilenet_v3_small/IMAGENET1K_V1",
                        "feature": "adaptive_average_pool(final_features)", "torchvision_version": torchvision.__version__}
        self.model.requires_grad_(False)
        self.metadata = {
            **identity, "backbone": backbone, "feature_dim": self.feature_dim, "dtype": "float32", "frozen": True,
            "model_sha256": sha256_file(weights),
            "resize": [size, size], "interpolation": "opencv.INTER_AREA", "input": "uint8 NHWC RGB",
            "mean": MEAN.tolist(), "std": STD.tolist(), "batch": batch, "threads": threads,
            "device": str(self.device), "torch_version": str(torch.__version__),
            "downloads_allowed": False,
            "source_resolution_note": "Existing 64x32 crops are resized; no additional image detail is recovered.",
        }

    @torch.inference_mode()
    def encode(self, images):
        validate_images(images)
        self.model.eval()
        result = np.empty((len(images), self.feature_dim), np.float32)
        for start in range(0, len(images), self.batch):
            stop = min(start + self.batch, len(images))
            resized = np.stack([cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA)
                                for image in images[start:stop]]).astype(np.float32) / 255.0
            normalized = np.ascontiguousarray(((resized - MEAN) / STD).transpose(0, 3, 1, 2))
            x = torch.from_numpy(normalized).to(self.device)
            if self.backbone == "dinov2_small":
                hidden = self.model(pixel_values=x).last_hidden_state
                vectors = torch.cat((hidden[:, 0], hidden[:, 1:].mean(1)), dim=1)
            else:
                vectors = torch.nn.functional.adaptive_avg_pool2d(self.model(x), (1, 1)).flatten(1)
            values = vectors.float().cpu().numpy()
            if values.shape != (stop - start, self.feature_dim) or not np.isfinite(values).all():
                raise RuntimeError("Backbone produced invalid features")
            result[start:stop] = values
        return result

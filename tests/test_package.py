"""Checks that need no checkpoint: what importing MolScribe pulls in, and its image preprocessing."""
import subprocess
import sys
import warnings

import numpy as np
import pytest

from conftest import ROOT


def test_inference_imports_no_training_libraries():
    code = (
        "import sys, molscribe; "
        "heavy = [m for m in ('albumentations', 'onmt', 'matplotlib', 'pandas', 'timm', 'scipy', 'transformers') "
        "if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_sources_compile_without_warnings():
    for path in list((ROOT / "molscribe").rglob("*.py")) + [ROOT / "train.py", ROOT / "evaluate.py", ROOT / "predict.py"]:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_inference_transform():
    import torch
    from molscribe.transforms import InferenceTransform, crop_white

    img = np.full((300, 400, 3), 255, np.uint8)
    img[100:150, 120:220] = 0
    assert crop_white(img, pad=5).shape == (60, 110, 3)
    x = InferenceTransform(384)(img)
    assert x.shape == (3, 384, 384) and x.dtype == torch.float32
    # white maps to (1 - mean) / std on every channel
    assert torch.allclose(x[:, 0, 0], torch.tensor([(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]))


def test_swin_encoder_builds_without_timm():
    from molscribe.transformer.swin_transformer import create_swin_model

    model = create_swin_model("swin_base")
    assert model.num_features == 1024


class _Args:
    encoder = "swin_base"
    use_checkpoint = True


def test_encoder_trains_with_activation_checkpointing():
    """One backward pass through the Swin encoder with checkpointing on, as train.py runs it."""
    import torch
    from molscribe.model import Encoder

    torch.manual_seed(0)
    enc = Encoder(_Args()).train()
    features, _ = enc(torch.randn(1, 3, 384, 384))
    assert features.shape == (1, 144, 1024)
    features.mean().backward()
    assert enc.transformer.patch_embed.proj.weight.grad is not None


def test_training_transforms():
    pytest.importorskip("albumentations")
    import albumentations as A
    from molscribe.augment import CropWhite, PadWhite
    from molscribe.dataset import get_transforms

    img = np.full((300, 400, 3), 255, np.uint8)
    img[100:150, 120:220] = 0
    params = A.KeypointParams(format="xy", remove_invisible=False)
    r = A.Compose([CropWhite(pad=5)], keypoint_params=params)(image=img, keypoints=[(130.0, 110.0)])
    assert r["image"].shape == (60, 110, 3)
    assert np.allclose(np.asarray(r["keypoints"])[0, :2], (15.0, 15.0))
    r = A.Compose([PadWhite(pad_ratio=0.4, p=1)], keypoint_params=params)(image=img, keypoints=[(130.0, 110.0)])
    assert r["image"].shape[0] > 300 or r["image"].shape[1] > 400
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # albumentations warns about arguments it ignores
        out = get_transforms(384, augment=True)(image=img, keypoints=[(130.0, 110.0)])
    assert tuple(out["image"].shape) == (3, 384, 384)

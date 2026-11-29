import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CKPT_REPO, CKPT_FILE = "yujieq/MolScribe", "swin_base_char_aux_1m680k.pth"


@pytest.fixture(scope="session")
def checkpoint():
    """Path to the original MolScribe checkpoint (1.1 GB).

    MOLSCRIBE_CKPT names a local copy; otherwise MOLSCRIBE_DOWNLOAD=1 lets the test fetch it from
    the Hugging Face hub (cached in ~/.cache/huggingface). Without either, the test is skipped."""
    path = os.environ.get("MOLSCRIBE_CKPT")
    if path:
        return path
    if os.environ.get("MOLSCRIBE_DOWNLOAD") == "1":
        from huggingface_hub import hf_hub_download
        return hf_hub_download(CKPT_REPO, CKPT_FILE)
    pytest.skip("set MOLSCRIBE_CKPT=<path to swin_base_char_aux_1m680k.pth> or MOLSCRIBE_DOWNLOAD=1")


@pytest.fixture(scope="session")
def model(checkpoint):
    import torch
    from molscribe import MolScribe
    return MolScribe(checkpoint, device=torch.device("cpu"))

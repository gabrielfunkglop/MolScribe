# MolScribe for modern Python

[![tests](https://github.com/gabrielfunkglop/MolScribe/actions/workflows/tests.yml/badge.svg)](https://github.com/gabrielfunkglop/MolScribe/actions/workflows/tests.yml)

MolScribe turns an image of a molecule into its chemical structure (SMILES, molfile, atoms and bonds). This repository
is a **modernised fork** of the original [thomas0809/MolScribe](https://github.com/thomas0809/MolScribe) by Yujie Qian
and co-authors. It updates the package to **Python 3.10 – 3.13** and current releases of its dependencies.

- **Same model, same answers.** The original checkpoints load unchanged and give the same predictions as upstream
  MolScribe 1.1.1, bit for bit in our tests.
- **Same API.** `MolScribe(ckpt_path, device=...)`, `predict_image_file`, `predict_image_files`, `predict_images`
  and `draw_prediction` take the same arguments and return the same dictionaries.
- **Smaller install.** Prediction needs only PyTorch, NumPy, OpenCV, RDKit and SmilesPE. The training libraries are
  optional extras.

The upstream MolScribe README follows from [About MolScribe](#about-molscribe) on, with its install, checkpoint and test
instructions updated for this fork.

## Contents

- [Why a fork](#why-a-fork)
- [Supported versions](#supported-versions)
- [Installation](#installation)
- [What changed, and where it came from](#what-changed-and-where-it-came-from)
- [How it was verified](#how-it-was-verified)
- [Left out on purpose](#left-out-on-purpose)
- [Credits and licence](#credits-and-licence)
- [About MolScribe](#about-molscribe) (upstream README: quick start, experiments, data, training, evaluation)

## Why a fork

Upstream MolScribe 1.1.1 (the version on PyPI) cannot be installed on Python 3.12 or newer. Its `setup.py` imports
`distutils`, which Python 3.12 removed. It also pins `numpy<2.0`, `OpenNMT-py==2.2.0`, `albumentations==1.1.0` and
`timm==0.4.12`, releases that have no wheels for current Python or that break against current PyTorch.

Several of the 72 GitHub forks of MolScribe tackled parts of this. None covered all of it. This fork starts from
[breadbread1984/MolScribe](https://github.com/breadbread1984/MolScribe), whose code changes for timm 1.x,
albumentations 1.4 and recent PyTorch went furthest. It adds the best pieces of the other forks, then fixes what was
still broken.

## Supported versions

|                       | upstream MolScribe 1.1.1      | this fork (1.2.0)                                   |
|-----------------------|-------------------------------|-----------------------------------------------------|
| Python                | 3.7 – 3.11                    | **3.10 – 3.13**                                     |
| Packaging             | `setup.py` with `distutils`   | `pyproject.toml` (setuptools)                       |
| NumPy                 | < 2.0                         | ≥ 1.24, **NumPy 2 supported**                       |
| PyTorch               | ≥ 1.11                        | ≥ 2.1 (CPU or CUDA)                                 |
| OpenCV                | `opencv-python`               | `opencv-python-headless` ≥ 4.8 (OpenCV 5 works)     |
| RDKit                 | ≥ 2022.3                      | ≥ 2023.9                                            |
| OpenNMT-py            | == 2.2.0 (required)           | **not needed** (the five pieces used are vendored)  |
| timm                  | == 0.4.12 (required)          | ≥ 1.0, only for training / non-Swin encoders        |
| albumentations        | == 1.1.0 (required)           | ≥ 2.0, only for training                            |
| pandas, matplotlib, scipy | required                  | optional extras                                     |

Tested with Python 3.12.0 and 3.13.3 on Windows: torch 2.15.0 (CPU), NumPy 2.5.5, RDKit 2026.9.2,
opencv-python-headless 5.1.0, albumentations 2.0.8, timm 1.0.31. CI runs the tests on Ubuntu with Python 3.10, 3.11,
3.12 and 3.13, and on Windows with 3.13.

## Installation

Install PyTorch first, the [CPU or CUDA build](https://pytorch.org/get-started/locally/) you want, then MolScribe:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU example
pip install git+https://github.com/gabrielfunkglop/MolScribe
```

Optional extras:

| extra     | what for                                                        | adds                                                                 |
|-----------|-----------------------------------------------------------------|----------------------------------------------------------------------|
| `[draw]`  | `MolScribe.draw_prediction`                                     | matplotlib                                                           |
| `[train]` | `train.py`, `evaluate.py`, `molscribe.dataset`, resnet/efficientnet encoders | timm, albumentations, pandas, scipy, matplotlib, tensorboardX, transformers |
| `[test]`  | the test suite                                                  | pytest, huggingface_hub                                              |

For example `pip install "MolScribe[draw] @ git+https://github.com/gabrielfunkglop/MolScribe"`. For development, clone
the repository and run `pip install -e ".[train,draw,test]"`.

Note: `pip install MolScribe` from PyPI still installs upstream's 1.1.1, which needs Python 3.11 or older.

## What changed, and where it came from

Changes are listed by area. *Source* names the fork a change was taken from or based on; "this fork" means it was
written here. Each change is its own commit; the commit messages give the details.

**Packaging**

| change | source |
|---|---|
| `pyproject.toml` replaces `setup.py` (which imported the removed `distutils`), `setup.cfg` and `requirements.txt` | this fork (setuptools idea also in [mr-racer/molscribe-custom](https://github.com/mr-racer/molscribe-custom)) |
| Inference-only core dependencies, with training, drawing and testing as extras | mr-racer/molscribe-custom, extended here |
| `opencv-python-headless` instead of `opencv-python` (no GUI libraries needed) | as in [MasayukiNishii](https://github.com/MasayukiNishii/MolScribe) and [b3m2a1](https://github.com/b3m2a1/MolScribe) |
| NumPy 2 allowed; Python 3.10 – 3.13 declared | this fork |

**Dependencies removed from prediction**

| change | source |
|---|---|
| **OpenNMT-py dropped.** The decoder used only `MultiHeadedAttention`, `PositionwiseFeedForward`, `Elementwise`, `DecoderBase` and `sequence_mask`. They are copied into `molscribe/transformer/onmt_modules.py` (MIT, OpenNMT) with the same attribute names, so checkpoints load as before. | mr-racer/molscribe-custom |
| **timm not needed for the released models.** The Swin-B encoder is built in `molscribe/transformer/swin_transformer.py` without timm. This fork keeps upstream's encoder names (`swin_base`) and forward path, so the checkpoint runs through the same computation. timm 1.x is imported lazily, only for resnet/efficientnet encoders. | [breadbread1984](https://github.com/breadbread1984/MolScribe), adjusted here |
| **No albumentations, pandas or matplotlib at prediction.** Images are preprocessed with plain OpenCV/NumPy in `molscribe/transforms.py`: crop white margins, pad 5 px, resize to 384, gray, normalise. Same output as before. matplotlib is imported only inside `draw_prediction`. | mr-racer/molscribe-custom |

**Fixes for current PyTorch and Python**

| change | source |
|---|---|
| Checkpoints load with `torch.load(weights_only=True, mmap=True)`. No pickled code runs, and the optimizer state stored in the 1.1 GB file is never read into memory. | this fork (mmap from [alexey-krasnov](https://github.com/alexey-krasnov/MolScribe)) |
| Activation checkpointing (stored as on in the checkpoints) is off at prediction. Training uses the non-reentrant form that current PyTorch asks for. | this fork (inference part also in mr-racer) |
| `torch.meshgrid(..., indexing='ij')`; `raise NotImplementedError` instead of `raise NotImplemented` | this fork |
| Invalid escape sequences, a `SyntaxWarning` since Python 3.12: the formula regex in `constants.py` and the Windows Indigo DLL paths | this fork; DLL paths as in [CatMe0w](https://github.com/CatMe0w/MolScribe) |
| ImageNet Swin weights are unwrapped from their `{'model': ...}` file, so `pretrained=True` actually loads them when training from scratch | this fork |
| breadbread1984's `module_to_device` meta-tensor workaround removed; a plain `.to(device)` again | this fork |
| `predict.py` falls back to the CPU when there is no GPU | this fork |

**Training transforms (albumentations 2.x)**

| change | source |
|---|---|
| `molscribe/augment.py` rewritten for the albumentations 2.x API. Under 2.x, upstream's `CropWhite` and `PadWhite` silently did nothing, because 2.x no longer calls `update_params`. | this fork |
| MolScribe's own canvas-enlarging `SafeRotate` restored. breadbread1984 had replaced it with albumentations' `SafeRotate`, which shrinks the drawing instead. | this fork (earlier 1.4 port in [GuilleBarrena](https://github.com/GuilleBarrena/MolScribe)) |
| `Downscale`, `Blur` and `GaussNoise` written with 2.x arguments at upstream's settings. Their old arguments (`value=`, `scale_min=`, `var_limit=`) are silently ignored by 2.x. | this fork |
| Unused `ResizePad` and `NormalizedGridDistortion` removed; they called albumentations functions that no longer exist | this fork |

**Behaviour fix**

| change | source |
|---|---|
| **Batch predictions no longer depend on the image's place in the batch.** Greedy decoding added the positional encoding along the batch dimension. So in `predict_images` / `predict_image_files` the i-th image was decoded slightly differently from the same image alone. Now batch and single-image answers agree to float round-off. Single-image predictions are unchanged. | mr-racer/molscribe-custom |

**Tests and CI (new)**

- `tests/test_predict.py` runs the original checkpoint on `assets/example*.png` and compares with the answers
  upstream 1.1.1 gave (`tests/expected_upstream.json`). It also checks that batch answers equal single ones.
- `tests/test_package.py` needs no checkpoint. It checks that prediction imports no training library, that all
  sources compile without warnings, the preprocessing, the timm-free Swin encoder, one training backward pass, and the
  albumentations 2.x transforms.
- `.github/workflows/tests.yml` runs these on CPU for Python 3.10 – 3.13 (Ubuntu) and 3.13 (Windows), with the
  checkpoint cached between runs.

## How it was verified

- **Predictions.** The original checkpoint `swin_base_char_aux_1m680k.pth` was run on 23 images: the three example
  images and 20 structures rendered with RDKit (stereocentres, charges, E/Z, and labels such as OMe, CF3 and tBu). The
  runs were upstream 1.1.1 on Python 3.11 and this fork on Python 3.12 and 3.13, all with torch 2.15.0 (CPU), on
  Windows. Every SMILES, molfile, atom coordinate, bond and confidence was **bit-identical** to upstream's. The fork
  was also installed with `pip install git+https://github.com/gabrielfunkglop/MolScribe` into fresh 3.12 and 3.13
  environments, and the run repeated with the same result.
- **Batch mode.** Upstream's batch answers differed from its own single-image answers on 2 of the 23 images (atom
  coordinates in the molfile) and in the confidences. With the batch fix, this fork's batch answers equal its
  single-image ones, to within 3e-7.
- **Training transforms.** The deterministic parts were compared with upstream's transforms on albumentations 1.1.0:
  `CropWhite`, `PadWhite`, the no-augmentation pipeline and `SafeRotate`. Images and keypoints are identical, with two
  exceptions. Rotated keypoints are no longer rounded to whole pixels, as upstream did by accident (< 0.5 px). And
  OpenCV 5 interpolates a few edge pixels of rotated images differently from OpenCV 4; on the same OpenCV the images
  are identical. A full training run has not been repeated.

## Left out on purpose

Other forks carry useful work that is not part of "upstream MolScribe, on current Python". Each would change
predictions or add features beyond that, so they are left for later, separate and measured changes:

- [mr-racer/molscribe-custom](https://github.com/mr-racer/molscribe-custom): a FastAPI/Celery serving layer; a
  static-shape greedy decoder with CUDA graphs (GPU speed); a ~10,000-entry abbreviation dictionary, which changes how
  labels are expanded.
- [alexey-krasnov/MolScribe](https://github.com/alexey-krasnov/MolScribe): chemistry changes, namely the `(CH2)n`
  in-chain group fix, extra R-group symbols, and writing the molfile after abbreviations are expanded (the expanded
  atoms then have no 2D coordinates). Also Apple-MPS batch sizes.

## Credits and licence

MolScribe was created by **Yujie Qian, Jiang Guo, Zhengkai Tu, Zhening Li, Connor W. Coley and Regina Barzilay** at
MIT ([thomas0809/MolScribe](https://github.com/thomas0809/MolScribe)). The model, the checkpoints and nearly all of
the code are theirs. If you use MolScribe, please cite their paper (below).

This fork builds on [breadbread1984/MolScribe](https://github.com/breadbread1984/MolScribe). It takes code from
[mr-racer/molscribe-custom](https://github.com/mr-racer/molscribe-custom),
[alexey-krasnov/MolScribe](https://github.com/alexey-krasnov/MolScribe) and
[CatMe0w/MolScribe](https://github.com/CatMe0w/MolScribe), as credited in the tables above and in the commit messages.
The vendored decoder modules come from [OpenNMT-py](https://github.com/OpenNMT/OpenNMT-py) (MIT), and the Swin
Transformer code from [microsoft/Swin-Transformer](https://github.com/microsoft/Swin-Transformer) via timm (MIT /
Apache-2.0).

Released under the original [MIT License](LICENSE), Copyright (c) 2022 Yujie Qian, unchanged.

## About MolScribe

This is the repository for MolScribe, an image-to-graph model that translates a molecular image to its chemical
structure. Try our [demo](https://huggingface.co/spaces/yujieq/MolScribe) on HuggingFace!

![MolScribe](assets/model.png)

If you use MolScribe in your research, please cite our [paper](https://pubs.acs.org/doi/10.1021/acs.jcim.2c01480).
```
@article{
    MolScribe,
    title = {{MolScribe}: Robust Molecular Structure Recognition with Image-to-Graph Generation},
    author = {Yujie Qian and Jiang Guo and Zhengkai Tu and Zhening Li and Connor W. Coley and Regina Barzilay},
    journal = {Journal of Chemical Information and Modeling},
    publisher = {American Chemical Society ({ACS})},
    doi = {10.1021/acs.jcim.2c01480},
    year = 2023,
}
```

Please check out our subsequent works on parsing chemical diagrams:
- [RxnScribe](https://github.com/thomas0809/RxnScribe) (reaction diagram parsing):
[paper](https://pubs.acs.org/doi/10.1021/acs.jcim.3c00439),
[code](https://github.com/thomas0809/RxnScribe), [demo](https://huggingface.co/spaces/yujieq/RxnScribe)
- [OpenChemIE](https://github.com/CrystalEye42/OpenChemIE) (information extraction toolkit for chemistry literature): [paper](https://pubs.acs.org/doi/10.1021/acs.jcim.4c00572), [code](https://github.com/CrystalEye42/OpenChemIE), [demo](https://mit.openchemie.info)

## Quick Start

### Installation
Install PyTorch first (the [CPU or CUDA build](https://pytorch.org/get-started/locally/) you want), then
```
pip install git+https://github.com/gabrielfunkglop/MolScribe
```
For training and evaluation, clone the repository and install it with the extras:
```
git clone https://github.com/gabrielfunkglop/MolScribe.git
cd MolScribe
pip install -e ".[train,draw,test]"
```
(`pip install MolScribe` from PyPI still gets upstream's 1.1.1, which needs Python 3.11 or older.)

### Example
Download the MolScribe checkpoint from [HuggingFace Hub](https://huggingface.co/yujieq/MolScribe/tree/main) 
and predict molecular structures:
```python
import torch
from molscribe import MolScribe
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download('yujieq/MolScribe', 'swin_base_char_aux_1m680k.pth')

model = MolScribe(ckpt_path, device=torch.device('cpu'))
output = model.predict_image_file('assets/example.png', return_atoms_bonds=True, return_confidence=True)
```

The output is a dictionary, with the following format
```
{
    'smiles': 'Fc1ccc(-c2cc(-c3ccccc3)n(-c3ccccc3)c2)cc1',
    'molfile': '***', 
    'confidence': 0.9175,
    'atoms': [{'atom_symbol': '[Ph]', 'x': 0.5714, 'y': 0.9523, 'confidence': 0.9127}, ... ],
    'bonds': [{'bond_type': 'single', 'endpoint_atoms': [0, 1], 'confidence': 0.9999}, ... ]
}
```

Please refer to [`molscribe/interface.py`](molscribe/interface.py) and [`notebook/predict.ipynb`](notebook/predict.ipynb) 
for details and other available APIs.

For development or reproducing the experiments, please follow the instructions below.

## Experiments

### Requirements
Install the package with its training extras
```
pip install -e ".[train]"
```
The bundled Indigo renderer (`molscribe/indigo/lib`) is for Linux x64 only, so training runs on Linux.

### Tests
```
MOLSCRIBE_CKPT=ckpts/swin_base_char_aux_1m680k.pth python -m pytest   # or MOLSCRIBE_DOWNLOAD=1 to fetch it
```

### Data
For training or evaluation, please download the corresponding datasets to `data/`.

Training data:

| Datasets                                                                            | Description                                                                                                                                   |
|-------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| USPTO <br> [Download](https://huggingface.co/yujieq/MolScribe/blob/main/uspto_mol.zip) | Downloaded from [USPTO, Grant Red Book](https://bulkdata.uspto.gov/).                                                                         |
| PubChem <br> [Download](https://huggingface.co/yujieq/MolScribe/blob/main/pubchem.zip) | Molecules are downloaded from [PubChem](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/), and images are dynamically rendered during training. |

Benchmarks:

| Category                                                                                   | Datasets                                      | Description                                                                                                                                                                                                                                |
|--------------------------------------------------------------------------------------------|-----------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Synthetic <br> [Download](https://huggingface.co/yujieq/MolScribe/blob/main/synthetic.zip) | Indigo <br> ChemDraw                          | Images are rendered by Indigo and ChemDraw.                                                                                                                                                                                                |
| Realistic <br> [Download](https://huggingface.co/yujieq/MolScribe/blob/main/real.zip)      | CLEF <br> UOB <br> USPTO <br> Staker <br> ACS | CLEF, UOB, and USPTO are downloaded from https://github.com/Kohulan/OCSR_Review. <br/> Staker is downloaded from https://drive.google.com/drive/folders/16OjPwQ7bQ486VhdX4DWpfYzRsTGgJkSu. <br> ACS is a new dataset collected by ourself. |
| Perturbed <br> [Download](https://huggingface.co/yujieq/MolScribe/blob/main/perturb.zip)   | CLEF <br> UOB <br> USPTO <br> Staker          | Downloaded from https://github.com/bayer-science-for-a-better-life/Img2Mol/                                                                                                                                                                |


### Model
Our model checkpoints can be downloaded from [Dropbox](https://www.dropbox.com/sh/91u508kf48cotv4/AACQden2waMXIqLwYSi8zO37a?dl=0) 
or [HuggingFace Hub](https://huggingface.co/yujieq/MolScribe/tree/main).

Model architecture:
- Encoder: [Swin Transformer](https://github.com/microsoft/Swin-Transformer), Swin-B.
- Decoder: Transformer, 6 layers, hidden_size=256, attn_heads=8.
- Input size: 384x384

Download the model checkpoint to reproduce our experiments:
```
mkdir -p ckpts
wget -P ckpts https://huggingface.co/yujieq/MolScribe/resolve/main/swin_base_char_aux_1m680k.pth
```

### Prediction
```
python predict.py --model_path ckpts/swin_base_char_aux_1m680k.pth --image_path assets/example.png
```
MolScribe prediction interface is in [`molscribe/interface.py`](molscribe/interface.py).
See python script [`predict.py`](predict.py) or jupyter notebook [`notebook/predict.ipynb`](notebook/predict.ipynb)
for example usage.

### Evaluate MolScribe
```
bash scripts/eval_uspto_joint_chartok_1m680k.sh
```
The script uses one GPU and batch size of 64 by default. If more GPUs are available, update `NUM_GPUS_PER_NODE` and 
`BATCH_SIZE` for faster evaluation.

### Train MolScribe
```
bash scripts/train_uspto_joint_chartok_1m680k.sh
```
The script uses four GPUs and batch size of 256 by default. It takes about one day to train the model with four A100 GPUs.
During training, we use a modified code of [Indigo](https://github.com/epam/Indigo) (included in `molscribe/indigo/`).


### Evaluation Script
We implement a standalone evaluation script [`evaluate.py`](evaluate.py). Example usage:
```
python evaluate.py \
    --gold_file data/real/acs.csv \
    --pred_file output/uspto/swin_base_char_aux_1m680k/prediction_acs.csv \
    --pred_field post_SMILES
```
The prediction should be saved in a csv file, with columns `image_id` for the index (must match the gold file),
and `SMILES` for predicted SMILES. If prediction has a different column name, specify it with `--pred_field`.

The result contains three scores:
- canon_smiles: our main metric, exact matching accuracy.
- graph: graph exact matching accuracy, ignoring tetrahedral chirality.
- chiral: exact matching accuracy on chiral molecules.

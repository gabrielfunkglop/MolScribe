# MolScribe (modernised fork)

[![tests](https://github.com/gabrielfunkglop/MolScribe/actions/workflows/tests.yml/badge.svg)](https://github.com/gabrielfunkglop/MolScribe/actions/workflows/tests.yml)

This is a fork of [thomas0809/MolScribe](https://github.com/thomas0809/MolScribe) by Yujie Qian et al., by way of
[breadbread1984/MolScribe](https://github.com/breadbread1984/MolScribe). It installs and runs on **Python 3.10 to
3.13** with current releases of its dependencies (NumPy 2, PyTorch 2.x CPU or CUDA, RDKit, OpenCV), and the original
checkpoints give **the same predictions as upstream**. The model, the checkpoints and the public API
(`MolScribe(ckpt_path, device=...)`, `predict_image_file(...)` and friends) are unchanged. See
[What changed in this fork](#what-changed-in-this-fork) below; everything after that section is upstream's README,
with only the install, checkpoint-name and test instructions updated.

```
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build you want
pip install git+https://github.com/gabrielfunkglop/MolScribe
```

## What changed in this fork

Upstream MolScribe 1.1.1 pins `numpy<2.0`, `OpenNMT-py==2.2.0`, `albumentations==1.1.0` and `timm==0.4.12`, and its
`setup.py` imports `distutils`, which Python 3.12 removed, so it installs only on Python 3.11 or older. In this fork:

**Packaging**
- `pyproject.toml` replaces `setup.py`, `setup.cfg` and `requirements.txt`. Python 3.10 to 3.13.
- Installing pulls in only what prediction imports: `torch`, `numpy` (1.24 or later, NumPy 2 fine),
  `opencv-python-headless`, `rdkit` and `SmilesPE`. Everything else is an extra:
  `[draw]` (matplotlib, for `draw_prediction`), `[train]` (timm, albumentations 2.x, pandas, scipy, tensorboardX,
  transformers, matplotlib) and `[test]`.

**Code**
- *OpenNMT-py is gone.* The decoder used five small pieces of it (`MultiHeadedAttention`,
  `PositionwiseFeedForward`, `Elementwise`, `DecoderBase`, `sequence_mask`). They are copied into
  `molscribe/transformer/onmt_modules.py` (MIT, OpenNMT) under the same attribute names, so checkpoints load as before.
  *(from [mr-racer/molscribe-custom](https://github.com/mr-racer/molscribe-custom))*
- *timm is not needed for the released models.* The Swin-B encoder is defined in `molscribe/transformer` without
  timm *(from breadbread1984)*. This fork keeps upstream's encoder names and forward path for it, so the checkpoint
  runs through the same computation. timm 1.x is imported only for the resnet/efficientnet encoders.
- *Prediction does not import albumentations, pandas or matplotlib.* Images are preprocessed with plain OpenCV/NumPy
  (`molscribe/transforms.py`), the same steps as before (crop white margins, pad 5, resize to 384, gray, normalise)
  *(from mr-racer/molscribe-custom)*. matplotlib is imported only inside `draw_prediction`.
- *Checkpoints load with `torch.load(weights_only=True, mmap=True)`*: no pickled code is run, and the optimizer
  state stored in the 1.1 GB file is never read into memory *(mmap from
  [alexey-krasnov/MolScribe](https://github.com/alexey-krasnov/MolScribe))*. Activation checkpointing, which the
  checkpoints switch on for training, is off at prediction.
- *Batch predictions no longer depend on the image's place in the batch.* Greedy decoding added the positional
  encoding along the batch dimension, so in `predict_images`/`predict_image_files` the i-th image got a different
  encoding from a lone image. Upstream's batch answers could differ from its single-image ones (on 23 test images,
  2 molfiles had different atom coordinates). Now they agree to float round-off. Single-image predictions are
  unchanged. *(from mr-racer/molscribe-custom)*
- *Training transforms work with albumentations 2.x.* Under 2.x, upstream's `CropWhite` and `PadWhite` silently did
  nothing (2.x no longer calls `update_params`), and several built-in transform arguments were silently ignored.
  breadbread1984's fork had also swapped MolScribe's canvas-enlarging `SafeRotate` for albumentations' shrinking one.
  `molscribe/augment.py` is rewritten for the 2.x API with upstream's geometry. Checked against upstream on
  albumentations 1.1.0: identical images and keypoints, except that rotated keypoints are no longer rounded to whole
  pixels (< 0.5 px) and OpenCV 5 interpolates a few edge pixels differently from OpenCV 4.
- Smaller fixes: invalid escape sequences (a `SyntaxWarning` from Python 3.12) in `constants.py` and the Windows
  Indigo paths *(the latter as in [CatMe0w/MolScribe](https://github.com/CatMe0w/MolScribe))*;
  `torch.meshgrid(indexing='ij')`; non-reentrant activation checkpointing; the ImageNet Swin weights are unwrapped
  from their `{'model': ...}` file so that `pretrained=True` really loads them; `predict.py` falls back to the CPU.

**Verification.** On Windows, with torch 2.15.0+cpu, the original checkpoint `swin_base_char_aux_1m680k.pth` was run
on the three example images and 20 structures rendered with RDKit (stereocentres, charges, E/Z, and labels such as
OMe, CF3, tBu). Upstream 1.1.1 ran on Python 3.11 and this fork on Python 3.12 and 3.13. The SMILES, molfiles, atom
coordinates, bonds and every confidence were bit-identical to upstream's, single and batch. (Batch was checked before
the batch fix above; after it, batch answers equal single ones.) `tests/` repeats the example-image check in CI on
Python 3.10 to 3.13.

**Left out, on purpose.** Other forks carry useful work that is not part of "upstream, on current Python":
mr-racer's FastAPI/Celery serving layer and its static-shape/CUDA-graph decoder (speed on GPU); its ~10,000-entry
abbreviation dictionary and alexey-krasnov's chemistry changes (the `(CH2)n` in-chain fix, extra R-group symbols,
writing the molfile after expanding abbreviations), all of which change predictions. They could come later as
separate, measured changes.

**Credit.** MolScribe is by Yujie Qian, Jiang Guo, Zhengkai Tu, Zhening Li, Connor W. Coley and Regina Barzilay
(MIT License, unchanged). Please cite their paper below. This fork builds on breadbread1984/MolScribe and takes code
from mr-racer/molscribe-custom, alexey-krasnov/MolScribe and CatMe0w/MolScribe, as marked above and in the commit
messages.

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

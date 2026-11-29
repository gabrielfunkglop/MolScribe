"""The original checkpoint gives upstream MolScribe 1.1.1's answers on the example images."""
import json

import pytest

from conftest import ROOT

EXPECTED = json.loads((ROOT / "tests" / "expected_upstream.json").read_text(encoding="utf-8"))
IMAGES = [name for name in EXPECTED if not name.startswith("_")]


@pytest.mark.parametrize("name", IMAGES)
def test_matches_upstream(model, name):
    expected = EXPECTED[name]
    out = model.predict_image_file(str(ROOT / "assets" / name), return_atoms_bonds=True, return_confidence=True)
    assert out["smiles"] == expected["smiles"]
    assert len(out["atoms"]) == expected["num_atoms"]
    assert len(out["bonds"]) == expected["num_bonds"]
    # bit-identical on the machine the expectations were made on; allow for other CPUs' float round-off
    assert out["confidence"] == pytest.approx(expected["confidence"], abs=1e-4)
    assert "V2000" in out["molfile"]


def test_batch_matches_single(model):
    paths = [str(ROOT / "assets" / name) for name in IMAGES]
    batch = model.predict_image_files(paths, return_confidence=True)
    for path, b in zip(paths, batch):
        single = model.predict_image_file(path, return_confidence=True)
        assert b["smiles"] == single["smiles"]
        assert b["molfile"] == single["molfile"]
        assert b["confidence"] == pytest.approx(single["confidence"], abs=1e-5)

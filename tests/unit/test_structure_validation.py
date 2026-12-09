from pathlib import Path

import pytest

from src import featurisers
from src.errors import StructureError
from src.utils.secondary_structure import make_ss_matrix


FIXTURE = Path(__file__).parents[1] / "fixtures/AF-A0A1W2PQ64-F1-model_v4.pdb"


@pytest.mark.parametrize("change,diagnostic", [
    ("blank", "residue 25, atom N: invalid x coordinate"),
    ("nonfinite", "residue 25, atom N: invalid x coordinate"),
    ("missing", "residue 25: missing backbone atom N"),
])
def test_backbone_error_names_residue_and_atom(tmp_path, change, diagnostic):
    lines = FIXTURE.read_text().splitlines(keepends=True)
    i = next(i for i, s in enumerate(lines)
             if s.startswith("ATOM  ") and s[12:16].strip() == "N" and s[22:26].strip() == "25")
    if change == "missing":
        del lines[i]
    else:
        coord = " " * 8 if change == "blank" else "     nan"
        lines[i] = lines[i][:30] + coord + lines[i][38:]
    path = tmp_path / "incomplete.pdb"
    path.write_text("".join(lines))
    with pytest.raises(StructureError, match=diagnostic):
        featurisers.inference_time_create_features(str(path), {}, chain="A")


def test_complete_all_coil_and_assignment_coverage(tmp_path):
    report = tmp_path / "stride.txt"
    rows = ["ASG  ALA A 42 1 C Coil", "ASG  GLY A 42A 2 C Coil"]
    expected = [("42", "A"), ("42A", "G")]
    report.write_text("\n".join(rows))
    helix, sheet = make_ss_matrix(report, 2, chain="A", expected=expected)
    assert not helix.any() and not sheet.any()
    for invalid in (rows[:1], rows[::-1], [rows[0], rows[0]], [r.replace(" A ", " B ") for r in rows]):
        report.write_text("\n".join(invalid))
        with pytest.raises(StructureError, match="STRIDE assignment"):
            make_ss_matrix(report, 2, chain="A", expected=expected)


def test_stride_boundaries_use_sequential_indices_for_author_labels(tmp_path):
    report = tmp_path / "stride.txt"
    report.write_text("\n".join([
        "LOC  AlphaHelix   ALA  1001 A      GLY  1003 A",
        "ASG  ALA A 1001 1 H Helix",
        "ASG  GLY A 1003 2 H Helix",
        "ASG  LEU A 1003A 3 C Coil",
    ]))
    helix, strand = make_ss_matrix(
        report,
        3,
        chain="A",
        expected=[("1001", "A"), ("1003", "G"), ("1003A", "L")],
    )
    assert helix[:2, :2].all()
    assert not helix[2].any()
    assert not strand.any()


def test_blank_chain_and_insertion_code_survive_renumbering(tmp_path):
    # Exercise the real STRIDE executable with a backbone-only chain.
    lines = []
    for line in FIXTURE.read_text().splitlines(keepends=True):
        if line.startswith("ATOM  "):
            if line[12:16].strip() not in featurisers.BACKBONE_ATOMS:
                continue
            insertion = "A" if line[22:26].strip() == "25" else " "
            line = line[:21] + " " + line[22:26] + insertion + line[27:]
        lines.append(line)
    pdb = tmp_path / "backbone.pdb"
    pdb.write_text("".join(lines))
    features = featurisers.inference_time_create_features(str(pdb), {"ss_bounds": False}, chain=" ")
    assert features.shape == (1, 3, 194, 194)
    assert features[0, 1:].any()


def test_missing_mmcif_coordinate_names_chain_residue_atom_and_axis(tmp_path):
    from Bio.PDB import MMCIFIO, PDBParser
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    cif = tmp_path / "missing.cif"
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True).get_structure("test", FIXTURE))
    writer.save(str(cif))
    sites = MMCIF2Dict(str(cif))
    sites["_atom_site.Cartn_y"][0] = "?"
    writer.set_dict(sites)
    writer.save(str(cif))
    with pytest.raises(StructureError, match="chain 'A', residue 1, atom N: invalid y coordinate"):
        featurisers.get_model_structure(str(cif))


def test_mmcif_chain_uses_same_short_id_in_every_model():
    from Bio.PDB import Chain, Model, Structure
    from src.utils.cif2pdb import rename_chains

    structure = Structure.Structure("test")
    for model_id in (0, 1):
        model = Model.Model(model_id)
        structure.add(model)
        for name in ("A", "AA"):
            model.add(Chain.Chain(name))
    assert rename_chains(structure) == {"A": "A", "B": "AA"}
    assert [[c.id for c in m] for m in structure] == [["A", "B"], ["A", "B"]]


def test_valid_zero_hbond_structure_treated_as_all_coil():
    no_hbond_fixture = Path(__file__).parents[1] / "fixtures/AF-A0A0A9LVA1-F1-model_v4.pdb"
    features = featurisers.inference_time_create_features(
        str(no_hbond_fixture), {"ss_bounds": False}, chain="A"
    )
    assert features.shape == (1, 3, 16, 16)
    assert features[0, 0].any()
    assert not features[0, 1:].any()

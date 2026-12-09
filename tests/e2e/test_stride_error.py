import csv
import shutil
import subprocess
import sys

from test_basic_usage import DATA_DIR, REPO_ROOT


def run_cli(inputs, output, *extra):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "get_predictions.py"), *inputs, "-o", str(output), *extra],
        cwd=output.parent, capture_output=True, text=True,
    )


def read_tsv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def test_valid_no_hydrogen_bonds_structure_succeeds(tmp_path):
    source = DATA_DIR / "AF-A0A0A9LVA1-F1-model_v4.pdb"
    output = tmp_path / "predictions.tsv"
    errors = tmp_path / "predictions.errors.tsv"
    model_path = REPO_ROOT / "saved_models" / "model_v1"

    completed = run_cli(
        ["--structure_file", str(source)],
        output,
        "--model_dir", str(model_path),
        "--renumber_pdbs",
    )
    assert completed.returncode == 0, completed.stderr
    assert "no hydrogen bonds" in completed.stderr.lower()
    assert not errors.exists()
    rows = read_tsv(output)
    assert len(rows) == 1
    assert rows[0]["chain_id"] == "AF-A0A0A9LVA1-F1-model_v4"
    assert rows[0]["sequence_md5"] == "aed99aecb8126442b8129ea77da917af"
    assert rows[0]["nres"] == "16"
    assert rows[0]["ndom"] == "0"
    assert rows[0]["chopping"] == "NULL"
    assert rows[0]["confidence"] == "0.932"


def test_failed_chain_is_retryable(tmp_path):
    source = tmp_path / "target.pdb"
    lines = (DATA_DIR / "AF-A0A1W2PQ64-F1-model_v4.pdb").read_text().splitlines(keepends=True)
    missing_n = [
        line for line in lines
        if not (line.startswith("ATOM  ") and line[12:16].strip() == "N" and line[22:26].strip() == "25")
    ]
    source.write_text("".join(missing_n))
    output = tmp_path / "predictions.tsv"
    errors = tmp_path / "predictions.errors.tsv"
    inputs = ["--structure_file", str(source)]

    failed = run_cli(inputs, output)
    assert failed.returncode == 1
    assert "missing backbone atom N" in failed.stderr
    assert not output.exists()
    rows = read_tsv(errors)
    assert len(rows) == 1 and rows[0]["chain_id"] == "target"
    assert "missing backbone atom N" in rows[0]["reason"]

    shutil.copyfile(DATA_DIR / "AF-A0A1W2PQ64-F1-model_v4.pdb", source)
    retry = run_cli(inputs, output, "--append")
    assert retry.returncode == 0, retry.stderr
    assert len(read_tsv(output)) == 1
    assert not errors.exists()
    saved = output.read_bytes()
    assert run_cli(inputs, output, "--append").returncode == 0
    assert output.read_bytes() == saved

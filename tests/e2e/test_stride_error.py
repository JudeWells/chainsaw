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


def test_failed_chain_is_retryable(tmp_path):
    source = tmp_path / "target.pdb"
    shutil.copyfile(DATA_DIR / "AF-A0A0A9LVA1-F1-model_v4.pdb", source)
    output = tmp_path / "predictions.tsv"
    errors = tmp_path / "predictions.errors.tsv"
    inputs = ["--structure_file", str(source)]

    failed = run_cli(inputs, output)
    assert failed.returncode == 1
    assert "No hydrogen bonds found" in failed.stderr
    assert not output.exists()
    rows = read_tsv(errors)
    assert len(rows) == 1 and rows[0]["chain_id"] == "target"
    assert "No hydrogen bonds found" in rows[0]["reason"]

    shutil.copyfile(DATA_DIR / "AF-A0A1W2PQ64-F1-model_v4.pdb", source)
    retry = run_cli(inputs, output, "--append")
    assert retry.returncode == 0, retry.stderr
    assert len(read_tsv(output)) == 1
    assert not errors.exists()
    saved = output.read_bytes()
    assert run_cli(inputs, output, "--append").returncode == 0
    assert output.read_bytes() == saved

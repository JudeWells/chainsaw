# Chainsaw

Chainsaw is a deep learning method for predicting protein domain boundaries for a given
protein structure.

If you find Chainsaw useful in your research, please cite:

**Chainsaw: protein domain segmentation with fully convolutional neural networks**

Jude Wells, Alex Hawkins-Hooker, Nicola Bordin, Brooks Paige and Christine Orengo

[Bioinformatics](https://doi.org/10.1093/bioinformatics/btae296)

## Installation
Ensure that python 3.8, 3.9, 3.10, or 3.11 is installed, then install dependencies with 
the command `bash setup.sh`

Optional:
To visualise the domain assignments, ensure that you have pymol installed and update the
`PYMOL_EXE` variable in `src/constants.py` to point to the pymol executable.

Chainsaw is tested on Linux and MacOS. It may work on Windows but this is not guaranteed.

## Usage
`python get_predictions.py --structure_file /path/to/file.pdb`
or
`python get_predictions.py --structure_directory /path/to/pdb_or_mmcif_directory`

Note that the output predicted boundaries are based on residue consecutive indexing
starting from 1 (not based on pdb auth numbers).

To process a directory faster, add `--workers N`: with a GPU, N processes prepare the inputs and assign domains while
the network runs on the GPU (about 8 works well); on a CPU, N processes each run whole predictions with a share of
the threads (about 4). Results are identical and in the same order.

### Incomplete structures and STRIDE errors

Chainsaw requires finite N, CA, C, and O coordinates for each scored residue. Side-chain atoms
and explicit hydrogens are optional. STRIDE must assign every scored residue in the selected
chain. A complete all-coil assignment is valid, including structures where STRIDE finds no
hydrogen bonds.

A failed input has no prediction row. Its filename stem and diagnostic are written to a
sibling TSV (for example, `predictions.errors.tsv` for `predictions.tsv`). Directory runs
continue through the remaining inputs and return exit code 1 if any input failed. After
repairing the inputs, rerun with `--append` to skip completed predictions and retry failures.
Successful retries clear their error entries. The error file is removed when it is empty.
Append mode trusts rows already in the predictions TSV. To revalidate results produced by an
older Chainsaw version, use a new output path.

## Installation Troubleshooting
If setup.sh fails follow the instructions below:

1) install stride: source code and instructions are packaged in this repository in the
    `stride` directory. See stride/README_stride for instructions. 

2) install the python dependencies: `pip install -r requirements.txt`

3) test it's working by running `python get_predictions.py --structure_file example_files/AF-A0A1W2PQ64-F1-model_v4.pdb --output results/test.tsv`
    by default the output will be saved in the `results` directory.


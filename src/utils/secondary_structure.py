"""
Created by Jude Wells 2023-04-20
Objective is to create a secondary structure matrix for each protein
1) renumbers the pdb file (1-indexed)
2) runs stride to get secondary structure file
3) parses the secondary structure file to create a matrix of secondary structure

# should take around 3 minutes for 1000 structures
"""

import logging
import os
import re
import subprocess

import numpy as np

from src.constants import _3to1
from src.errors import NoHydrogenBondsError, StructureError
from src.utils import pdb_reres

LOG = logging.getLogger(__name__)


def calculate_ss(pdbfile, chain, stride_path, ssfile='pdb_ss'):
    assert os.path.exists(pdbfile)
    with open(ssfile, 'w') as ssout_file:
        args = [os.fspath(stride_path), os.fspath(pdbfile), '-r' + (chain.strip() or '-')]
        LOG.info(f"Running command: {' '.join(args)}")
        result = subprocess.run(args, stdout=ssout_file, stderr=subprocess.PIPE,
                                text=True, errors="replace", close_fds=False)
        if result.returncode:
            diagnostic = result.stderr.strip().replace(str(pdbfile), "input structure")
            error_cls = (
                NoHydrogenBondsError
                if result.returncode == 1 and "No hydrogen bonds found" in result.stderr
                else StructureError
            )
            raise error_cls(f"chain {chain!r}: STRIDE exited {result.returncode}: {diagnostic}")


def make_ss_matrix(ss_path, nres, *, chain=None, expected=None):
    # create matrices for helix and strad residues where entry ij = 1 if i and j are in the same helix or strand
    with open(ss_path) as f:
        lines = f.readlines()
    residue_index = None
    if expected is not None:
        _check_stride_assignments(lines, chain, expected)
        stride_chain = chain.strip() or "-"
        residue_index = {
            (stride_chain, label, aa): index
            for index, (label, aa) in enumerate(expected)
        }
    helix = np.zeros((nres, nres), dtype=np.float32)
    strand = np.zeros_like(helix)
    for line in lines:
        if line.startswith("ASG"):
            break
        if not line.startswith("LOC"):
            continue
        kind = line[5:17].strip()
        if kind not in ("AlphaHelix", "310Helix", "Strand"):
            continue
        fields = line.split()
        if len(fields) < 8:
            raise StructureError(f"chain {chain!r}: malformed STRIDE {kind} boundaries")
        _, _, start_name, start_label, start_chain, end_name, end_label, end_chain = fields[:8]
        if residue_index is None:
            try:
                start = int(re.sub(r"\D", "", start_label)) - 1
                end = int(re.sub(r"\D", "", end_label))
            except ValueError as exc:
                raise StructureError(f"chain {chain!r}: malformed STRIDE {kind} boundaries") from exc
        else:
            start_key = (start_chain, start_label, _3to1.get(start_name))
            end_key = (end_chain, end_label, _3to1.get(end_name))
            if start_key not in residue_index or end_key not in residue_index:
                raise StructureError(f"chain {chain!r}: STRIDE {kind} boundary is not in the selected chain")
            start = residue_index[start_key]
            end = residue_index[end_key] + 1
            if start > end:
                raise StructureError(f"chain {chain!r}: STRIDE {kind} boundaries are reversed")
        matrix = strand if kind == "Strand" else helix
        if residue_index is None:
            matrix[start - 1:end, start - 1:end] = 1
        else:
            matrix[start:end, start:end] = 1
    return helix, strand


def _check_stride_assignments(lines, chain, expected):
    """Check residue identity and order after STRIDE's chain selection and renumbering."""
    stride_chain = chain.strip() or "-"
    observed = []
    for line in lines:
        if not line.startswith("ASG"):
            continue
        fields = line.split()
        if len(fields) < 6:
            raise StructureError(f"chain {chain!r}: malformed STRIDE assignment")
        _, name, chain_id, label, index, code = fields[:6]
        if chain_id != stride_chain or name not in _3to1:
            continue
        if not index.isdigit() or len(code) != 1 or code not in "HGIEBbC12345678@&T":
            raise StructureError(f"chain {chain!r}, residue {label}: invalid STRIDE assignment")
        label = re.sub(r"^(-?)0+(?=\d)", r"\1", label)
        observed.append((label, _3to1[name]))
    if observed != expected:
        for i, residue in enumerate(expected):
            if i >= len(observed) or observed[i] != residue:
                raise StructureError(f"chain {chain!r}: missing or mismatched STRIDE assignment "
                                     f"at residue {residue[0]} ({residue[1]})")
        raise StructureError(f"chain {chain!r}: unexpected extra STRIDE assignments")


def renum_pdb_file(pdb_path, output_pdb_path, *, residue_map=None):
    try:
        with open(pdb_path) as source, open(output_pdb_path, "w") as output:
            output.writelines(pdb_reres.run(source, 1, residue_map=residue_map))
    except SystemExit:
        raise StructureError("PDB renumbering exceeds 9999 residues") from None
    except ValueError as exc:
        raise StructureError(f"Invalid PDB residue number: {exc}") from exc


def main(chain_ids, pdb_dir, feature_dir, stride_path, reres_path, savedir, job_index=0):
    os.makedirs(savedir, exist_ok=True)
    os.makedirs(os.path.join(savedir, '2d_features'), exist_ok=True)
    for chain_id in chain_ids:
        try:
            pdb_path = os.path.join(pdb_dir, chain_id + '.pdb')
            if os.path.exists(pdb_path):
                features = np.load(os.path.join(feature_dir, chain_id + '.npz'))['arr_0']
                nres = features.shape[-1]
                LOG.info("Processing", pdb_path)
                chain = chain_id[4]
                output_pdb_path = os.path.join(savedir, f"{job_index}.pdb") # this gets overwritten to save memory
                file_nres = renum_pdb_file(pdb_path, reres_path, output_pdb_path)
                if nres != file_nres:
                    with open(os.path.join(savedir, 'error.txt'), 'a') as f:
                        msg = f' residue number mismatch (from features) {nres}, (from pdb file) {file_nres}'
                        f.write(chain_id + msg + '\n')
                ss_filepath = os.path.join(savedir, f'pdb_ss{job_index}.txt') # this gets overwritten to save memory
                calculate_ss(output_pdb_path, chain, stride_path, ssfile=ss_filepath)
                helix, strand = make_ss_matrix(ss_filepath, nres=nres)
                np.savez_compressed(
                    os.path.join(*[savedir, '2d_features', chain_id + '.npz']), 
                    np.stack((features, helix, strand), axis=0))
        except Exception as e:
            with open(os.path.join(savedir, 'error.txt'), 'a') as f:
                f.write(chain_id + str(e) + '\n')

import logging
import math
import os
import re
from itertools import islice
import tempfile
from typing import List

import Bio.PDB
import numpy as np
import torch
from scipy.spatial import distance_matrix

from src import constants
from src.constants import _3to1
from Bio.PDB.PDBExceptions import PDBConstructionException, PDBIOException
from src.errors import NoHydrogenBondsError, StructureError
from src.utils.cif2pdb import cif2pdb, OutOfChainsError
from src.utils.secondary_structure import renum_pdb_file, \
    calculate_ss, make_ss_matrix

LOG = logging.getLogger(__name__)


_1TO3 = {aa: name for name, aa in _3to1.items()}
BACKBONE_ATOMS = ("N", "CA", "C", "O")


def _check_coordinates(chain, label, atom, coords):
    for axis, value in zip("xyz", coords):
        try:
            if math.isfinite(float(value)):
                continue
        except (TypeError, ValueError):
            pass
        raise StructureError(f"chain {chain!r}, residue {label}, atom {atom}: invalid {axis} coordinate")


def _explain_parse_error(path, parser, exc):
    # Biopython reports a PDB line number but omits the atom and failed axis.
    if path.endswith(".pdb"):
        match = re.search(r"coordinate.* at line (\d+)", str(exc))
        if match:
            with open(path) as source:
                line = next(islice(source, int(match[1]) - 1, None), "")
            _check_coordinates(line[21:22], line[22:27].strip(), line[12:16].strip(),
                              (line[30:38], line[38:46], line[46:54]))
    elif isinstance(exc, ValueError):
        # Parse failures happen before Bio.PDB has built residues. Use the atom-site
        # table it already read to identify the failing coordinate.
        sites = getattr(parser, "_mmcif_dict", {})
        fields = ("auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code", "label_atom_id",
                  "Cartn_x", "Cartn_y", "Cartn_z")
        columns = [sites.get("_atom_site." + field, ()) for field in fields]
        for chain, seq, ins, atom, x, y, z in zip(*columns):
            label = seq + (ins if ins not in ("?", ".") else "")
            _check_coordinates(chain, label, atom, (x, y, z))
    raise StructureError(f"Cannot read structure: {exc}") from exc


def get_model_structure(structure_path) -> Bio.PDB.Structure:
    """Read the first coordinate model and provide input-specific parse errors."""
    path = str(structure_path)
    if path.endswith(".pdb"):
        parser = Bio.PDB.PDBParser()
    elif path.endswith(".cif"):
        parser = Bio.PDB.MMCIFParser()
    else:
        raise StructureError(f"Unrecognized file extension: {path}")
    try:
        structure = parser.get_structure(os.path.basename(path), path)
        model = next(structure.get_models())
    except StopIteration:
        raise StructureError("Structure contains no coordinate model") from None
    except (OSError, ValueError, KeyError, IndexError, TypeError, PDBConstructionException) as exc:
        _explain_parse_error(path, parser, exc)
    if not model.child_list:
        raise StructureError("First model contains no chains")
    return model


class Residue:
    def __init__(self, index: int, res_label: str, aa: str):
        self.index = int(index)
        self.res_label = str(res_label)
        self.aa = str(aa)

def get_model_structure_residues(structure_model: Bio.PDB.Structure, chain='A') -> List[Residue]:
    """
    Returns a list of residues from a given PDB or MMCIF structure
    """
    residues = []
    res_index = 1
    if chain not in structure_model:
        raise StructureError(f"Chain {chain!r} is absent from the first model")
    for biores in structure_model[chain].child_list:
        res_num = biores.id[1]
        res_ins = biores.id[2]
        res_label = str(res_num)
        if res_ins != ' ':
            res_label += str(res_ins)
        
        aa3 = biores.get_resname()
        if aa3 not in _3to1:
            continue

        for atom in BACKBONE_ATOMS:
            if atom not in biores:
                raise StructureError(f"chain {chain!r}, residue {res_label}: missing backbone atom {atom}")
            _check_coordinates(chain, res_label, atom, biores[atom].coord)
        aa = _3to1[aa3]
        res = Residue(res_index, res_label, aa)
        residues.append(res)
        
        # increment the residue index after we have filtered out non-standard amino acids
        res_index += 1
    
    if not residues:
        raise StructureError(f"Chain {chain!r} contains no scorable residues")
    return residues


def inference_time_create_features(pdb_path, feature_config, chain="A", *,
                                   model_structure: Bio.PDB.Structure=None,
                                   renumber_pdbs=True, stride_path=constants.STRIDE_EXE,
                                   model_residues=None,
                                   ):
    if model_structure is None:
        model_structure = get_model_structure(pdb_path)
    if model_residues is None:
        model_residues = get_model_structure_residues(model_structure, chain)
    dist_matrix = get_distance(model_structure, chain)
    source_path = pdb_path
    with tempfile.TemporaryDirectory() as tmpdir:
        stride_chain = chain
        if pdb_path.endswith(".cif"):
            chain_map = {}
            try:
                pdb_path = cif2pdb(pdb_path, os.path.join(tmpdir, "input.pdb"), chain_map=chain_map)
            except (OutOfChainsError, PDBIOException, ValueError) as exc:
                raise StructureError(f"Cannot convert chain {chain!r} to PDB: {exc}") from exc
            stride_chain = chain_map[chain]
        residue_map = {}
        if renumber_pdbs:
            output_pdb_path = os.path.join(tmpdir, "renum.pdb")
            renum_pdb_file(pdb_path, output_pdb_path, residue_map=residue_map)
            pdb_path = output_pdb_path
        expected = []
        for residue in model_residues:
            label = residue.res_label
            if renumber_pdbs:
                key = (stride_chain, label, _1TO3[residue.aa])
                if key not in residue_map:
                    raise StructureError(f"Cannot map chain {chain!r}, residue {label} to STRIDE input")
                label = residue_map[key]
            expected.append((label, residue.aa))
        ss_filepath = os.path.join(tmpdir, "ss.txt")
        try:
            calculate_ss(pdb_path, stride_chain, stride_path, ssfile=ss_filepath)
        except NoHydrogenBondsError:
            LOG.warning(
                "STRIDE found no hydrogen bonds for %s (chain %r); treating as all-coil",
                source_path, chain,
            )
            helix = np.zeros((len(expected), len(expected)), dtype=np.float32)
            strand = np.zeros_like(helix)
        else:
            helix, strand = make_ss_matrix(ss_filepath, len(expected), chain=stride_chain, expected=expected)
    if feature_config['ss_bounds']:
        end_res_val = -1 if feature_config['negative_ss_end'] else 1
        helix_boundaries = make_boundary_matrix(helix, end_res_val=end_res_val)
        strand_boundaries = make_boundary_matrix(strand, end_res_val=end_res_val)
    LOG.info(f"Distance matrix shape: {dist_matrix.shape}, SS matrix shape: {helix.shape}")
    if feature_config['ss_bounds']:
        if feature_config['same_channel_boundaries_and_ss']:
            helix_boundaries[helix == 1] = 1
            strand_boundaries[strand == 1] = 1
            stacked_features = np.stack((dist_matrix, helix_boundaries, strand_boundaries), axis=0)
        else:
            stacked_features = np.stack((dist_matrix, helix, strand, helix_boundaries, strand_boundaries), axis=0)
    else:
        stacked_features = np.stack((dist_matrix, helix, strand), axis=0)
    stacked_features = stacked_features[None] # add batch dimension
    return torch.Tensor(stacked_features)


def distance_matrix(x):
    """Compute the distance matrix.

    Returns the matrix of all pair-wise distances.

    Parameters
    ----------
    x : (M, K) array_like
        Matrix of M vectors in K dimensions.
    p : float, 1 <= p <= infinity
        Which Minkowski p-norm to use.
    Returns
    -------
    result : (M, M) ndarray
        Matrix containing the distance from every vector in `x` to every vector
        in `x`.
    """
    x1 = x[:, np.newaxis, :]  # Expand x to 3D for broadcasting, shape (M, 1, K)
    x2 = x[np.newaxis, :, :]  # Expand x to 3D for broadcasting, shape (1, M, K)

    distance_matrix = np.sum(np.abs(x2 - x1) ** 2, axis=-1) ** 0.5

    return distance_matrix.astype(np.float16)


def get_distance(structure_model: Bio.PDB.Structure, chain='A'):
    alpha_coords = np.array([residue['CA'].get_coord() for residue in \
                             structure_model[chain].get_residues() if Bio.PDB.is_aa(residue) and \
                             'CA' in residue and residue.get_resname() in _3to1], dtype=np.float16)
    x = distance_matrix(alpha_coords)
    return x


def make_boundary_matrix(ss, end_res_val=1):
    """
    makes a matrix where  the boundary residues
    of the sec struct component are 1
    """
    ss_lines = np.zeros_like(ss)
    diag = np.diag(ss)
    if max(diag) == 0:
        return ss_lines
    padded_diag = np.zeros(len(diag) + 2)
    padded_diag[1:-1] = diag
    diff_before = diag - padded_diag[:-2]
    diff_after = diag - padded_diag[2:]
    start_res = np.where(diff_before == 1)[0]
    end_res = np.where(diff_after == 1)[0]
    ss_lines[start_res, :] = 1
    ss_lines[:, start_res] = 1
    ss_lines[end_res, :] = end_res_val
    ss_lines[:, end_res] = end_res_val
    return ss_lines

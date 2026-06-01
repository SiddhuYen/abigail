import random
import torch
from torch_geometric.utils import to_dense_adj
from rdkit import Chem
import random
from rdkit import RDLogger

from ShapeDebugger import smiles
from config import DEVICE as device
from config import (SUPPORTED_ATOMS, SUPPORTED_EDGES, MAX_MOLECULE_SIZE, ATOMIC_NUMBERS, valence_dict,
                    DISABLE_RDKIT_WARNINGS)
import matplotlib.pyplot as plt
# Disable rdkit warnings
if DISABLE_RDKIT_WARNINGS:
    RDLogger.DisableLog('rdApp.*')

from rdkit import Chem
from rdkit.Chem import AllChem, Draw

def count_rings(mol):
    """Count and print the number of rings in the molecule."""
    ssr = Chem.GetSymmSSSR(mol)
    num_rings = len(ssr)
    print(f"Number of rings detected: {num_rings}")
    for i, ring in enumerate(ssr):
        print(f"Ring {i + 1}: Atoms {list(ring)}")
    return num_rings

def log_ring_info(mol):
    """Log information about rings in the molecule."""
    ssr = Chem.GetSymmSSSR(mol)
    num_rings = len(ssr)
    print(f"Number of rings detected: {num_rings}")
    for i, ring in enumerate(ssr):
        print(f"Ring {i + 1}: Atoms {list(ring)}")
    return ssr

def break_down_rings(mol):
    """Break down complex ring structures in the molecule."""
    ssr = log_ring_info(mol)
    if not ssr:
        print("No rings detected in the molecule.")
        return mol
    ring_bonds = set()
    for ring in ssr:
        for bond_idx in ring:
            ring_bonds.add(bond_idx)
    if not ring_bonds:
        print("No ring bonds found in the molecule.")
        return mol
    fragmented_mol = AllChem.FragmentOnBonds(mol, list(ring_bonds), addDummies=False)
    fragmented_mol = Chem.RemoveHs(fragmented_mol)  # Remove hydrogen atoms added during fragmentation
    return fragmented_mol

def count_parameters(model):
    """
    Counts the number of parameters for a Pytorch model
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def kl_loss(mu=None, logstd=None):
    """
    Closed formula of the KL divergence for normal distributions
    """
    MAX_LOGSTD = 10
    logstd = logstd.clamp(max=MAX_LOGSTD)
    kl_div = -0.5 * torch.mean(torch.sum(1 + 2 * logstd - mu ** 2 - logstd.exp() ** 2, dim=1))
    kl_div = kl_div.clamp(max=1000)
    return kl_div

def slice_graph_targets(graph_id, edge_targets, node_targets, batch_index):
    """
    Slices out the upper triangular part of an adjacency matrix for
    a single graph from a large adjacency matrix for a full batch.
    For the node features the corresponding section in the batch is sliced out.
    --------
    graph_id: The ID of the graph (in the batch index) to slice
    edge_targets: A dense adjacency matrix for the whole batch
    node_targets: A tensor of node labels for the whole batch
    batch_index: The node to graph map for the batch
    """
    graph_mask = torch.eq(batch_index, graph_id)
    graph_edge_targets = edge_targets[graph_mask][:, graph_mask]
    size = graph_edge_targets.shape[0]
    triu_indices = torch.triu_indices(size, size, offset=1)
    triu_mask = torch.squeeze(to_dense_adj(triu_indices)).bool()
    graph_edge_targets = graph_edge_targets[triu_mask]
    graph_node_targets = node_targets[graph_mask]
    return graph_edge_targets, graph_node_targets

def slice_graph_predictions(triu_logits, node_logits, graph_triu_size, triu_start_point, graph_size, node_start_point):
    """
    Slices out the corresponding section from a list of batch triu values.
    Given a start point and the size of a graph's triu, simply slices
    the section from the batch list.
    -------
    triu_logits: A batch of triu predictions of different graphs
    node_logits: A batch of node predictions with fixed size MAX_GRAPH_SIZE
    graph_triu_size: Size of the triu of the graph to slice
    triu_start_point: Index of the first node of this graph in the triu batch
    graph_size: Max graph size
    node_start_point: Index of the first node of this graph in the nodes batch
    """
    graph_logits_triu = torch.squeeze(triu_logits[triu_start_point:triu_start_point + graph_triu_size])
    graph_node_logits = torch.squeeze(node_logits[node_start_point:node_start_point + graph_size])
    return graph_logits_triu, graph_node_logits

def slice_edge_type_from_edge_feats(edge_feats):
    """
    This function only works for the MolGraphConvFeaturizer used in the dataset.
    It slices the one-hot encoded edge type from the edge feature matrix.
    The first 4 values stand for ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"].
    """
    edge_types_one_hot = edge_feats[:, :4]
    edge_types = edge_types_one_hot.nonzero(as_tuple=False)
    edge_types[:, 1] = edge_types[:, 1] + 1
    return edge_types

def slice_atom_type_from_node_feats(node_features, as_index=False):
    """
    This function only works for the MolGraphConvFeaturizer used in the dataset.
    It slices the one-hot encoded atom type from the node feature matrix.
    Unknown atom types are not considered and not expected in the datset.
    """
    supported_atoms = SUPPORTED_ATOMS
    atomic_numbers = ATOMIC_NUMBERS
    atom_types_one_hot = node_features[:, :len(supported_atoms)]
    if not as_index:
        atom_numbers_dummy = torch.Tensor(atomic_numbers).repeat(atom_types_one_hot.shape[0], 1)
        atom_types = torch.masked_select(atom_numbers_dummy, atom_types_one_hot.bool())
    else:
        atom_types = torch.argmax(atom_types_one_hot, dim=1)
    return atom_types

def to_one_hot(x, options):
    """
    Converts a tensor of values to a one-hot vector
    based on the entries in options.
    """
    return torch.nn.functional.one_hot(x.long(), len(options))

def squared_difference(input, target):
    return (input - target) ** 2

def triu_to_dense(triu_values, num_nodes):
    """
    Converts a triangular upper part of a matrix as flat vector
    to a squared adjacency matrix with a specific size (num_nodes).
    """
    dense_adj = torch.zeros((num_nodes, num_nodes)).to(device).float()
    triu_indices = torch.triu_indices(num_nodes, num_nodes, offset=1)
    tril_indices = torch.tril_indices(num_nodes, num_nodes, offset=-1)
    dense_adj[triu_indices[0], triu_indices[1]] = triu_values
    dense_adj[tril_indices[0], tril_indices[1]] = triu_values
    return dense_adj

def triu_to_3d_dense(triu_values, num_nodes, depth=len(SUPPORTED_EDGES)):
    """
    Converts the triangular upper part of a matrix
    for several dimensions into a 3d tensor.
    """
    adj_matrix_3d = torch.empty((num_nodes, num_nodes, depth), dtype=torch.float, device=device)
    for edge_type in range(len(SUPPORTED_EDGES)):
        adj_mat_edge_type = triu_to_dense(triu_values[:, edge_type].float(), num_nodes)
        adj_matrix_3d[:, :, edge_type] = adj_mat_edge_type
    return adj_matrix_3d

def calculate_node_edge_pair_loss(node_tar, edge_tar, node_pred, edge_pred):
    """
    Calculates a loss based on the sum of node-edge pairs.
    node_tar:  [nodes, supported atoms]
    node_pred: [max nodes, supported atoms + 1]
    edge_tar:  [triu values for target nodes, supported edges]
    edge_pred: [triu values for predicted nodes, supported edges]
    """
    edge_pred_3d = triu_to_3d_dense(edge_pred, node_pred.shape[0])
    edge_tar_3d = triu_to_3d_dense(edge_tar, node_tar.shape[0])
    node_edge_preds = torch.empty((MAX_MOLECULE_SIZE, len(SUPPORTED_ATOMS), len(SUPPORTED_EDGES)), dtype=torch.float, device=device)
    for edge in range(len(SUPPORTED_EDGES)):
        node_edge_preds[:, :, edge] = torch.matmul(edge_pred_3d[:, :, edge], node_pred[:, :9])
    node_edge_tar = torch.empty((node_tar.shape[0], len(SUPPORTED_ATOMS), len(SUPPORTED_EDGES)), dtype=torch.float, device=device)
    for edge in range(len(SUPPORTED_EDGES)):
        node_edge_tar[:, :, edge] = torch.matmul(edge_tar_3d[:, :, edge], node_tar.float())
    node_edge_pred_matrix = torch.sum(node_edge_preds, dim=0)
    node_edge_tar_matrix = torch.sum(node_edge_tar, dim=0)
    if torch.equal(node_edge_pred_matrix.int(), node_edge_tar_matrix.int()):
        print("Reconstructed node-edge pairs: ", node_edge_pred_matrix.int())
    node_edge_loss = torch.mean(sum(squared_difference(node_edge_pred_matrix, node_edge_tar_matrix.float())))
    node_edge_node_preds = torch.empty((MAX_MOLECULE_SIZE, MAX_MOLECULE_SIZE, len(SUPPORTED_EDGES)), dtype=torch.float, device=device)
    for edge in range(len(SUPPORTED_EDGES)):
        node_edge_node_preds[:, :, edge] = torch.matmul(node_edge_preds[:, :, edge], node_pred[:, :9].t())
    node_edge_node_tar = torch.empty((node_tar.shape[0], node_tar.shape[0], len(SUPPORTED_EDGES)), dtype=torch.float, device=device)
    for edge in range(len(SUPPORTED_EDGES)):
        node_edge_node_tar[:, :, edge] = torch.matmul(node_edge_tar[:, :, edge], node_tar.float().t())
    node_edge_node_loss = sum(squared_difference(torch.sum(node_edge_node_preds, [0, 1]), torch.sum(node_edge_node_tar, [0, 1])))
    return node_edge_loss

def approximate_recon_loss(node_targets, node_preds, triu_targets, triu_preds):
    """
    See: https://github.com/seokhokang/graphvae_approx/
    """
    onehot_node_targets = to_one_hot(node_targets, SUPPORTED_ATOMS)
    onehot_triu_targets = to_one_hot(triu_targets, ["None"] + SUPPORTED_EDGES)
    node_matrix_shape = (MAX_MOLECULE_SIZE, (len(SUPPORTED_ATOMS) + 1))
    node_preds_matrix = node_preds.reshape(node_matrix_shape)
    edge_matrix_shape = (int((MAX_MOLECULE_SIZE * (MAX_MOLECULE_SIZE - 1)) / 2), len(SUPPORTED_EDGES) + 1)
    triu_preds_matrix = triu_preds.reshape(edge_matrix_shape)
    node_preds_reduced = torch.sum(node_preds_matrix[:, :9], 0)
    node_targets_reduced = torch.sum(onehot_node_targets, 0)
    triu_preds_reduced = torch.sum(triu_preds_matrix[:, 1:], 0)
    triu_targets_reduced = torch.sum(onehot_triu_targets[:, 1:], 0)
    node_loss = sum(squared_difference(node_preds_reduced, node_targets_reduced.float()))
    edge_loss = sum(squared_difference(triu_preds_reduced, triu_targets_reduced.float()))
    node_edge_loss = calculate_node_edge_pair_loss(onehot_node_targets, onehot_triu_targets, node_preds_matrix, triu_preds_matrix)
    approx_loss = node_loss + edge_loss + node_edge_loss
    if all(node_targets_reduced == node_preds_reduced.int()) and all(triu_targets_reduced == triu_preds_reduced.int()):
        print("Reconstructed all edges: ", node_targets_reduced)
        print("and all nodes: ", node_targets_reduced)
    return approx_loss

def gvae_loss(triu_logits, node_logits, edge_index, edge_types, node_types, mu, logvar, batch_index, kl_beta):
    """
    Calculates the loss for the graph variational autoencoder,
    consisting of a node loss, an edge loss and the KL divergence.
    """
    batch_edge_targets = torch.squeeze(to_dense_adj(edge_index))
    num_edges = edge_index.shape[1]
    if edge_types.shape[0] < num_edges:
        print(f"Warning: edge_types ({edge_types.shape[0]}) is smaller than number of edges ({num_edges})")
        edge_types = torch.nn.functional.pad(edge_types, (0, 0, 0, num_edges - edge_types.shape[0]))
    elif edge_types.shape[0] > num_edges:
        print(f"Warning: edge_types ({edge_types.shape[0]}) is larger than number of edges ({num_edges})")
        edge_types = edge_types[:num_edges]
    batch_edge_targets[edge_index[0], edge_index[1]] = edge_types[:, 1].float()
    graph_size = MAX_MOLECULE_SIZE * (len(SUPPORTED_ATOMS) + 1)
    graph_triu_size = int((MAX_MOLECULE_SIZE * (MAX_MOLECULE_SIZE - 1)) / 2) * (len(SUPPORTED_EDGES) + 1)
    batch_recon_loss = []
    triu_indices_counter = 0
    graph_size_counter = 0
    for graph_id in torch.unique(batch_index):
        triu_targets, node_targets = slice_graph_targets(graph_id, batch_edge_targets, node_types, batch_index)
        triu_preds, node_preds = slice_graph_predictions(triu_logits, node_logits, graph_triu_size, triu_indices_counter, graph_size, graph_size_counter)
        triu_indices_counter = triu_indices_counter + graph_triu_size
        graph_size_counter = graph_size_counter + graph_size
        recon_loss = approximate_recon_loss(node_targets, node_preds, triu_targets, triu_preds)
        batch_recon_loss.append(recon_loss)
    num_graphs = torch.unique(batch_index).shape[0]
    batch_recon_loss = torch.true_divide(sum(batch_recon_loss), num_graphs)
    kl_divergence = kl_loss(mu, logvar)
    return batch_recon_loss + kl_beta * kl_divergence, kl_divergence

def tensor_to_symbols(node_types_tensor):
    """
    Convert a tensor of atomic numbers to a list of element symbols.
    """
    atomic_numbers = node_types_tensor.numpy().astype(int)
    symbols = [Chem.GetPeriodicTable().GetElementSymbol(int(num)) for num in atomic_numbers]
    return symbols

def triu_to_dense(adjacency_triu, num_nodes):
    """
    Converts an upper triangular adjacency matrix to a dense adjacency matrix.
    """
    adjacency_matrix = torch.zeros((num_nodes, num_nodes), dtype=torch.int)
    idx = 0
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            adjacency_matrix[i, j] = adjacency_triu[idx].item()
            adjacency_matrix[j, i] = adjacency_triu[idx].item()
            idx += 1
    return adjacency_matrix

def random_bond_type():
    """
    Randomly selects a bond type (single, double, or triple).
    """
    bond_types = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE]
    return random.choice(bond_types)

def can_add_bond(element_symbol, current_bonds):
    """
    Checks if a bond can be added based on the atom's valence and current bonds.
    """
    return current_bonds < valence_dict.get(element_symbol, 0)

class Atom:
    def __init__(self, symbol, valence, atomic_number,inRing):
        self.symbol = symbol
        self.valence = valence
        self.atomic_number = atomic_number
        self.inRing = inRing

    def return_symbol(self):
        return self.symbol
    def return_valence(self):
        return self.valence
    def return_atomic_number(self):
        return self.valence
    def return_inRing(self):
        return self.inRing
# Function to create an RDKit molecule and return its SMILES representation
def tensor_to_atoms(tensor):
    atoms = []
    for atomno in tensor:
        if atomno:
            if atomno == 6:
                symbol = 'C'
            if atomno == 7:
                symbol = 'N'
            if atomno == 8:
                symbol = 'O'
            if atomno == 9:
                symbol = 'F'
            if atomno == 15:
                symbol = 'P'
            if atomno == 16:
                symbol = 'S'
            if atomno == 17:
                symbol = 'Cl'
            if atomno == 35:
                symbol = 'Br'
            if atomno == 53:
                symbol = 'I'
            valence = valence_dict.get(symbol)
            atoms.append(Atom(symbol, valence, atomno,False))
    return atoms

def graph_representation_to_molecule(tensor):
    # Create an empty RDKit molecule
    mol = Chem.RWMol()
    carbon_indices = []
    atoms=[]
    atomattributes = tensor_to_atoms(tensor)
    for atom in atomattributes:
        atm = mol.AddAtom(Chem.Atom(atom.return_symbol()))
        atoms.append(atm)
    counter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'C':
            carbon_indices.append(counter)
        counter +=1
    counter = 0
    for carbons in carbon_indices:
        if counter+1<len(carbon_indices) and carbon_indices[counter+1]<len(atoms) and counter<6:
            if counter%2 == 0:
                mol.AddBond(atoms[carbons], atoms[carbon_indices[counter+1]], Chem.BondType.SINGLE)
                atomattributes[carbons].valence-=1
                atomattributes[carbon_indices[counter+1]].valence -= 1
                atomattributes[carbons].inRing -= True
                atomattributes[carbon_indices[counter + 1]].inRing -= True

            else:
                mol.AddBond(atoms[carbons], atoms[carbon_indices[counter+1]], Chem.BondType.DOUBLE)
                atomattributes[carbons].inRing -= True
                atomattributes[carbon_indices[counter+1]].inRing -= True
                atomattributes[carbons].valence -= 2
                atomattributes[carbon_indices[counter + 1]].valence -= 2
        counter += 1
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        for atom in atomattributes:
            if atom.return_symbol() == 'C' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
                carboncounter + 1] < len(atoms) and counter < len(atomattributes):
                if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                    carbon_indices[carboncounter + 1]].return_valence() > 0:
                    if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                        mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                        atomattributes[counter].valence -= 1
                        atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                        carbon_indices.append(atoms[counter])
            counter += 1
            carboncounter += 1

    #Oxygen
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'O' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    #Chlorine
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'Cl' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
    if carboncounter == 6:
        carboncounter = 0
    # Sulfur
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'S' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0
    # Nitrogen
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'N' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter<len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    #Bromine
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'Br' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    #Florine
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'F' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    # Phosphorus
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'P' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    #Iodine
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'I' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0
    atoms_to_remove = []
    for atom in mol.GetAtoms():

        if atom.GetDegree() == 0:  # If the atom has no bonds (degree 0)
            atoms_to_remove.append(atom.GetIdx())

        # Remove atoms in reverse order to avoid indexing issues
    for atom_idx in sorted(atoms_to_remove, reverse=True):
        mol.RemoveAtom(atom_idx)

    img = Draw.MolToImage(mol)
    smiles = Chem.MolToSmiles(mol)
    print(smiles)
    return mol
    AllChem.Compute2DCoords(mol)
    rings = mol.GetRingInfo().AtomRings()
    carbon_rings = [ring for ring in rings if all(mol.GetAtomWithIdx(idx).GetSymbol() == 'C' for idx in ring)]

    # Reorder the SMILES string to create rings with carbon blocks
    reordered_smiles = reorder_smiles_to_create_rings(mol_representation, atom_indices)

    # Print the original and reordered SMILES representations
    print("Original SMILES Representation:", smiles_representation)
    print("Reordered SMILES Representation:", reordered_smiles)
def check_carbon_polymer(arr):
    first_element = arr[0]
    for element in arr:
        if element != first_element:
            return False
    return True
def graph_to_molecule(tensor):
 # Create an empty RDKit molecule
    mol = Chem.RWMol()
    carbon_indices = []
    atoms=[]
    if check_carbon_polymer(tensor) == True:
        counter =0;
        for atom in tensor:
            if not (counter%6==0):
                tensor[counter] = random.choice(ATOMIC_NUMBERS)

    atomattributes = tensor_to_atoms(tensor)

    for atom in atomattributes:
        atm = mol.AddAtom(Chem.Atom(atom.return_symbol()))
        atoms.append(atm)
    counter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'C':
            carbon_indices.append(counter)
        counter +=1
    counter = 0
    for carbons in carbon_indices:
        if counter+1<len(carbon_indices) and carbon_indices[counter+1]<len(atoms) and counter<6:
            if counter%2 == 0:
                mol.AddBond(atoms[carbons], atoms[carbon_indices[counter+1]], Chem.BondType.SINGLE)
                atomattributes[carbons].valence-=1
                atomattributes[carbon_indices[counter+1]].valence -= 1
                atomattributes[carbons].inRing -= True
                atomattributes[carbon_indices[counter + 1]].inRing -= True

            else:
                mol.AddBond(atoms[carbons], atoms[carbon_indices[counter+1]], Chem.BondType.DOUBLE)
                atomattributes[carbons].inRing -= True
                atomattributes[carbon_indices[counter+1]].inRing -= True
                atomattributes[carbons].valence -= 2
                atomattributes[carbon_indices[counter + 1]].valence -= 2
        counter += 1
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        for atom in atomattributes:
            if atom.return_symbol() == 'C' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
                carboncounter + 1] < len(atoms) and counter < len(atomattributes):
                if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                    carbon_indices[carboncounter + 1]].return_valence() > 0:
                    if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                        mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                        atomattributes[counter].valence -= 1
                        atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                        carbon_indices.append(atoms[counter])
            counter += 1
            carboncounter += 1

    #Oxygen
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == tensor and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    #Chlorine
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'Cl' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
    if carboncounter == 6:
        carboncounter = 0
    # Sulfur
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'S' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0
    # Nitrogen
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'N' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter<len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    #Bromine
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'Br' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    #Florine
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'F' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    # Phosphorus
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'P' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0

    #Iodine
    counter = 0
    carboncounter = 0
    for atom in atomattributes:
        if atom.return_symbol() == 'I' and carboncounter + 1 < len(carbon_indices) and carbon_indices[
            carboncounter + 1] < len(atoms) and counter < len(atomattributes):
            if random.randint(0, 10) > 5 and atomattributes[counter].return_valence() > 0 and atomattributes[
                carbon_indices[carboncounter + 1]].return_valence() > 0:
                if (mol.GetBondBetweenAtoms(atoms[counter], atoms[carbon_indices[carboncounter + 1]]) == None):
                    mol.AddBond(atoms[counter], atoms[carbon_indices[carboncounter + 1]], Chem.BondType.SINGLE)
                    atomattributes[counter].valence -= 1
                    atomattributes[carbon_indices[carboncounter + 1]].valence -= 1
                    carbon_indices.append(atoms[counter])
        counter += 1
        carboncounter += 1
        if carboncounter == 6:
            carboncounter = 0
    atoms_to_remove = []
    for atom in mol.GetAtoms():

        if atom.GetDegree() == 0:  # If the atom has no bonds (degree 0)
            atoms_to_remove.append(atom.GetIdx())

        # Remove atoms in reverse order to avoid indexing issues
    for atom_idx in sorted(atoms_to_remove, reverse=True):
        mol.RemoveAtom(atom_idx)

    img = Draw.MolToImage(mol)
    smiles = Chem.MolToSmiles(mol)
    print(smiles)
    return mol
    AllChem.Compute2DCoords(mol)
    rings = mol.GetRingInfo().AtomRings()
    carbon_rings = [ring for ring in rings if all(mol.GetAtomWithIdx(idx).GetSymbol() == 'C' for idx in ring)]

    # Reorder the SMILES string to create rings with carbon blocks
    reordered_smiles = reorder_smiles_to_create_rings(mol_representation, atom_indices)

    # Print the original and reordered SMILES representations
    print("Original SMILES Representation:", smiles_representation)
    print("Reordered SMILES Representation:", reordered_smiles)

def graph_smiles(mol):
    # Draw the molecule using RDKit
    img = Draw.MolToImage(mol)

    # Display the image with Matplotlib
    plt.figure(figsize=(50, 50))
    plt.imshow(img)
    plt.axis('off')
    plt.show()
if __name__ == "__main__":
    mol = Chem.RWMol()
    print(tensor_to_atoms(([35., 35., 15., 8., 17., 7., 7., 35., 8., 35., 6., 35., 8., 35.,
                            16., 8., 35., 16., 6., 6., 35., 16., 8., 35., 35., 15., 15., 6.,
                            7., 6., 9., 17., 15., 8., 16., 9., 17., 15., 16., 16., 6., 17.,
                            53., 6., 16., 16., 35., 7., 15., 7.]))[0].return_symbol())
    mol == graph_representation_to_molecule([35., 35., 15.,  8., 17.,  7.,  7., 35.,  8., 35.,  6., 35.,  8., 35.,
        16.,  8., 35., 16.,  6.,  6., 35., 16.,  8., 35., 35., 15., 15.,  6.,
         7.,  6.,  9., 17., 15.,  8., 16.,  9., 17., 15., 16., 16.,  6., 17.,
        53.,  6., 16., 16., 35.,  7., 15.,  7.])
    graph_smiles(mol)
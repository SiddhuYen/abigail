import pandas as pd
import torch
import torch_geometric
from torch_geometric.data import Dataset, Data
import numpy as np
import os
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.utils import dense_to_sparse

print(f"Torch version: {torch.__version__}")
print(f"Cuda available: {torch.cuda.is_available()}")
print(f"Torch geometric version: {torch_geometric.__version__}")

class MoleculeDataset(Dataset):
    def __init__(self, root, filename, test=False, transform=None, pre_transform=None):
        self.test = test
        self.filename = filename
        super(MoleculeDataset, self).__init__(root, transform, pre_transform)

    @property
    def raw_file_names(self):
        return [self.filename]

    @property
    def processed_file_names(self):
        self.data = pd.read_csv(self.raw_paths[0]).reset_index()
        if self.test:
            return [f'data_test_{i}.pt' for i in list(self.data.index)]
        else:
            return [f'data_{i}.pt' for i in list(self.data.index)]

    def download(self):
        pass

    def process(self):
        self.data = pd.read_csv(self.raw_paths[0]).reset_index()
        for index, row in tqdm(self.data.iterrows(), total=self.data.shape[0]):
            mol = Chem.MolFromSmiles(row["Canonical SMILES"])
            if mol is None:
                continue
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.UFFOptimizeMolecule(mol)

            # Featurize molecule
            node_features = self.get_node_features(mol)
            edge_index, edge_attr = self.get_edge_info(mol)

            data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
            data.y = self._get_label(row["Targeting-protein"])
            data.smiles = row["Canonical SMILES"]
            self._validate_data(data)
            if self.test:
                torch.save(data, os.path.join(self.processed_dir, f'data_test_{index}.pt'))
            else:
                torch.save(data, os.path.join(self.processed_dir, f'data_{index}.pt'))

    def get_node_features(self, mol):
        all_node_feats = []
        for atom in mol.GetAtoms():
            node_feats = [
                atom.GetAtomicNum(),  # Atomic number
                atom.GetSymbol(),  # Element type
                atom.GetTotalValence(),  # Valence electrons
                atom.GetDoubleProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else 0.0,  # Electronegativity
                atom.GetDoubleProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else 0.0,  # Covalent radius
                atom.GetHybridization(),  # Hybridization state
                atom.GetFormalCharge(),  # Formal charge
                atom.IsInRing()  # In ring structure
            ]
            print(node_feats)
            all_node_feats.append(node_feats)
        return torch.tensor(all_node_feats, dtype=torch.float)

    def get_edge_info(self, mol):
        num_atoms = mol.GetNumAtoms()
        adj = np.zeros((num_atoms, num_atoms), dtype=np.float32)
        edge_feats = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            adj[i, j] = 1
            adj[j, i] = 1
            edge_feats.append([bond.GetBondTypeAsDouble()])
        edge_index, _ = dense_to_sparse(torch.tensor(adj))
        return edge_index, torch.tensor(edge_feats, dtype=torch.float)

    def _get_label(self, label):
        label = np.asarray([label])
        return torch.tensor(label, dtype=torch.int64)

    def _validate_data(self, data):
        node_feature_dim = data.x.shape[1]
        if not hasattr(self, 'node_feature_dim'):
            self.node_feature_dim = node_feature_dim
        if node_feature_dim != self.node_feature_dim:
            raise ValueError(f"Inconsistent node feature dimensions: expected {self.node_feature_dim}, got {node_feature_dim}")

    def len(self):
        return self.data.shape[0]

    def get(self, idx):
        if self.test:
            data = torch.load(os.path.join(self.processed_dir, f'data_test_{idx}.pt'))
        else:
            data = torch.load(os.path.join(self.processed_dir, f'data_{idx}.pt'))
        return data
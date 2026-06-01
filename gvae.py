import torch
import torch.nn as nn
from rdkit import Chem
import random
from rdkit.Chem import Draw
from rdkit.Chem import AllChem

from utils import tensor_to_atoms


class BondPredictionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(BondPredictionModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return self.sigmoid(x)

model = BondPredictionModel(input_dim=5, hidden_dim=32)


def predict_bond(atom1, atom2, atom_features):
    features = torch.cat((atom_features[atom1], atom_features[atom2]), dim=0)
    bond_prediction = model(features)
    return bond_prediction.item() > 0.5


def graph_representation_to_molecule(tensor):
    mol = Chem.RWMol()
    carbon_indices = []
    atoms = []
    atomattributes = tensor_to_atoms(tensor)

    for atom in atomattributes:
        atm = mol.AddAtom(Chem.Atom(atom.return_symbol()))
        atoms.append(atm)

    carbon_indices = [idx for idx, atom in enumerate(atomattributes) if atom.return_symbol() == 'C']

    for i in range(len(carbon_indices)):
        for j in range(i + 1, len(carbon_indices)):
            if predict_bond(carbon_indices[i], carbon_indices[j], tensor):
                mol.AddBond(atoms[carbon_indices[i]], atoms[carbon_indices[j]], Chem.BondType.SINGLE)
                atomattributes[carbon_indices[i]].valence -= 1
                atomattributes[carbon_indices[j]].valence -= 1

    for atom in atomattributes:
        if atom.return_symbol() in ['O', 'N', 'Cl','P','S','Br','I']:
            connected_carbon_idx = random.choice(carbon_indices)
            if predict_bond(atom, connected_carbon_idx, tensor):
                mol.AddBond(atoms[atom.idx], atoms[connected_carbon_idx], Chem.BondType.SINGLE)
                atomattributes[atom.idx].valence -= 1
                atomattributes[connected_carbon_idx].valence -= 1

    atoms_to_remove = []
    for atom in mol.GetAtoms():
        if atom.GetDegree() == 0:
            atoms_to_remove.append(atom.GetIdx())

    for atom_idx in sorted(atoms_to_remove, reverse=True):
        mol.RemoveAtom(atom_idx)

    AllChem.Compute2DCoords(mol)

    smiles = Chem.MolToSmiles(mol)
    print(f"Generated SMILES: {smiles}")

    img = Draw.MolToImage(mol)
    img.show()

    return mol

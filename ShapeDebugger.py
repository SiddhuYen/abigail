import deepchem as dc
from rdkit import Chem

# Initialize the featurizer
featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)

# Example SMILES string
smiles = "CCO"  # Ethanol
mol = Chem.MolFromSmiles(smiles)

# Featurize the molecule
featurized_mol = featurizer.featurize([mol])[0]

# Inspect the number of features for each atom
num_atom_features = featurized_mol.node_features.shape[1]
print("Number of atom features:", num_atom_features)

DEVICE = "cpu"

# Supported edge types
SUPPORTED_EDGES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]

# Supported atoms
SUPPORTED_ATOMS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
ATOMIC_NUMBERS =  [6, 7, 8, 9, 15, 16, 17, 35, 53]
valence_dict = {
    "H": 1,
    "C": 4,
    "N": 3,
    "O": 2,
    "F": 1,
    "P": 3,
    "S": 2,
    "Cl":1,
    "Br": 1,
    "I": 1,
}

MAX_MOLECULE_SIZE = 50

DISABLE_RDKIT_WARNINGS = True
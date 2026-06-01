from rdkit import Chem
from rdkit.Chem import Draw
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO


def smiles_to_image(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)  # Convert SMILES to molecule
        if mol is None:
            raise ValueError("Invalid SMILES string")

        img = Draw.MolToImage(mol, size=(300, 300))

        # Display the image using matplotlib
        plt.figure(figsize=(3, 3))
        plt.imshow(img)
        plt.axis("off")
        plt.show()
    except Exception as e:
        print(f"Error: {e}")


# Example usage


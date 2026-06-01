import torch
import numpy as np


# Assuming the InhibitionClassifier model and smiles_to_features function are already defined

# Function to predict inhibition from a SMILES string
def predict_inhibition(smiles, model_path='best_model.pth'):
    # Convert SMILES to molecular features
    features = smiles_to_features(smiles)
    features = np.array(features, dtype=np.float32)

    # Convert features to a torch tensor
    features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)  # Add batch dimension

    # Load the trained model
    model = InhibitionClassifier()
    model.load_state_dict(torch.load(model_path))
    model.eval()  # Set the model to evaluation mode

    # Perform the prediction
    with torch.no_grad():
        output = model(features_tensor)

    # Since it's a binary classification, output will be a probability (between 0 and 1)
    probability = output.item()  # Convert tensor to scalar value

    # Interpretation: If probability is above 0.5, classify as an inhibitor
    if probability > 0.5:
        print(f"The molecule is likely an inhibitor with a probability of {probability:.4f}.")
    else:
        print(f"The molecule is likely not an inhibitor with a probability of {probability:.4f}.")

    return probability


# Example usage:
smiles = "CCO"  # Ethanol as an example
predict_inhibition(smiles)

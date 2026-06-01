import json
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd
import numpy as np
from Visualize import smiles_to_image
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


# Function to convert SMILES to molecular descriptors
def smiles_to_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return [
            Descriptors.MolWt(mol),  # Molecular Weight
            Descriptors.NumRotatableBonds(mol),  # Number of Rotatable Bonds
            Descriptors.TPSA(mol),  # Topological Polar Surface Area
            Descriptors.MolLogP(mol),  # LogP (Hydrophobicity)
            Descriptors.HeavyAtomCount(mol),  # Number of Heavy Atoms
            Descriptors.FractionCSP3(mol),  # Fraction of sp3 Carbon
            Descriptors.NumHAcceptors(mol),  # Number of Hydrogen Bond Acceptors
            Descriptors.NumHDonors(mol),  # Number of Hydrogen Bond Donors
            Descriptors.RingCount(mol)  # Number of Rings
        ]
    else:
        return [0] * 9  # Default values for invalid SMILES


# Custom Dataset class
class SMILESDataset(Dataset):
    def __init__(self, file_path, test=False):
        self.data = pd.read_csv(file_path)
        self.features = np.array([smiles_to_features(smiles) for smiles in self.data['Canonical SMILES']])
        self.labels = np.array(self.data['Targeting-protein'], dtype=np.float32)

        if test:
            self.features = self.features[:600]
            self.labels = self.labels[:600]
        else:
            self.features = self.features[600:]
            self.labels = self.labels[600:]

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return torch.tensor(self.features[idx], dtype=torch.float32), torch.tensor(self.labels[idx],
                                                                                   dtype=torch.float32)


class InhibitionClassifier(nn.Module):
    def __init__(self, input_size=9):
        super(InhibitionClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x


def train_model(dataset_path, epochs=20000, batch_size=16, learning_rate=0.001):
    arr=[]
    train_dataset = SMILESDataset(dataset_path)
    test_dataset = SMILESDataset(dataset_path, test=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = InhibitionClassifier()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_history = []
    for epoch in range(epochs):
        correct = 0
        total = 0
        total_loss = 0
        for features, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(features).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            predictions = (outputs >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
        accuracy = correct / total
        arr.append(accuracy)

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader):.4f}, Accuracy: {accuracy:.2f}")
    torch.save(model.state_dict(), f'model_weights_epoch_{epoch}.pth')
    return model,arr


def predict_inhibition(smiles, model_path='model_weights_epoch_9.pth'):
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
        return True
    else:
        print(f"The molecule is likely not an inhibitor with a probability of {probability:.4f}.")

        return False

def evaluate_model(model, dataset_path):
    test_dataset = SMILESDataset(dataset_path, test=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in test_loader:
            outputs = model(features).squeeze()
            predictions = (outputs >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total * 100
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy


# Example usage
#model,arr = train_model("/Users/Siddhu/Desktop/AB Drugs/ABYN.csv")
#print(evaluate_model(model, "/Users/Siddhu/Desktop/AB Drugs/ABYN.csv"))
#print(arr)
#breakpoint()
strings = [
    'CC1=C(C)C(P)=C(O)C(=CO)C1',
    'CC(N)=C(N)C(O)=C(F)C(S)=C(F)Br',
    'C=C(O)C(N)=C(Br)C(N)=C(C)Br',
    'CC(=CC(O)=CO)C(N)=C(C)I',
    'CC(C)=C(C)C(C)=C(O)C(O)=C(P)Br',
'CC1=CC(=C(C)O)C(O)=C1O',
'CC1=CC(F)=C(C)C1=C(C)O',
'CC(O)=C(C)C(C)=C(Br)C(O)=C(O)P',

'CC(=CC(N)=C(C)Br)C(Cl)=C(C)O',

'CC=C1C(C)=C(C)C(Br)=C1CC',




           ]


counter =0
for string in strings:
    counter+=1
    isInhibitor = predict_inhibition(string, model_path="model_weights_epoch_9999.pth")

    if isInhibitor:
        print("New Molecule")
        smiles_to_image(string)
        mol = Chem.MolFromSmiles(string)
        print(Descriptors.MolLogP(mol))
        print(Descriptors.MolWt(mol))
        print(Descriptors.NumHDonors(mol))
        print(Descriptors.NumHAcceptors(mol))
        print(Descriptors.TPSA(mol))
        print(string)
        print(CalcMolFormula(Chem.MolFromSmiles(string)))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd
import numpy as np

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
        return torch.tensor(self.features[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.float32)

# Define train and test datasets
dataset_path = "/Users/Siddhu/Desktop/AB Drugs/ABYN.csv"
train_dataset = SMILESDataset(dataset_path, test=False)
test_dataset = SMILESDataset(dataset_path, test=True)

# Create data loaders
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Define the model
class InhibitionClassifier(nn.Module):
    def __init__(self, input_size=9):
        super(InhibitionClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, 16)
        self.bn1 = nn.BatchNorm1d(16)  # Batch normalization
        self.fc2 = nn.Linear(16, 8)
        self.bn2 = nn.BatchNorm1d(8)
        self.fc3 = nn.Linear(8, 1)
        self.dropout = nn.Dropout(p=0.3)  # Dropout layer
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)  # Dropout after activation
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.sigmoid(self.fc3(x))
        return x

# Initialize model
model = InhibitionClassifier()

# Define loss and optimizer
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-3)  # Lower LR + L2 regularization

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

# Training loop with Early Stopping
epochs = 2000
best_val_loss = float('inf')
patience = 50  # Stop training if val loss doesn't improve for 10 epochs
counter = 0

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for features, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(features).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Validation step
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for features, labels in test_loader:
            outputs = model(features).squeeze()
            loss = criterion(outputs, labels)
            val_loss += loss.item()
    val_loss /= len(test_loader)

    # Adjust learning rate
    scheduler.step()

    print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {total_loss / len(train_loader):.4f}, Val Loss: {val_loss:.4f}")

    # Early stopping
    '''
        if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0  # Reset patience counter
        torch.save(model.state_dict(), 'best_model.pth')  # Save best model
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break
            '''

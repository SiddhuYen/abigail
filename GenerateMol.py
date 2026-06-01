import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Batch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import AllChem


class GVAE(nn.Module):
    def __init__(self,
                 node_input_dim=6,  # From x shape: 6 features per node
                 edge_input_dim=3,  # From edge_attr shape: 3 features per edge
                 hidden_dim=32,
                 latent_dim=16,
                 max_nodes=10,
                 atom_types=['C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br']):
        super(GVAE, self).__init__()

        # Store dimensions for reference
        self.node_input_dim = node_input_dim
        self.edge_input_dim = edge_input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.max_nodes = max_nodes
        self.atom_types = atom_types

        # Calculate total sizes for nodes and edges
        self.total_node_dim = max_nodes * node_input_dim
        # For a complete graph with max_nodes
        self.max_edges = max_nodes * (max_nodes - 1) // 2
        self.total_edge_dim = self.max_edges * edge_input_dim

        # Encoder layers
        self.node_encoder = nn.Sequential(
            nn.Linear(node_input_dim, hidden_dim),
            nn.ReLU(),
        )

        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.ReLU(),
        )

        # Graph convolution layers
        self.convs = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim),
            GCNConv(hidden_dim, hidden_dim)
        ])

        # Pooling layer
        self.pool = global_mean_pool

        # VAE components
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_var = nn.Linear(hidden_dim, latent_dim)

        # Decoder layers - explicitly generate all nodes and edges
        self.node_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, self.total_node_dim)
        )

        self.edge_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, self.total_edge_dim)
        )

    def encode(self, x, edge_attr, edge_index, batch):
        # Encode nodes and edges
        h = self.node_encoder(x)
        edge_h = self.edge_encoder(edge_attr)

        # Apply graph convolutions
        for conv in self.convs:
            h = conv(h, edge_index)
            h = F.relu(h)

        # Pool node features to graph representation
        h_graph = self.pool(h, batch)

        # Get latent parameters
        return self.fc_mu(h_graph), self.fc_var(h_graph)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z):
        # Decode all node features at once
        node_logits = self.node_decoder(z)

        # Decode all edge features at once
        edge_logits = self.edge_decoder(z)

        return edge_logits, node_logits

    def forward(self, x, edge_attr, edge_index, batch):
        # Ensure input tensor dimensions are correct
        if x.dim() == 1:
            x = x.unsqueeze(1)
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(1)

        # Run model
        mu, logvar = self.encode(x, edge_attr, edge_index, batch)
        z = self.reparameterize(mu, logvar)
        edge_logits, node_logits = self.decode(z)

        return edge_logits, node_logits, mu, logvar

    def _one_hot_encode(self, atom_type):
        """Convert atom type to one-hot encoding"""
        encoding = [0] * len(self.atom_types)
        if atom_type in self.atom_types:
            idx = self.atom_types.index(atom_type)
            encoding[idx] = 1
        return encoding

    def _decode_atom_type(self, features):
        """Convert node features to atom type"""
        # For simplicity, take the max value's index as the atom type
        atom_idx = torch.argmax(features[:len(self.atom_types)]).item()
        return self.atom_types[atom_idx]

    def _decode_bond_type(self, features):
        """Convert edge features to bond type"""
        # Assuming edge features encode bond type
        # This is a simple implementation - you may need to adapt it
        if len(features) == 0:
            return None
        elif features[0] > 0.5:  # Single bond
            return Chem.rdchem.BondType.SINGLE
        elif len(features) > 1 and features[1] > 0.5:  # Double bond
            return Chem.rdchem.BondType.DOUBLE
        elif len(features) > 2 and features[2] > 0.5:  # Triple bond
            return Chem.rdchem.BondType.TRIPLE
        else:
            return None  # No bond

    def _construct_molecule(self, node_features, edge_features, num_nodes):
        """Convert node and edge features to an RDKit molecule"""
        mol = Chem.RWMol()

        # Add atoms based on node features
        for i in range(num_nodes):
            if i < len(node_features):
                node_feature = node_features[i]
                atom_type = self._decode_atom_type(node_feature)
                atom = Chem.Atom(atom_type)
                mol.AddAtom(atom)

        # Get the actual number of atoms added
        actual_num_nodes = mol.GetNumAtoms()

        # Add bonds based on edge features
        edge_idx = 0
        for i in range(actual_num_nodes):
            for j in range(i + 1, actual_num_nodes):
                if edge_idx < len(edge_features):  # Protect against index errors
                    # Check if edge exists with probability above threshold
                    if len(edge_features[edge_idx]) > 0 and edge_features[edge_idx][0] > 0.5:  # Using threshold of 0.5
                        bond_type = self._decode_bond_type(edge_features[edge_idx])
                        if bond_type is not None:
                            mol.AddBond(i, j, bond_type)
                    edge_idx += 1
                else:
                    break

        # Sanitize and return molecule
        try:
            Chem.SanitizeMol(mol)
            return mol
        except:
            return None

    def sample_mols(self, num=10):
        """Generate molecules from random latent vectors"""
        molecules = []
        mol_edge_logits = []
        mol_node_logits = []

        with torch.no_grad():
            for _ in range(num):
                z = torch.randn(1, self.latent_dim).to(next(self.parameters()).device)
                edge_logits, node_logits = self.decode(z)

                # Reshape node logits for molecule construction
                node_features = torch.sigmoid(node_logits).view(self.max_nodes, self.node_input_dim)

                # Reshape edge logits
                edge_features = torch.sigmoid(edge_logits).view(self.max_edges, self.edge_input_dim)

                # Construct molecule
                mol = self._construct_molecule(node_features, edge_features, self.max_nodes)
                if mol is not None:
                    molecules.append(mol)
                    mol_edge_logits.append(edge_logits)
                    mol_node_logits.append(node_logits)

        return molecules, mol_edge_logits, mol_node_logits

    def compute_loss(self, pred_edge_logits, pred_node_logits, true_edge_attr, true_x, mu, logvar, batch, beta=0.01):
        """Compute VAE loss: reconstruction loss + KL divergence"""
        # Ensure shapes match for loss calculation
        if true_x.dim() == 2 and pred_node_logits.dim() == 1:
            pred_node_logits = pred_node_logits.unsqueeze(0)

        if true_edge_attr.dim() == 2 and pred_edge_logits.dim() == 1:
            pred_edge_logits = pred_edge_logits.unsqueeze(0)

        # Reconstruction loss for nodes
        node_recon_loss = F.mse_loss(pred_node_logits, true_x)

        # Reconstruction loss for edges
        edge_recon_loss = F.mse_loss(pred_edge_logits, true_edge_attr)

        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        # Total loss
        total_loss = node_recon_loss + edge_recon_loss + beta * kl_loss

        return total_loss, node_recon_loss, edge_recon_loss, kl_loss


def train_gvae(model, dataset, optimizer, epochs=100):
    """Train the GVAE model on a dataset"""
    model.train()

    for epoch in range(epochs):
        total_loss = 0

        for batch in dataset:
            optimizer.zero_grad()

            x, edge_attr, edge_index, batch_idx = batch.x, batch.edge_attr, batch.edge_index, batch.batch

            # Forward pass
            pred_edge_logits, pred_node_logits, mu, logvar = model(x, edge_attr, edge_index, batch_idx)

            # Compute loss
            loss, node_loss, edge_loss, kl = model.compute_loss(
                pred_edge_logits, pred_node_logits, edge_attr, x, mu, logvar, batch_idx
            )

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(dataset):.4f}")

    return model


def visualize_molecules(molecules, num_cols=5):
    """Visualize a list of RDKit molecules"""
    if not molecules:
        print("No valid molecules to visualize")
        return None

    # Generate 2D coordinates for molecules
    for mol in molecules:
        AllChem.Compute2DCoords(mol)

    # Create a grid of molecule images
    num_mols = len(molecules)
    num_rows = (num_mols + num_cols - 1) // num_cols

    # Create the image grid
    img = Draw.MolsToGridImage(
        molecules,
        molsPerRow=num_cols,
        subImgSize=(200, 200),
        legends=[f"Mol {i + 1}" for i in range(num_mols)]
    )

    return img


# Example usage:
if __name__ == "__main__":
    # Create model - use appropriate dimensions for your data
    model = GVAE(node_input_dim=6, edge_input_dim=3, hidden_dim=64, latent_dim=32, max_nodes=10)

    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Assume we have a dataset (this is a placeholder - you'll need real data)
    # from torch_geometric.datasets import Some_Molecular_Dataset
    # dataset = Some_Molecular_Dataset(root='path/to/data')
    # dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Example training (commented out since we don't have a real dataset)
    # model = train_gvae(model, dataloader, optimizer, epochs=100)

    # Generate and visualize molecules
    molecules, _, _ = model.sample_mols(num=10)

    print(f"Generated {len(molecules)} valid molecules")

    # Visualize molecules
    img = visualize_molecules(molecules)
    if img:
        # Display or save the image
        img.save('generated_molecules.png')
        print("Molecule visualization saved to 'generated_molecules.png'")
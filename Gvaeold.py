import math
import torch
import torch.nn as nn
from torch_scatter import scatter_softmax
from torch.nn import Linear
from torch_geometric.nn.conv import TransformerConv
from torch_geometric.nn import Set2Set
from torch_geometric.nn import BatchNorm
from config import SUPPORTED_ATOMS, SUPPORTED_EDGES, MAX_MOLECULE_SIZE, ATOMIC_NUMBERS
from utils import graph_representation_to_molecule, to_one_hot
from tqdm import tqdm

class GVAE(nn.Module):
    def __init__(self, encoder_embedding_size=64, latent_embedding_size=128, heads=4,
                 node_input_dim=30,  # From x shape: 30 features per node
                 edge_input_dim=3,  # Updated to match the actual edge attribute dimensions
                 hidden_dim=32,
                 latent_dim=16):
        super(GVAE, self).__init__()
        self.node_input_dim = node_input_dim
        self.edge_input_dim = edge_input_dim
        self.encoder_embedding_size = encoder_embedding_size
        self.edge_dim = None
        self.heads = heads
        self.latent_embedding_size = latent_embedding_size
        self.latent_dim = latent_dim
        self.conv1 = None
        self.conv1_initialized = False
        self.num_edge_types = len(SUPPORTED_EDGES)
        self.num_atom_types = len(SUPPORTED_ATOMS)
        self.max_num_atoms = MAX_MOLECULE_SIZE
        self.atomic_numbers = ATOMIC_NUMBERS
        self.decoder_hidden_neurons = 512
        self.lin_edge = None

        self.bn1 = BatchNorm(self.encoder_embedding_size)

        self.conv2 = TransformerConv(self.encoder_embedding_size,
                                     self.encoder_embedding_size,
                                     heads=self.heads,
                                     concat=False,
                                     beta=True,
                                     edge_dim=self.edge_dim)
        self.conv2.message = self.message  # Add this line
        self.bn2 = BatchNorm(self.encoder_embedding_size)

        self.conv3 = TransformerConv(self.encoder_embedding_size,
                                     self.encoder_embedding_size,
                                     heads=self.heads,
                                     concat=False,
                                     beta=True,
                                     edge_dim=self.edge_dim)
        self.conv3.message = self.message  # Add this line
        self.bn3 = BatchNorm(self.encoder_embedding_size)

        self.conv4 = TransformerConv(self.encoder_embedding_size,
                                     self.encoder_embedding_size,
                                     heads=self.heads,
                                     concat=False,
                                     beta=True,
                                     edge_dim=self.edge_dim)
        self.conv4.message = self.message

        self.pooling = Set2Set(self.encoder_embedding_size, processing_steps=4)

        self.mu_transform = Linear(self.encoder_embedding_size * 2, self.latent_dim)
        self.logvar_transform = Linear(self.encoder_embedding_size * 2, self.latent_dim)

        self.linear_1 = Linear(self.latent_dim, self.decoder_hidden_neurons)
        self.linear_2 = Linear(self.decoder_hidden_neurons, self.decoder_hidden_neurons)

        atom_output_dim = self.max_num_atoms * (self.num_atom_types + 1)
        self.atom_decode = Linear(self.decoder_hidden_neurons, atom_output_dim)

        edge_output_dim = int(((self.max_num_atoms * (self.max_num_atoms - 1)) / 2) * (self.num_edge_types + 1))
        self.edge_decode = Linear(self.decoder_hidden_neurons, edge_output_dim)

    def encode(self, x, edge_attr, edge_index, batch_index):
        x = self.conv1(x, edge_index, edge_attr).relu()
        x = self.bn1(x)
        x = self.conv2(x, edge_index, edge_attr).relu()
        x = self.bn2(x)
        x = self.conv3(x, edge_index, edge_attr).relu()
        x = self.bn3(x)
        x = self.conv4(x, edge_index, edge_attr).relu()

        x = self.pooling(x, batch_index)

        mu = self.mu_transform(x)
        logvar = self.logvar_transform(x)
        return mu, logvar

    def decode_graph(self, graph_z):
        z = self.linear_1(graph_z).relu()
        z = self.linear_2(z).relu()

        atom_logits = self.atom_decode(z)
        edge_logits = self.edge_decode(z)

        return atom_logits, edge_logits

    def decode(self, z, batch_index):
        node_logits = []
        triu_logits = []
        for graph_id in torch.unique(batch_index):
            graph_z = z[graph_id]
            atom_logits, edge_logits = self.decode_graph(graph_z)
            node_logits.append(atom_logits)
            triu_logits.append(edge_logits)

        node_logits = torch.cat(node_logits)
        triu_logits = torch.cat(triu_logits)
        return triu_logits, node_logits

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        else:
            return mu

    def forward(self, x, edge_attr, edge_index, batch_index):
        if not self.conv1_initialized:
            feature_size = x.shape[1]
            self.edge_dim = edge_attr.shape[1]
            if self.conv1 is None or self.conv1.in_channels != feature_size or self.conv1.edge_dim != self.edge_dim:
                print(f"Initializing/Reinitializing conv1 with feature_size: {feature_size}, edge_dim: {self.edge_dim}")
                self.conv1 = TransformerConv(feature_size, self.encoder_embedding_size,
                                             heads=self.heads, concat=False, beta=True, edge_dim=self.edge_dim)
                self.conv1.message = self.message
                self.lin_edge = nn.Linear(self.edge_dim, self.encoder_embedding_size)
            self.lin_edge = nn.Linear(self.edge_dim, self.encoder_embedding_size)
            self.conv1.message = self.message
            self.conv1_initialized = True
        mu, logvar = self.encode(x, edge_attr, edge_index, batch_index)
        z = self.reparameterize(mu, logvar)
        triu_logits, node_logits = self.decode(z, batch_index)
        return triu_logits, node_logits, mu, logvar

    def sample_mols(self, num=10000):
        print("Sampling molecules ... ")
        n_valid = 0
        for _ in tqdm(range(num)):
            z = torch.randn(1, self.latent_embedding_size)
            dummy_batch_index = torch.Tensor([0]).int()
            triu_logits, node_logits = self.decode(z, dummy_batch_index)
            edge_matrix_shape = (int((MAX_MOLECULE_SIZE * (MAX_MOLECULE_SIZE - 1)) / 2), len(SUPPORTED_EDGES) + 1)
            triu_preds_matrix = triu_logits.reshape(edge_matrix_shape)
            triu_preds = torch.argmax(triu_preds_matrix, dim=1)
            node_matrix_shape = (MAX_MOLECULE_SIZE, (len(SUPPORTED_ATOMS) + 1))
            node_preds_matrix = node_logits.reshape(node_matrix_shape)
            node_preds = torch.argmax(node_preds_matrix[:, :9], dim=1)
            node_preds_one_hot = to_one_hot(node_preds, options=ATOMIC_NUMBERS)
            atom_numbers_dummy = torch.Tensor(ATOMIC_NUMBERS).repeat(node_preds_one_hot.shape[0], 1)
            atom_types = torch.masked_select(atom_numbers_dummy, node_preds_one_hot.bool())
            smiles, mol = graph_representation_to_molecule(atom_types, triu_preds.float())
            if smiles and "." not in smiles:
                print("Successfully generated: ", smiles)
                n_valid += 1
        return n_valid

    def message(self, query_i, key_j, value_j, edge_attr, index, ptr, size_i):
        if edge_attr is not None:
            edge_attr = self.lin_edge(edge_attr).view(-1, self.heads, self.encoder_embedding_size // self.heads)
            if edge_attr.size(1) == key_j.size(1) and edge_attr.size(2) == key_j.size(2):
                key_j = key_j + edge_attr

        alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(self.encoder_embedding_size // self.heads)
        alpha = scatter_softmax(alpha, index, dim=0)
        return value_j * alpha.view(-1, self.heads, 1)
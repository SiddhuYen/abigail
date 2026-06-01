import torch
from torch_geometric.data import DataLoader
from inhibitordataset import MoleculeDataset
from tqdm import tqdm
import numpy as np
import mlflow.pytorch
from rdkit import Chem
from utils import (count_parameters, gvae_loss,
                   slice_edge_type_from_edge_feats, slice_atom_type_from_node_feats,
                   graph_representation_to_molecule, to_one_hot)
from Gvaeold import GVAE
from config import DEVICE as device

train_dataset = MoleculeDataset(root="data/", filename="/Users/Siddhu/Desktop/AB Drugs/ABYN.csv")[:600]
test_dataset = MoleculeDataset(root="data/", filename="/Users/Siddhu/Desktop/AB Drugs/ABYN.csv", test=True)[600:]
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

sample_data = train_dataset[0]
node_input_dim = sample_data.x.shape[1]

# Validate that train and test datasets have consistent node feature dimensions
for data in train_dataset:
    assert data.x.shape[1] == node_input_dim, "Inconsistent node feature dimensions in training dataset"
for data in test_dataset:
    assert data.x.shape[1] == node_input_dim, "Inconsistent node feature dimensions in testing dataset"

model = GVAE(
    node_input_dim=node_input_dim,
    hidden_dim=32,
    latent_dim=16,
    encoder_embedding_size=64,
    latent_embedding_size=128,
    heads=4
)

model = model.to(device)
print("Model parameters: ", count_parameters(model))

loss_fn = gvae_loss
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
kl_beta = 0.5

def validate_molecule(mol):
    try:
        Chem.SanitizeMol(mol)
        return True
    except:
        return False

def run_one_epoch(data_loader, type, epoch, kl_beta):
    all_losses = []
    all_kldivs = []

    for _, batch in enumerate(tqdm(data_loader)):
        try:
            batch.to(device)
            optimizer.zero_grad()
            print(f"batch.x.float()shape: {batch.x.float().shape} ")
            print(f"batch.edge_attr.float()shape: {batch.edge_attr.float().shape}")
            print(f"batch.edge_index: {batch.edge_index.shape}")
            print(f"batch.batch: {batch.batch.shape}")
            triu_logits, node_logits, mu, logvar = model(batch.x.float(),
                                                         batch.edge_attr.float(),
                                                         batch.edge_index,
                                                         batch.batch)

            edge_targets = slice_edge_type_from_edge_feats(batch.edge_attr.float())
            node_targets = slice_atom_type_from_node_feats(batch.x.float(), as_index=True)
            loss, kl_div = loss_fn(triu_logits, node_logits,
                                   batch.edge_index, edge_targets,
                                   node_targets, mu, logvar,
                                   batch.batch, kl_beta)
            if type == "Train":
                loss.backward()
                optimizer.step()
            all_losses.append(loss.detach().cpu().numpy())
            all_kldivs.append(kl_div.detach().cpu().numpy())
        except IndexError as error:
            print("Error: ", error)

    if type == "Test":
        print(f"Starting test {epoch}")
        generated_smiles = []
        for _ in tqdm(range(100), desc="Sampling molecules"):
            z = torch.randn(1, model.latent_dim).to(device)
            dummy_batch_index = torch.Tensor([0]).int().to(device)
            triu_logits, node_logits = model.decode(z, dummy_batch_index)
            edge_matrix_shape = (int((model.max_num_atoms * (model.max_num_atoms - 1)) / 2), model.num_edge_types + 1)
            triu_preds_matrix = triu_logits.reshape(edge_matrix_shape)
            triu_preds = torch.argmax(triu_preds_matrix, dim=1)
            node_matrix_shape = (model.max_num_atoms, (model.num_atom_types) + 1)
            node_preds_matrix = node_logits.reshape(node_matrix_shape)
            node_preds = torch.argmax(node_preds_matrix[:, :9], dim=1)
            node_preds_one_hot = to_one_hot(node_preds, options=model.atomic_numbers)
            atom_numbers_dummy = torch.Tensor(model.atomic_numbers).repeat(node_preds_one_hot.shape[0], 1).to(device)
            atom_types = torch.masked_select(atom_numbers_dummy, node_preds_one_hot.bool())
            smiles, mol = graph_representation_to_molecule(atom_types, triu_preds.float())
            if mol and validate_molecule(mol):
                generated_smiles.append(smiles)
        print(f"Generated {len(generated_smiles)} valid molecules out of 100.")
        mlflow.log_metric(key=f"Sampled molecules", value=float(len(generated_smiles)), step=epoch)

    print(f"{type} epoch {epoch} loss: ", np.array(all_losses).mean())
    mlflow.log_metric(key=f"{type} Epoch Loss", value=float(np.array(all_losses).mean()), step=epoch)
    mlflow.log_metric(key=f"{type} KL Divergence", value=float(np.array(all_kldivs).mean()), step=epoch)
    mlflow.pytorch.log_model(model, "model")

    if type == "Train":
        torch.save(model.state_dict(), f'model_weights_epoch_{epoch}.pth')
        print(f'Model weights saved for epoch {epoch}')

with mlflow.start_run() as run:
    for epoch in range(100):
        model.train()
        run_one_epoch(train_loader, type="Train", epoch=epoch, kl_beta=kl_beta)
        if epoch % 5 == 0:
            print("Start test epoch...")
            model.eval()
            run_one_epoch(test_loader, type="Test", epoch=epoch, kl_beta=kl_beta)

    torch.save(model.state_dict(), 'final_model_weights.pth')
    print('Final model weights saved')
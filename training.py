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

strings = []

# Load data
train_dataset = MoleculeDataset(root="data/", filename="/Users/Siddhu/Desktop/AB Drugs/ABYN.csv")[600:]
test_dataset = MoleculeDataset(root="data/", filename="/Users/Siddhu/Desktop/AB Drugs/ABYN.csv", test=True)[:600]
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

sample_data = train_dataset[0]
node_input_dim = sample_data.x.shape[1]
edge_input_dim = sample_data.edge_attr.shape[1]  # Automatically set to the correct input dimension

# Load model
model = GVAE(
    node_input_dim=node_input_dim,
    hidden_dim=32,  # You can adjust this
    latent_dim=16,  # You can adjust this
    encoder_embedding_size=64,
    latent_embedding_size=128,
    heads=4,
    edge_input_dim=edge_input_dim  # Pass the edge_input_dim to the model
)

model = model.to(device)
print("Model parameters: ", count_parameters(model))

# Define loss and optimizer
loss_fn = gvae_loss
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
kl_beta = 0.5


def validate_molecule(mol):
    try:
        Chem.SanitizeMol(mol)
        return True
    except:
        return False


# Train function
def run_one_epoch(data_loader, type, epoch, kl_beta):
    # Store per batch loss and accuracy
    all_losses = []
    all_kldivs = []

    # Iterate over data loader
    for _, batch in enumerate(tqdm(data_loader)):
        # Some of the data points have invalid adjacency matrices
        try:
            # Use GPU
            batch.to(device)
            # Reset gradients
            optimizer.zero_grad()
            # Call model


            # Check the size of the edge_attr tensor before reshaping
            total_elements = batch.edge_attr.numel()

            # Reshape batch.x and batch.edge_attr to ensure the dimensions match
            if batch.x.shape[1] != model.node_input_dim:
                batch.x = batch.x.view(-1, model.node_input_dim)

            # Only reshape edge_attr if the total number of elements is divisible by edge_input_dim
            if total_elements % model.edge_input_dim == 0:
                batch.edge_attr = batch.edge_attr.view(-1, model.edge_input_dim)
            else:
                print(f"Skipping reshape for batch.edge_attr due to incompatible dimensions: {batch.edge_attr.shape}")

            triu_logits, node_logits, mu, logvar = model(batch.x.float(),
                                                         batch.edge_attr.float(),
                                                         batch.edge_index,
                                                         batch.batch)

            # Calculate loss and backpropagate
            edge_targets = slice_edge_type_from_edge_feats(batch.edge_attr.float())
            node_targets = slice_atom_type_from_node_feats(batch.x.float(), as_index=True)
            loss, kl_div = loss_fn(triu_logits, node_logits,
                                   batch.edge_index, edge_targets,
                                   node_targets, mu, logvar,
                                   batch.batch, kl_beta)
            if type == "Train":
                loss.backward()
                optimizer.step()
            # Store loss and metrics
            all_losses.append(loss.detach().cpu().numpy())
            all_kldivs.append(kl_div.detach().cpu().numpy())
        except IndexError as error:
            # For a few graphs, the edge information is not correct
            # Simply skip the batch containing those
            print("Error: ", error)

    # Perform sampling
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
            mol = graph_representation_to_molecule(atom_types)
            if mol and validate_molecule(mol):
                smiles = Chem.MolToSmiles(mol)
                generated_smiles.append(smiles)
                strings.append(smiles)
        #print(f"Generated {len(generated_smiles)} valid molecules out of 10000.")
        mlflow.log_metric(key=f"Sampled molecules", value=float(len(generated_smiles)), step=epoch)

    #print(f"{type} epoch {epoch} loss: ", np.array(all_losses).mean())
    mlflow.log_metric(key=f"{type} Epoch Loss", value=float(np.array(all_losses).mean()), step=epoch)
    mlflow.log_metric(key=f"{type} KL Divergence", value=float(np.array(all_kldivs).mean()), step=epoch)
    mlflow.pytorch.log_model(model, "model")

    # Save model weights
    if type == "Train":
        torch.save(model.state_dict(), f'model_weights_epoch_{epoch}.pth')
        print(f'Model weights saved for epoch {epoch}')


# Run training
with mlflow.start_run() as run:
    for epoch in range(5):
        model.train()
        run_one_epoch(train_loader, type="Train", epoch=epoch, kl_beta=kl_beta)
        model.eval()
        run_one_epoch(train_loader, type="Test", epoch=epoch, kl_beta=kl_beta)
    print(strings)

'''        
        if epoch % 5 == 0:
            print("Start test epoch...")
            model.eval()
            
            run_one_epoch(test_loader, type="Test", epoch=epoch, kl_beta=kl_beta)
'''
    # Save the final model weights
torch.save(model.state_dict(), 'final_model_weights.pth')
print('Final model weights saved')
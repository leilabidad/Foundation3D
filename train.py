import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data import MRIDataset
from model import FeatureExtractor3D

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = MRIDataset(args.dataset_dir)
    loader = DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=2)
    model = FeatureExtractor3D(out_dim=args.out_dim)
    model = nn.DataParallel(model, device_ids=list(range(args.gpus)))
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    for epoch in range(args.epochs):
        total_loss = 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            features = model(batch)
            loss = criterion(features, torch.zeros_like(features))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss {total_loss/len(loader):.4f}")

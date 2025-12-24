import torch
import torch.nn as nn
import torch.optim as optim

class LinearProbe(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)

def train_linear_probe(encoder, loader, device, in_dim, num_classes):
    for p in encoder.parameters():
        p.requires_grad = False

    probe = LinearProbe(in_dim, num_classes).to(device)
    opt = optim.Adam(probe.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(5):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                feats = encoder(x)
            logits = probe(feats)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            feats = encoder(x)
            preds = probe(feats).argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / total

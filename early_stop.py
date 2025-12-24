import torch
from torch.utils.data import DataLoader
from linear_probe import train_linear_probe

class EarlyStopping:
    def __init__(self, patience=3):
        self.best = None
        self.counter = 0
        self.patience = patience
        self.stop = False

    def step(self, score):
        if self.best is None or score > self.best:
            self.best = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

"""Exoplanet finder: 1D CNN on Kepler light curves.
Data: Kaggle "Exoplanet Hunting in Deep Space" -> put exoTrain.csv and exoTest.csv next to this file.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report


def load(path):
    df = pd.read_csv(path)
    y = (df["LABEL"] == 2).astype(np.float32).values
    x = df.drop(columns="LABEL").values.astype(np.float32)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)  # normalise each star
    return torch.tensor(x).unsqueeze(1), torch.tensor(y)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(1, 16, 11, padding=5), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 11, padding=5), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 11, padding=5), nn.ReLU(), nn.AdaptiveMaxPool1d(1),
            nn.Flatten(), nn.Linear(64, 1))

    def forward(self, x):
        return self.f(x).squeeze(1)


if __name__ == "__main__":
    xtr, ytr = load("exoTrain.csv")
    xte, yte = load("exoTest.csv")
    model = Net()
    pos_weight = (ytr == 0).sum() / (ytr == 1).sum()  # planets are rare
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for epoch in range(15):
        model.train()
        for i in torch.randperm(len(xtr)).split(64):
            xb = xtr[i]
            xb = torch.roll(xb, int(torch.randint(0, xb.shape[-1], (1,))), -1)  # augmentation: time shift
            opt.zero_grad(); loss = loss_fn(model(xb), ytr[i]); loss.backward(); opt.step()
        print(f"epoch {epoch} loss {loss.item():.3f}")
    model.eval()
    with torch.no_grad():
        pred = (torch.sigmoid(model(xte)) > 0.5).numpy()
    print(classification_report(yte.numpy(), pred, target_names=["no planet", "planet"]))

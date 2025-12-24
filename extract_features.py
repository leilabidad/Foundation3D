import argparse
import torch
import numpy as np
import nibabel as nib
from models import Encoder

def load_volume(path):
    vol = nib.load(path).get_fdata()
    vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-6)
    vol = torch.tensor(vol, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return vol

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dim", type=int, default=1024)
    parser.add_argument("--out", default="features.npy")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Encoder(args.out_dim).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    vol = load_volume(args.image).to(device)
    with torch.no_grad():
        feat = model(vol).cpu().numpy()

    np.save(args.out, feat)

if __name__ == "__main__":
    main()

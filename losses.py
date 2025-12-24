import torch
import torch.nn.functional as F

def nt_xent(z1, z2, temp=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    z = torch.cat([z1, z2], dim=0)
    sim = torch.mm(z, z.t()) / temp
    labels = torch.arange(z1.size(0), device=z.device)
    labels = torch.cat([labels + z1.size(0), labels])
    return F.cross_entropy(sim, labels)

"""Load the TerraSpectra hyperspectral dataset (run from the folder that contains the .h5 file)."""
import json

import h5py
import numpy as np

H5 = "terraspectra_dataset.h5"


def load_split(split="train", use_indices=False):
    """Return X (N, bands, P, P), y (N,), valid_mask (N, P, P) [, X_indices]."""
    with h5py.File(H5, "r") as f:
        g = f[split]
        X, y, vm = g["X"][:], g["y"][:], g["valid_mask"][:]
        if use_indices and "X_indices" in g:
            return X, y, vm, g["X_indices"][:]
    return X, y, vm


try:
    import torch
    from torch.utils.data import Dataset

    class TerraSpectraDataset(Dataset):
        """PyTorch dataset. Pass `indices` to use an oversampled training index."""

        def __init__(self, split="train", indices=None):
            self.X, self.y, self.vm = load_split(split)
            self.idx = np.arange(len(self.y)) if indices is None else np.asarray(indices)

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            k = self.idx[i]
            return torch.from_numpy(self.X[k]), int(self.y[k]), torch.from_numpy(self.vm[k])
except ImportError:
    pass

if __name__ == "__main__":
    for s in ("train", "val", "test"):
        X, y, vm = load_split(s)
        print(s, X.shape, "classes:", sorted(set(y.tolist())))
    print("class weights:", json.load(open("class_weights.json"))["class_weights_balanced"])

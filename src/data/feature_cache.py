"""Cached frozen-backbone descriptors for QML training."""

from pathlib import Path

import torch
from torch.utils.data import Dataset


class FeatureCacheDataset(Dataset):
    def __init__(self, path):
        payload = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
        self.global_features = payload["global_features"]
        self.tokens = payload["tokens"]
        self.labels_tensor = payload["labels"].long()
        if not (
            len(self.global_features) == len(self.tokens) == len(self.labels_tensor)
        ):
            raise ValueError("Cached feature tensors have inconsistent lengths")
        self.labels = self.labels_tensor.tolist()

    def __len__(self):
        return len(self.labels_tensor)

    def __getitem__(self, index):
        return {
            "global_features": self.global_features[index],
            "tokens": self.tokens[index],
        }, self.labels_tensor[index]

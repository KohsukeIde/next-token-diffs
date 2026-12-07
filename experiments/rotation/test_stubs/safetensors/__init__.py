# Test stub (local machine has no safetensors): a "safetensors" file here is a torch.save'd dict of tensors.
import torch


class safe_open:
    def __init__(self, path, framework):
        self.d = torch.load(path)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def keys(self):
        return list(self.d.keys())

    def get_tensor(self, k):
        return self.d[k]

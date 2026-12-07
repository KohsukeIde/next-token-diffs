"""Untie model heads and repair exported checkpoint metadata."""
from __future__ import annotations
import os, json
def untie_head(model, trainable=False):
    """Copy the existing output weight; leave the input embedding untouched."""
    import torch
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone(), requires_grad=trainable)
    model.config.tie_word_embeddings = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.tie_word_embeddings = False


def finish_untied_export(out):
    """save_student copies init metadata: fix ties and regenerate its weight index."""
    from safetensors import safe_open
    path = os.path.join(out, "config.json")
    with open(path) as f:
        config = json.load(f)
    config["tie_word_embeddings"] = False
    if isinstance(config.get("text_config"), dict):
        config["text_config"]["tie_word_embeddings"] = False
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    with safe_open(os.path.join(out, "model.safetensors"), framework="pt") as f:
        weight_map = {k: "model.safetensors" for k in f.keys()}
    assert "lm_head.weight" in weight_map, "untied head missing from checkpoint"
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)



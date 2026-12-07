"""The LoRA initializer must restore FP32 exceptions for both supported file layouts."""
import json

import pytest
import torch
from safetensors.torch import save_file

from ntdiff.train.consume import _restore_fp32_parameters


@pytest.mark.parametrize('nested_names', [False, True])
@pytest.mark.parametrize('sharded', [False, True])
def test_lora_fp32_restore_from_saved_layout(tmp_path, nested_names, sharded):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.norm = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    model.model.embed_tokens = torch.nn.Embedding(2, 2, dtype=torch.bfloat16)
    original_norm = torch.tensor([[1.2345670461654663, -0.234567]], dtype=torch.float32)
    original_embed = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    with torch.no_grad():
        model.model.norm.weight.copy_(original_norm)
        model.model.embed_tokens.weight.copy_(original_embed)
    prefix = 'model.language_model.' if nested_names else 'model.'
    # the BF16 tensor first: when sharded, the FP32 exception sits in the second shard
    saved = {prefix + 'embed_tokens.weight': original_embed, prefix + 'norm.weight': original_norm}
    if sharded:
        weights = {}
        for i, (key, value) in enumerate(saved.items()):
            name = f'model-{i + 1:05d}-of-00002.safetensors'
            save_file({key: value}, str(tmp_path / name))
            weights[key] = name
        (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weights}))
    else:
        save_file(saved, str(tmp_path / 'model.safetensors'))
    assert model.model.norm.weight.dtype == torch.bfloat16
    assert not torch.equal(model.model.norm.weight.float(), original_norm)
    _restore_fp32_parameters(model, str(tmp_path))
    assert model.model.norm.weight.dtype == torch.float32
    torch.testing.assert_close(model.model.norm.weight, original_norm, atol=0, rtol=0)
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16
    torch.testing.assert_close(model.model.embed_tokens.weight, original_embed, atol=0, rtol=0)
    # It must also be safe to encounter an already-restored parameter.
    _restore_fp32_parameters(model, str(tmp_path))
    torch.testing.assert_close(model.model.norm.weight, original_norm, atol=0, rtol=0)

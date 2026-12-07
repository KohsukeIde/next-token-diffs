"""GPU-only registration smoke test; CPU suites explicitly skip this path."""
import pytest
import torch

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA and transformers 5.x')
def test_sdpa32_registration():
    import transformers
    if int(transformers.__version__.split('.')[0])<5:
        pytest.skip('requires transformers 5.x attention mask registration')
    from ntdiff.common import register_sdpa32
    register_sdpa32()
    assert 'sdpa32' in transformers.AttentionInterface()

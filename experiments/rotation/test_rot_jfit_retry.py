"""Frozen readout retries restore parameter/buffer dtypes, exact values and aliases (CPU)."""
import sys, types, unittest
import torch, numpy as np
from torch import nn
import rot_jfit

class MixedLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(4,4,bias=False,dtype=torch.bfloat16)
        self.native_fp32=nn.Parameter(torch.tensor(1.234567,dtype=torch.float32))
    def forward(self,x):
        return self.linear(x)*self.native_fp32.to(x.dtype)
class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens=nn.Embedding(8,4,dtype=torch.bfloat16)
        self.layers=nn.ModuleList([nn.Linear(4,4,bias=False,dtype=torch.bfloat16),MixedLayer()])
        self.norm=nn.Identity()
    def forward(self,input_ids,attention_mask=None,use_cache=False):
        h=self.embed_tokens(input_ids)
        for layer in self.layers: h=layer(h)
        return types.SimpleNamespace(last_hidden_state=self.norm(h))
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=Body()
        self.lm_head=nn.Linear(4,8,bias=False,dtype=torch.bfloat16)
        self.config=types.SimpleNamespace(hidden_size=4)
        self.requires_grad_(False)
    def get_input_embeddings(self): return self.model.embed_tokens

def snapshot(model):
    return {name:(value.dtype,value.detach().clone()) for name,value in model.state_dict().items()}
def check_equal(test,before,model):
    after=model.state_dict()
    test.assertEqual(set(before),set(after))
    for name,(dtype,data) in before.items():
        test.assertEqual(dtype,after[name].dtype,name)
        test.assertTrue(torch.equal(data,after[name]),name)

class RetryRestoreTests(unittest.TestCase):
    def test_gradient_batch_success(self):
        torch.manual_seed(3); model=Toy(); before=snapshot(model)
        psi=rot_jfit.gradient_batch(model,0,torch.tensor([[1,2,3]]),torch.ones((1,3),dtype=torch.long),fp32=True)
        self.assertTrue(np.isfinite(psi).all()); check_equal(self,before,model)
    def test_seed_gradients_actual_retry(self):
        def collate(seqs,idx):
            ids=torch.tensor([seqs[i][0] for i in idx]); return ids,torch.ones_like(ids),None,None
        old_common=sys.modules.get('common')
        sys.modules['common']=types.SimpleNamespace(batches=lambda seqs,max_tok,seed,shuffle:[[i for i in range(len(seqs))]],collate=collate)
        try:
            torch.manual_seed(3); model=Toy(); before=snapshot(model); calls=[0]
            def fail_first(module,args,out):
                calls[0]+=1
                return out*float('nan') if calls[0]==1 else out
            handle=model.model.layers[1].register_forward_hook(fail_first)
            grad,retries=rot_jfit.seed_gradients(model,0,[([1,2,3],1,'x')],[(0,1,2,3,.2)],32)
            handle.remove()
            self.assertEqual(retries,1); self.assertTrue(np.isfinite(grad).all()); check_equal(self,before,model)
        finally:
            if old_common is None: sys.modules.pop('common',None)
            else: sys.modules['common']=old_common
    def test_exception_cleanup(self):
        model=Toy(); before=snapshot(model)
        def fail(module,args,out): raise RuntimeError('injected forward failure')
        handle=model.model.layers[1].register_forward_hook(fail)
        with self.assertRaisesRegex(RuntimeError,'injected forward failure'):
            rot_jfit.gradient_batch(model,0,torch.tensor([[1,2,3]]),torch.ones((1,3),dtype=torch.long),fp32=True)
        handle.remove(); check_equal(self,before,model)
    def test_aliases_buffers_fp64_and_conversion_flag(self):
        for overwrite in (False,True):
            old=torch.__future__.get_overwrite_module_params_on_conversion()
            torch.__future__.set_overwrite_module_params_on_conversion(overwrite)
            try:
                model=nn.Module(); model.left=nn.Module(); model.right=nn.Module()
                parameter=nn.Parameter(torch.tensor([1.234567],dtype=torch.bfloat16),requires_grad=False)
                model.left.weight=model.right.weight=parameter
                buffer=torch.tensor([1.234567],dtype=torch.bfloat16)
                model.left.register_buffer('buf',buffer); model.right.register_buffer('buf',buffer)
                model.left.register_buffer('native64',torch.tensor([np.pi],dtype=torch.float64))
                before=snapshot(model)
                with rot_jfit.temporary_fp32([model.left,model.right]):
                    self.assertIs(model.left.weight,model.right.weight)
                    self.assertIs(model.left.buf,model.right.buf)
                    self.assertEqual(model.left.weight.dtype,torch.float32)
                self.assertIs(model.left.weight,parameter); self.assertIs(model.right.weight,parameter)
                self.assertIs(model.left.buf,buffer); self.assertIs(model.right.buf,buffer)
                check_equal(self,before,model)
            finally: torch.__future__.set_overwrite_module_params_on_conversion(old)

if __name__=='__main__': unittest.main(verbosity=2)

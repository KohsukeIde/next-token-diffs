from pathlib import Path
import ast, copy, importlib.util, sys, unittest
from types import SimpleNamespace
import torch
REPO=Path(__file__).resolve().parents[1]
PATCHED=REPO
sys.path.insert(0,str(REPO))
spec=importlib.util.spec_from_file_location('patched_serial',PATCHED/'ntdiff/train/consume.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from ntdiff.train.target import matched_loss

class ResumeFix(unittest.TestCase):
 def args(self):
  return SimpleNamespace(init='base',steps=300,tok_per_step=100,mb_tok=50,lr=1e-5,warmup=10,seed=0,
    chunk=20,held_every=50,ref='matched',tail=1,grad_ckpt=0,head_only=0,lora_rank=0,
    bias='',bias_coef=0.,bias_on_u=0,optimizer='adamw',momentum=0.,no_clip=0,target='relative',
    hard=0,endpoint_tail='exact',resume_rng='exact')
 def test_full_parameter_objective_changes_rejected(self):
  a=self.args();old={'args':vars(copy.copy(a)),'files':['hash1']}
  for key,value in [('init','other'),('seed',1),('lr',9e-6),('target','endpoint'),('tok_per_step',80)]:
   b=copy.copy(a);setattr(b,key,value)
   with self.assertRaisesRegex(ValueError,key): mod._check_resume(old,b,['hash1'],True)
  with self.assertRaisesRegex(ValueError,'diff files'): mod._check_resume(old,a,['hash2'],True)
 def test_legacy_soft_state_accepted(self):
  a=self.args(); old={'args':vars(copy.copy(a)),'files':[]}
  del old['args']['endpoint_tail'];del old['args']['resume_rng']
  mod._check_resume(old,a,[],False)
 def test_legacy_endpoint_state_requires_clamp(self):
  a=self.args();a.target='endpoint';a.endpoint_tail='clamp'
  old={'args':vars(copy.copy(a)),'files':[]};del old['args']['endpoint_tail']
  mod._check_resume(old,a,[],False)
  a.endpoint_tail='exact'
  with self.assertRaisesRegex(ValueError,'endpoint_tail'): mod._check_resume(old,a,[],False)
 def test_historical_hard_requires_explicit_legacy(self):
  a=self.args();a.hard=1
  old={'args':vars(copy.copy(a)),'files':[]};del old['args']['resume_rng']
  with self.assertRaisesRegex(ValueError,'resume_rng'):mod._check_resume(old,a,[],False)
  a.resume_rng='legacy';mod._check_resume(old,a,[],False)
 def test_exact_hard_requires_state(self):
  a=self.args();a.hard=1;old={'args':vars(copy.copy(a)),'files':[]}
  with self.assertRaisesRegex(ValueError,'no RNG'):mod._check_resume(old,a,[],False)
 def test_restore_actual_hard_gradients(self):
  lt=torch.log(torch.tensor([[.1,.2,.3,.4]])).expand(32,-1)
  def grad():
   zs=torch.zeros((32,4),requires_grad=True)
   matched_loss(zs,lt,hard=1)[0].backward();return zs.grad
  torch.manual_seed(0);grad();saved=mod._rng_state();expected=grad()
  torch.manual_seed(0);mod._restore_rng_state(saved);resumed=grad()
  self.assertTrue(torch.equal(expected,resumed))
 def test_fsdp_legacy_migration(self):
  p=PATCHED/'ntdiff/train/consume_fsdp.py';tree=ast.parse(p.read_text())
  main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
  resume=next(n for n in main.body if isinstance(n,ast.If) and isinstance(n.test,ast.Call) and ast.unparse(n.test)=='os.path.exists(rpath)')
  nodes=[n for n in resume.body if isinstance(n,(ast.If,ast.For)) and any(k in ast.unparse(n) for k in ('save_steps','endpoint_tail'))]
  # The save_steps loop, the endpoint-specific if and the generic loop; avoid the later files/world-size check.
  self.assertEqual(len(nodes),3)
  code=compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec')
  for target,tail,valid in [('relative','exact',True),('endpoint','clamp',True),('endpoint','exact',False)]:
   old={'args':{'target':target,'steps':300}}   # a state written before --save-steps and --endpoint-tail existed
   a=SimpleNamespace(target=target,steps=300,endpoint_tail=tail,save_steps='')
   if valid:exec(code,{'a':a,'old':old})
   else:
    with self.assertRaisesRegex(ValueError,'endpoint_tail'):exec(code,{'a':a,'old':old})

if __name__=='__main__':unittest.main(verbosity=2)

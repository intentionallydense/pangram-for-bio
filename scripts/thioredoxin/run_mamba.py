import importlib.util,sys,types,torch
from common import *
base=ROOT/'ProtMamba'/'ProtMamba_ssm'
pkg=types.ModuleType('ProtMamba_ssm');pkg.__path__=[str(base)];sys.modules['ProtMamba_ssm']=pkg
# Avoid importing the training-only dataloaders/trainer in package __init__.
from ProtMamba_ssm.modules import load_model,MambaLMHeadModelwithPosids
vocab={'L':4,'A':5,'G':6,'V':7,'S':8,'E':9,'R':10,'T':11,'I':12,'D':13,'P':14,'K':15,'Q':16,'N':17,'F':18,'Y':19,'M':20,'H':21,'W':22,'C':23}
inv={v:k for k,v in vocab.items()}
model=load_model(str(ROOT/'ProtMamba-Long-foundation'),device='cuda',model_class=MambaLMHeadModelwithPosids,dtype=torch.bfloat16,checkpoint_mixer=False).eval()
def canonical_logits(module,inputs,logits):
    mask=torch.ones(logits.shape[-1],dtype=torch.bool,device=logits.device);mask[list(vocab.values())]=False
    return logits.masked_fill(mask,-float('inf'))
model.lm_head.register_forward_hook(canonical_logits)
writer=Writer('ProtMamba','ProtMamba-Long-foundation (official v1.0 release)',dict(type='N-terminal prefix continuation without homologue context',prefix=PREFIX),dict(temperature=1.,top_k=10,top_p=.9,batch_size=20,max_length=110,eos_token_id=1000,canonical_residue_sampling=True))
with torch.inference_mode():
    for start in range(0,N,20):
        seed(SEED+start); b=min(20,N-start)
        inp=torch.tensor([[0]+[vocab[a] for a in PREFIX]]*b,device='cuda')
        pos=torch.arange(inp.shape[1],device='cuda')[None].expand(b,-1)
        result=model.generate(input_ids=inp,position_ids=pos,seq_position_ids=None,is_fim=[{} for _ in range(b)],max_length=110,temperature=1.,top_k=10,top_p=.9,eos_token_id=1000,return_dict_in_generate=True)
        for row in result.sequences:
            raw=row.tolist(); seq=''.join(inv.get(i,'X') for i in raw[1:])
            assert len(seq)==109 and seq.startswith(PREFIX),(seq,raw)
            writer.add(seq,SEED+start,raw=raw)
        writer.update()
writer.finish()


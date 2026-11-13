import sys,torch
from tokenizers import Tokenizer
from transformers import LogitsProcessor,LogitsProcessorList
from common import *
sys.path.insert(0,str(ROOT/'progen'/'progen2'))
from models.progen.modeling_progen import ProGenForCausalLM
model=ProGenForCausalLM.from_pretrained(ROOT/'progen2-small').cuda().eval()
tok=Tokenizer.from_file(str(ROOT/'progen'/'progen2'/'tokenizer.json'))
ids=tok.encode('1'+PREFIX).ids
valid=[tok.encode(a).ids[0] for a in AA]
class CanonicalOnly(LogitsProcessor):
    def __call__(self,ids,scores):
        mask=torch.ones(scores.shape[-1],dtype=torch.bool,device=scores.device); mask[valid]=False
        scores[:,mask]=-float('inf');return scores
writer=Writer('ProGen2','progen2-small (official Salesforce release)',dict(type='N-terminal prefix continuation',prefix=PREFIX),dict(temperature=.8,top_p=.9,top_k=0,batch_size=20,max_length=110,canonical_residue_sampling=True))
with torch.inference_mode():
    for start in range(0,N,20):
        seed(SEED+start)
        output=model.generate(torch.tensor([ids],device='cuda'),do_sample=True,temperature=.8,top_p=.9,top_k=0,max_length=110,min_length=110,num_return_sequences=min(20,N-start),pad_token_id=0,eos_token_id=None,logits_processor=LogitsProcessorList([CanonicalOnly()]))
        for row in output:
            raw=tok.decode(row.tolist(),skip_special_tokens=False)
            seq=tok.decode(row.tolist()[1:],skip_special_tokens=True).replace(' ','')
            assert len(seq)==109 and seq.startswith(PREFIX),seq
            writer.add(seq,SEED+start,raw=raw)
        writer.update()
writer.finish()


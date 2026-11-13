import numpy as np, torch
from evodiff.pretrained import OA_DM_640M
from common import *
model,collater,tok,scheme=OA_DM_640M(); model=model.cuda().eval()
writer=Writer('EvoDiff','oa_dm_640M',dict(type='order-agnostic prefix scaffolding',prefix=PREFIX),dict(temperature=1.,batch_size=20,unmask_order='random per batch',canonical_residue_sampling=True))
# Same OADM procedure as official generate_scaffold; place the prefix at
# index zero rather than choosing a random motif location in each sequence.
valid=torch.tensor([tok.tokenize((aa,))[0] for aa in sorted(AA)],device='cuda')
with torch.inference_mode():
    for start in range(0,N,20):
        seed(SEED+start); b=min(20,N-start)
        sample=torch.full((b,len(REF)),tok.mask_id,dtype=torch.long,device='cuda')
        sample[:,:len(PREFIX)]=torch.tensor(tok.tokenize((PREFIX,)),device='cuda')
        order=np.arange(len(PREFIX),len(REF)); np.random.shuffle(order)
        for i in order:
            logits=model(sample,torch.zeros(b,dtype=torch.long,device='cuda'))[:,i,:]
            probs=torch.softmax(logits[:,valid],-1)
            sample[:,i]=valid[torch.multinomial(probs,1).squeeze(1)]
        for row in sample:
            seq=tok.untokenize(row); assert len(seq)==len(REF) and seq.startswith(PREFIX)
            writer.add(seq,SEED+start)
        writer.update()
writer.finish()


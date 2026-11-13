import torch, esm
from esm.inverse_folding.util import load_coords, CoordBatchConverter
from common import *
model,alphabet=esm.pretrained.esm_if1_gvp4_t16_142M_UR50(); model=model.cuda().eval()
coords,sequence=load_coords(str(ROOT/'reference'/'2TRX_A.pdb'),'A')
assert sequence==REF[1:]
partial=list(PREFIX[1:])+['<mask>']*(len(sequence)-len(PREFIX[1:]))
writer=Writer('ESM-IF1','esm_if1_gvp4_t16_142M_UR50',dict(type='inverse folding',structure='2TRX_A.pdb',prefix=PREFIX[1:],normalized_initiator='fixed M prepended'),dict(temperature=1.0,batch_size=20,canonical_residue_sampling=True,implementation='official incremental decoder, batched on GPU'))
with torch.inference_mode():
    for start in range(0,N,20):
        seed(SEED+start)
        b=min(20,N-start); converter=CoordBatchConverter(alphabet)
        bc,confidence,_,_,padding=converter([(coords,None,None)]*b)
        bc=bc.cuda();confidence=confidence.cuda();padding=padding.cuda()
        enc=model.encoder(bc,padding,confidence)
        tokens=torch.full((b,109),alphabet.mask_idx,dtype=torch.long,device='cuda')
        tokens[:,0]=alphabet.get_idx('<cath>')
        for i,a in enumerate(PREFIX[1:]):tokens[:,i+1]=alphabet.get_idx(a)
        valid=torch.tensor([alphabet.get_idx(a) for a in sorted(AA)],device='cuda')
        incremental={}
        # The decoder slices to its last token whenever an incremental cache
        # is supplied. Feed every prefix token into that cache before sampling.
        for i in range(1,34):
            model.decoder(tokens[:,:i],enc,incremental_state=incremental)
        for i in range(34,109):
            logits,_=model.decoder(tokens[:,:i],enc,incremental_state=incremental)
            logits=logits[:,:,-1][:,valid]
            tokens[:,i]=valid[torch.multinomial(torch.softmax(logits,-1),1).squeeze(1)]
        for row in tokens[:,1:]:
            seq=''.join(alphabet.get_tok(int(t)) for t in row)
            assert len(seq)==108 and seq.startswith(PREFIX[1:]),seq
            writer.add('M'+seq,SEED+start,raw=seq)
        writer.update()
writer.finish()


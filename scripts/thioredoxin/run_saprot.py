import subprocess,torch
from transformers import AutoTokenizer,AutoModelForMaskedLM
from huggingface_hub import model_info
from common import *
repo='westlake-repl/SaProt_650M_AF2_inverse_folding'; revision=model_info(repo).sha
tok=AutoTokenizer.from_pretrained(repo,revision=revision)
model=AutoModelForMaskedLM.from_pretrained(repo,revision=revision).cuda().eval()
tsv=ROOT/'reference'/'2TRX_A.3di.tsv'
subprocess.run([str(ROOT/'foldseek'/'bin'/'foldseek'),'structureto3didescriptor','--threads','1','--chain-name-mode','1',str(ROOT/'reference'/'2TRX_A.pdb'),str(tsv)],check=True)
fields=tsv.read_text().splitlines()[0].split('\t'); sequence,structure=fields[1:3]
assert sequence==REF[1:] and len(structure)==108,(sequence,structure)
aa=PREFIX[1:]+'#'*(108-33)
inp=tok(''.join(a+s.lower() for a,s in zip(aa,structure)),return_tensors='pt').to('cuda')
vocab=tok.get_vocab(); valid_ids=sorted(i for token,i in vocab.items() if len(token)==2 and token[0] in AA)
writer=Writer('SaProt',repo,dict(type='3Di-conditioned inverse folding',structure='2TRX_A.pdb',prefix=PREFIX[1:],normalized_initiator='fixed M prepended'),dict(method='multinomial',temperature=1.,batch_size=25,canonical_residue_tokens_only=True),revision=revision)
with torch.inference_mode():
    logits=model(**inp).logits[0,1:-1]
    assert logits.shape[0]==108
    probs=torch.softmax(logits[:,valid_ids],-1)
    for start in range(0,N,25):
        seed(SEED+start); b=min(25,N-start)
        samples=torch.multinomial(probs,b,replacement=True).T
        for row in samples:
            tokens=tok.convert_ids_to_tokens([valid_ids[i] for i in row.tolist()])
            seq=PREFIX[1:]+''.join(t[0] for t in tokens[33:])
            assert len(seq)==108 and set(seq)<=AA
            writer.add('M'+seq,SEED+start,raw=tokens)
        writer.update()
writer.finish()

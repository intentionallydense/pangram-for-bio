import subprocess, sys
from Bio import SeqIO
from common import *
repo=ROOT/'ProteinMPNN'; dest=OUT/'ProteinMPNN'; dest.mkdir(parents=True,exist_ok=True)
backbones=ROOT/'reference'/'backbone'; backbones.mkdir(exist_ok=True)
import shutil
shutil.copy(ROOT/'reference'/'2TRX_A.pdb',backbones/'2TRX_A.pdb')
def run(*args): subprocess.run([sys.executable,*map(str,args)],check=True)
run(repo/'helper_scripts'/'parse_multiple_chains.py','--input_path',backbones,'--output_path',dest/'parsed.jsonl')
(dest/'chains.jsonl').write_text(json.dumps({'2TRX_A':[['A'],[]]})+'\n')
(dest/'fixed.jsonl').write_text(json.dumps({'2TRX_A':{'A':list(range(1,34))}})+'\n')
writer=Writer('ProteinMPNN','v_48_020',dict(type='inverse folding',structure='2TRX_A.pdb',fixed_prefix_coordinate=PREFIX[1:],normalized_initiator='fixed M prepended'),dict(temperature=.2,batch_size=20,seed=SEED))
run(repo/'protein_mpnn_run.py','--jsonl_path',dest/'parsed.jsonl','--chain_id_jsonl',dest/'chains.jsonl','--fixed_positions_jsonl',dest/'fixed.jsonl','--out_folder',dest/'native','--num_seq_per_target',N,'--sampling_temp','0.2','--seed',SEED,'--batch_size',20 if N>=20 else 1)
records=list(SeqIO.parse(dest/'native'/'seqs'/'2TRX_A.fa','fasta'))
assert str(records[0].seq)==REF[1:]
for record in records[1:]:
    seq=str(record.seq); assert len(seq)==108 and seq.startswith(PREFIX[1:])
    writer.add('M'+seq,SEED,raw=dict(header=record.description,sequence=seq))
writer.finish()


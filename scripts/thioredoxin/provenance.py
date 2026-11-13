import subprocess,sys,hashlib
from Bio import SeqIO
from huggingface_hub import model_info
from common import *
MODELS=['RITA','ProtGPT2','DPLM','ESM-3-Open','ESM-IF1','EvoDiff','ProGen2','ProtMamba','ProteinMPNN','SaProt','ZymCTRL']
dest=ROOT/'provenance';dest.mkdir(exist_ok=True)
(dest/'runner_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'scripts').iterdir() if p.is_file()},indent=2))
(dest/'python_version.txt').write_text(sys.version+'\n')
repositories={}
for name in ['ProteinMPNN','progen','dplm','ProtMamba','mamba-src']:
    repositories[name]=subprocess.check_output(['git','-C',str(ROOT/name),'rev-parse','HEAD'],text=True).strip()
(dest/'source_commits.json').write_text(json.dumps(repositories,indent=2))
for env in ['hf_env','legacy_env','esm3_env']:
    freeze=subprocess.check_output([str(ROOT/env/'bin'/'pip'),'freeze'],text=True)
    (dest/(env+'.requirements.txt')).write_text(freeze)
revisions={}
for repo in ['lightonai/RITA_l','nferruz/ProtGPT2','AI4PD/ZymCTRL','airkingbd/dplm_150m','westlake-repl/SaProt_650M_AF2_inverse_folding','EvolutionaryScale/esm3-sm-open-v1']:
    revisions[repo]=model_info(repo).sha
(dest/'hf_revisions.json').write_text(json.dumps(revisions,indent=2))
checks=[]
for name in MODELS:
    folder=OUT/name;records=list(SeqIO.parse(folder/f'{name}.fasta','fasta'))
    assert len(records)==1000,(name,len(records))
    for r in records:
        seq=str(r.seq);assert len(seq)==109 and set(seq)<=AA and seq.startswith(PREFIX),(name,r.id,seq)
    manifest=json.loads((folder/'manifest.json').read_text())
    manifest.update(status='complete',sequences_written=1000,unique_sequences=len({str(r.seq) for r in records}),validated_canonical_count=1000,
        shared_prefix_length=34,active_site_uniprot_residues='33-36 CGPC; only C33 G34 are supplied',
        source_commits=repositories,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'})
    if name=='RITA':manifest['compatibility_notes']='Official forward with HF generation adapter; add_special_tokens=False prevents terminal EOS in prompt'
    if name=='ESM-IF1':manifest['compatibility_notes']='Official encoder/decoder batched on GPU; entire supplied prefix loaded incrementally before first generated residue'
    if name=='ProteinMPNN':manifest['seed_rule']='Single CLI RNG seed 20261113; successive batches use continuing RNG state'
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2))
    checks.append(dict(model=name,count=len(records),canonical=1000,length=109,prefix_preserved=1000,unique=manifest['unique_sequences']))
(dest/'validation.json').write_text(json.dumps(checks,indent=2))
files={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file()}
(dest/'output_sha256.json').write_text(json.dumps(files,indent=2))
print(json.dumps(checks,indent=2),flush=True)

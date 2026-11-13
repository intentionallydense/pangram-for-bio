"""Retain canonical native samples and generate replacements for ambiguous ones."""
import shutil,torch
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein,GenerationConfig
from common import *
folder=OUT/'ESM-3-Open'; prior=json.loads((folder/'manifest.json').read_text())
records=[json.loads(line) for line in (folder/'raw.jsonl').read_text().splitlines()]
archive=OUT/'_superseded'/'ESM-3-Open_with_ambiguous_residues';archive.parent.mkdir(exist_ok=True)
shutil.move(folder,archive)
writer=Writer('ESM-3-Open','esm3_sm_open_v1',prior['condition'],dict(**prior['sampling'],replacement_policy='retain canonical samples; resample ambiguous sequences with noncanonical token IDs excluded'))
for row in records:
    if set(row['sequence'])<=AA:writer.add(row['sequence'],row['seed'],raw=row['raw'])
rejected=[r for r in records if not set(r['sequence'])<=AA]
writer.meta['initial_attempts']=len(records);writer.meta['rejected_initial_ambiguous']=len(rejected)
model=ESM3.from_pretrained('esm3_sm_open_v1').to('cuda').eval()
tok=model.tokenizers.sequence
valid={tok.convert_tokens_to_ids(a) for a in AA}
invalid=[i for i in range(tok.vocab_size) if i not in valid]
with torch.inference_mode():
    start=0
    while writer.count<N:
        sample_seed=SEED+10000+start;seed(sample_seed);start+=1
        result=model.generate(ESMProtein(sequence=PREFIX+'_'*75),GenerationConfig(track='sequence',num_steps=8,temperature=1.,invalid_ids=invalid))
        assert isinstance(result,ESMProtein) and result.sequence.startswith(PREFIX)
        assert len(result.sequence)==109 and set(result.sequence)<=AA
        writer.add(result.sequence,sample_seed)
writer.meta['replacement_attempts']=start
writer.meta['seed_rule']='retained rows use SEED + original sample index; replacements SEED + 10000 + replacement index'
writer.finish()

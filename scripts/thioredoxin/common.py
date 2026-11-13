"""Shared provenance and output handling; no synthetic fallback sequences."""
import csv, hashlib, json, os, platform, random, time
from pathlib import Path

ROOT = Path(os.environ.get('THIO_ROOT', '/workspace/thioredoxin'))
OUT = ROOT / 'outputs'
REF = 'MSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA'
PREFIX = REF[:34]
AA = set('ACDEFGHIKLMNPQRSTVWY')
N = int(os.environ.get('THIO_N', '1000'))
SEED = 20261113

def seed(value):
    import numpy as np, torch
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)

class Writer:
    def __init__(self, name, checkpoint, condition, sampling, **extra):
        self.name = name; self.path = OUT / name; self.path.mkdir(parents=True, exist_ok=True)
        self.started = time.time(); self.count = 0; self.unique = set()
        self.meta = dict(model=name, checkpoint=checkpoint, reference='UniProt P0AA25',
                         reference_length=len(REF), condition=condition, sampling=sampling,
                         seed_base=SEED, seed_rule='SEED + batch start index', requested=N,
                         status='running', **extra)
        self.fasta = open(self.path / f'{name}.fasta', 'w')
        self.raw = open(self.path / 'raw.jsonl', 'w')
        self.csvfile = open(self.path / f'{name}.csv', 'w', newline='')
        self.table = csv.DictWriter(self.csvfile, fieldnames=['id','sequence','length','seed','canonical','duplicate','cropped'])
        self.table.writeheader(); self.update()
    def add(self, sequence, batch_seed, raw=None, cropped=False):
        seq = ''.join(sequence.split()); ident = f'{self.name}_{self.count:04d}'
        self.raw.write(json.dumps(dict(id=ident, raw=raw if raw is not None else sequence, sequence=seq, seed=batch_seed))+'\n')
        self.fasta.write(f'>{ident} seed={batch_seed}\n{seq}\n')
        self.table.writerow(dict(id=ident, sequence=seq, length=len(seq), seed=batch_seed,
                                canonical=bool(seq) and set(seq)<=AA, duplicate=seq in self.unique, cropped=cropped))
        self.unique.add(seq); self.count += 1
    def update(self, status='running', **kw):
        for f in [self.fasta,self.raw,self.csvfile]: f.flush()
        self.meta.update(status=status, sequences_written=self.count, unique_sequences=len(self.unique),
                         elapsed_seconds=time.time()-self.started, **kw)
        (self.path / 'manifest.json').write_text(json.dumps(self.meta, indent=2))
        print(self.name, self.count, status, flush=True)
    def finish(self):
        assert self.count == N, (self.name, self.count, N)
        self.update('complete')
        for p in self.path.glob('*'):
            if p.is_file() and p.name != 'manifest.json':
                self.meta.setdefault('sha256', {})[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        self.update('complete')


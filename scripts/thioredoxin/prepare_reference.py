from common import *
from Bio.PDB import PDBParser, PDBIO, Select
from Bio.SeqUtils import seq1

class ChainA(Select):
    def accept_chain(self, chain): return chain.id == 'A'
    def accept_residue(self, residue): return residue.id[0]==' ' and all(k in residue for k in ['N','CA','C'])

source=ROOT/'reference'/'2TRX.pdb'
structure=PDBParser(QUIET=True).get_structure('2TRX', source)
chain=structure[0]['A']
residues=[r for r in chain if r.id[0]==' ' and all(k in r for k in ['N','CA','C'])]
sequence=''.join(seq1(r.resname) for r in residues)
assert sequence==REF[1:], (sequence, REF)
io=PDBIO(); io.set_structure(structure[0]); io.save(str(ROOT/'reference'/'2TRX_A.pdb'),ChainA())
(ROOT/'reference'/'P0AA25.fasta').write_text('>P0AA25 thioredoxin-1 E.coli K12\n'+REF+'\n')
(ROOT/'reference'/'alignment.json').write_text(json.dumps(dict(
    structure='PDB 2TRX chain A',coordinate_sequence=sequence,
    coordinate_residues=len(sequence),uniprot_sequence=REF,
    mapping='coordinate zero-based index i maps to UniProt zero-based index i+1',
    normalization='Prepend fixed initiator M to structure-conditioned outputs; no coordinate invented',
    fixed_prefix_full_length=34, fixed_prefix_coordinate_length=33,
    score_region='UniProt residues 35-109; exclude common supplied prefix'),indent=2))
print(sequence)


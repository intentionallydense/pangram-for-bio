"""Retrieve annotated natural homologues; retain accession/taxonomy provenance."""
import urllib.request,urllib.parse,re,io
from Bio import Align,SeqIO
from common import *
query='(protein_name:thioredoxin) AND (length:[90 TO 130]) AND (fragment:false) AND (xref:pfam-PF00085) NOT (organism_id:32630)'
url='https://rest.uniprot.org/uniprotkb/search?'+urllib.parse.urlencode(dict(query=query,format='fasta',size=500))
dest=OUT/'Natural';dest.mkdir(parents=True,exist_ok=True)
aligner=Align.PairwiseAligner();aligner.mode='global';aligner.match_score=2;aligner.mismatch_score=-1;aligner.open_gap_score=-4;aligner.extend_gap_score=-.5
selected=[];seen=set();pages=[]; examined=0
cached=(dest/'source_pages.fasta').read_text() if (dest/'source_pages.fasta').exists() else None
while url and len(selected)<1000:
    if cached is not None:
        text=cached;cached=None;link=''
    else:
        with urllib.request.urlopen(url,timeout=90) as response:
            text=response.read().decode();link=response.headers.get('Link','')
    pages.append(text)
    for record in SeqIO.parse(io.StringIO(text),'fasta'):
        examined+=1;seq=str(record.seq)
        if seq in seen or not set(seq)<=AA:continue
        aln=aligner.align(REF,seq)[0];pairs=[]
        for (r0,r1),(s0,s1) in zip(*aln.aligned): pairs.extend(zip(range(r0,r1),range(s0,s1)))
        mapping=dict(pairs);coverage=len(pairs)/len(REF);identity=sum(REF[i]==seq[j] for i,j in pairs)/max(1,len(pairs))
        motif=''.join(seq[mapping[i]] if i in mapping else '-' for i in range(32,36))
        suffix=''.join(seq[j] for i,j in pairs if i>=34)
        if coverage<.8 or identity<.25 or motif!='CGPC' or len(suffix)<60:continue
        seen.add(seq)
        selected.append(dict(id=record.id,description=record.description,sequence=seq,score_sequence=suffix,reference_identity=identity,reference_coverage=coverage))
        if len(selected)==1000:break
    match=re.search(r'<([^>]+)>; rel="next"',link);url=match.group(1) if match else None
(dest/'source_pages.fasta').write_text(''.join(pages))
(dest/'Natural.fasta').write_text(''.join('>'+r['description']+'\n'+r['sequence']+'\n' for r in selected))
(dest/'records.json').write_text(json.dumps(selected,indent=2))
(dest/'manifest.json').write_text(json.dumps(dict(source='UniProtKB',query=query,retrieved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),sequences_written=len(selected),examined=examined,selection='unique canonical annotated thioredoxin; CGPC at aligned active site; coverage >=80%, identity >=25%; excludes synthetic construct taxon',caveat='database-derived natural controls; model-training overlap is unknown'),indent=2))
print('Natural',len(selected),'examined',examined)

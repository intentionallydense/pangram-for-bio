"""Sequence-only audit and exploratory origin classification, excluding prefix."""
import argparse,collections,math
import numpy as np,pandas as pd
from Bio import Align,SeqIO
from common import *
MODELS=['RITA','ProtGPT2','DPLM','ESM-3-Open','ESM-IF1','EvoDiff','ProGen2','ProtMamba','ProteinMPNN','SaProt','ZymCTRL']
p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');args=p.parse_args()
aligner=Align.PairwiseAligner();aligner.mode='global';aligner.match_score=2;aligner.mismatch_score=-1;aligner.open_gap_score=-4;aligner.extend_gap_score=-.5
rows=[];summary=[]
for name in MODELS:
    path=OUT/name/f'{name}.fasta'
    if not path.exists():
        if args.partial:continue
        raise FileNotFoundError(path)
    records=list(SeqIO.parse(path,'fasta'))
    if not args.partial:assert len(records)==1000,(name,len(records))
    batch=[]
    for record in records:
        seq=str(record.seq);assert len(seq)==109 and seq.startswith(PREFIX),(name,record.id,seq)
        canonical=bool(seq) and set(seq)<=AA
        aln=aligner.align(REF,seq)[0];mapping={}
        for (r0,r1),(s0,s1) in zip(*aln.aligned):mapping.update(zip(range(r0,r1),range(s0,s1)))
        generated=[i for i in mapping if i>=34]
        identity=sum(REF[i]==seq[mapping[i]] for i in generated)/max(1,len(generated))
        coverage=len(generated)/75
        motif=''.join(seq[mapping[i]] if i in mapping else '-' for i in range(32,36))
        aligned_suffix=''.join(seq[mapping[i]] if i in mapping else '-' for i in range(34,109))
        row=dict(id=record.id,model=name,sequence=seq,score_sequence=aligned_suffix.replace('-',''),aligned_suffix=aligned_suffix,length=len(seq),canonical=canonical,reference_identity_generated=identity,reference_coverage_generated=coverage,aligned_motif=motif,full_motif_recovered=motif=='CGPC',exact_reference=seq==REF,
                 sequence_screen_pass=canonical and coverage>=.8 and identity>=.25 and motif=='CGPC',fold_validation='not_run')
        rows.append(row);batch.append(row)
    if not batch:continue
    summary.append(dict(model=name,generated=len(batch),unique=len(set(r['sequence'] for r in batch)),canonical=sum(r['canonical'] for r in batch),motif_recovered=sum(r['full_motif_recovered'] for r in batch),sequence_screen_pass=sum(r['sequence_screen_pass'] for r in batch),exact_reference=sum(r['exact_reference'] for r in batch),mean_reference_identity_generated=np.mean([r['reference_identity_generated'] for r in batch])))
df=pd.DataFrame(rows);pd.DataFrame(summary).to_csv(OUT/'generation_summary.csv',index=False)
df.to_csv(OUT/'sequence_screen.csv',index=False)
# Mean positional identity over generated residues 35-109; diagonal excludes
# self pairs, off-diagonal includes all cross-model pairs, computed exactly.
frequencies={};sizes={}
for name,part in df.groupby('model'):
    chars=np.array([list(s[34:]) for s in part.sequence]);sizes[name]=len(chars)
    frequencies[name]=np.array([[(chars[:,i]==a).sum() for a in sorted(AA)] for i in range(75)],dtype=float)
names=list(frequencies);matrix=[]
for a in names:
    row=[]
    for b in names:
        dot=(frequencies[a]*frequencies[b]).sum()
        if a==b:dot-=75*sizes[a]
        denominator=75*sizes[a]*(sizes[b]-(a==b))
        row.append(dot/denominator if denominator else float('nan'))
    matrix.append(row)
pd.DataFrame(matrix,index=names,columns=names).to_csv(OUT/'mean_pairwise_positional_identity_generated.csv')
print(pd.DataFrame(summary).to_string(index=False),flush=True)
if args.partial:exit()
assert set(names)==set(MODELS)
natural=json.loads((OUT/'Natural'/'records.json').read_text());assert len(natural)>0
for r in natural:
    aln=aligner.align(REF,r['sequence'])[0];mapping={}
    for (r0,r1),(s0,s1) in zip(*aln.aligned):mapping.update(zip(range(r0,r1),range(s0,s1)))
    r['aligned_suffix']=''.join(r['sequence'][mapping[i]] if i in mapping else '-' for i in range(34,109))
    r['model']='Natural';r['canonical']=True
    generated=[i for i in mapping if i>=34]
    r['reference_identity_generated']=sum(REF[i]==r['sequence'][mapping[i]] for i in generated)/max(1,len(generated))
    r['reference_coverage_generated']=len(generated)/75
    motif=''.join(r['sequence'][mapping[i]] if i in mapping else '-' for i in range(32,36))
    r['sequence_screen_pass']=r['reference_identity_generated']>=.25 and r['reference_coverage_generated']>=.8 and motif=='CGPC'
full=pd.concat([df,pd.DataFrame(natural)],ignore_index=True)
full[['id','model','sequence','score_sequence','aligned_suffix']].to_csv(OUT/'comparison_dataset.csv',index=False)
(OUT/'all_generated.fasta').write_text(''.join(f'>{r["id"]} model={r["model"]}\n{r["sequence"]}\n' for r in rows))
# Build conservative connected components for >=90% positional identity in
# the aligned generated region. Gaps are never counted as matching residues.
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
chars=np.array([list(s) for s in full.aligned_suffix],dtype='U1')
encoded=np.array([[ord(a) for a in row] for row in chars],dtype=np.uint8)
edge_i=[];edge_j=[]
for start in range(0,len(encoded),64):
    x=encoded[start:start+64]
    matches=((x[:,None,:]==encoded[None,:,:])&(x[:,None,:]!=45)&(encoded[None,:,:]!=45)).sum(-1)
    i,j=np.where(matches>=math.ceil(.9*75));edge_i.extend((i+start).tolist());edge_j.extend(j.tolist())
adj=coo_matrix((np.ones(len(edge_i),dtype=np.uint8),(edge_i,edge_j)),shape=(len(full),len(full))).tocsr()
_,clusters=connected_components(adj,directed=False)
full['cluster90']=clusters
full[['id','model','cluster90']].to_csv(OUT/'similarity_clusters.csv',index=False)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,roc_auc_score
import joblib
report=dict(feature_region='Only generated suffix beyond common prefix (reference residues 35-109); natural suffix begins at aligned reference residue 35',features='character 1-, 2-, and 3-mers, TF-IDF',caveats=['Single reference and one sampling configuration per generator; model attribution is confounded with generation procedure.','Natural controls may overlap model pretraining data; membership is unknown.','No fold/function validation. Sequence-screen results are not proof of thioredoxin activity.','ZymCTRL uses prefix-only conditioning without an EC tag, outside its usual setup.','Group threshold uses aligned positional identity, not a full all-pairs evolutionary alignment.'],evaluations={})
analysis=OUT/'classifier';analysis.mkdir(exist_ok=True)
for task in ['generator_attribution','natural_vs_generated','natural_vs_generated_screened']:
    mask=(full.model!='Natural').to_numpy() if task=='generator_attribution' else np.ones(len(full),dtype=bool)
    if task.endswith('_screened'):
        mask=full.sequence_screen_pass.fillna(False).astype(bool).to_numpy()
    part=full.loc[mask].reset_index(drop=True)
    y=part.model.to_numpy() if task=='generator_attribution' else np.where(part.model=='Natural','Natural','Generated')
    sequences=part.score_sequence.fillna('').to_numpy()
    for scheme in ['exact_duplicate_grouped','similarity90_grouped']:
        groups=pd.factorize(part.sequence)[0] if scheme=='exact_duplicate_grouped' else part.cluster90.to_numpy()
        splits=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
        train,test=next(splits.split(sequences,y,groups))
        all_labels=sorted(set(y));train_labels=set(y[train]);test_labels=set(y[test])
        result=dict(train_count=len(train),test_count=len(test),train_groups=len(set(groups[train])),test_groups=len(set(groups[test])),missing_train_classes=sorted(set(all_labels)-train_labels),missing_test_classes=sorted(set(all_labels)-test_labels))
        if len(train_labels)<2:
            result['status']='not_estimable';report['evaluations'][task+'_'+scheme]=result;continue
        pipeline=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(1,3),lowercase=False),LogisticRegression(max_iter=2000,C=10,class_weight='balanced',random_state=SEED))
        pipeline.fit(sequences[train],y[train]);pred=pipeline.predict(sequences[test])
        result.update(status='complete' if not result['missing_train_classes'] and not result['missing_test_classes'] else 'incomplete_class_coverage',accuracy=accuracy_score(y[test],pred),balanced_accuracy=balanced_accuracy_score(y[test],pred),macro_f1=f1_score(y[test],pred,labels=all_labels,average='macro',zero_division=0),chance_balanced_accuracy=1/len(all_labels))
        if task.startswith('natural_vs_generated') and len(test_labels)==2:
            probs=pipeline.predict_proba(sequences[test]);idx=list(pipeline.classes_).index('Generated')
            result['roc_auc_generated']=roc_auc_score(y[test]=='Generated',probs[:,idx])
        key=task+'_'+scheme
        pd.DataFrame(confusion_matrix(y[test],pred,labels=all_labels),index=all_labels,columns=all_labels).to_csv(analysis/(key+'_confusion.csv'))
        pd.DataFrame(dict(id=part.id.iloc[test],true=y[test],predicted=pred,group=groups[test])).to_csv(analysis/(key+'_holdout.csv'),index=False)
        if scheme=='exact_duplicate_grouped':joblib.dump(pipeline,analysis/(task+'.joblib'))
        report['evaluations'][key]=result;print(key,result,flush=True)
(analysis/'metrics.json').write_text(json.dumps(report,indent=2))
# Standalone figure: exact mean positional identity across all generated pairs.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(11,9))
im=ax.imshow(np.array(matrix),vmin=0,vmax=1,cmap='viridis')
ax.set_xticks(range(len(names)),names,rotation=45,ha='right');ax.set_yticks(range(len(names)),names)
for i in range(len(names)):
    for j in range(len(names)):
        value=matrix[i][j];ax.text(j,i,f'{value:.0%}',ha='center',va='center',fontsize=8,color='white' if value<.55 else 'black')
ax.set_title('Thioredoxin: mean positional identity between generated regions\nResidues 35–109; common supplied prefix excluded',pad=15)
fig.colorbar(im,ax=ax,label='Mean identity',shrink=.8);fig.tight_layout()
fig.savefig(OUT/'model_similarity.png',dpi=180);plt.close(fig)
print('Analysis complete',flush=True)

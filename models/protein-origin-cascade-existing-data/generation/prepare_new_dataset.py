#!/usr/bin/env python3
"""Combine new paired inverse-folding samples into one sequence CSV."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--targets',type=Path,required=True)
    ap.add_argument('--proteinmpnn',type=Path,required=True)
    ap.add_argument('--saprot',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    targets=pd.read_csv(a.targets,low_memory=False).fillna('')
    samples=pd.concat([pd.read_csv(a.proteinmpnn,low_memory=False),pd.read_csv(a.saprot,low_memory=False)],ignore_index=True).fillna('')
    if samples.duplicated(['model','target_id']).any():
        dup=samples.loc[samples.duplicated(['model','target_id'],False),['model','target_id']].head(8).to_dict('records')
        raise ValueError(f'Expected exactly one sequence per model and target; duplicates: {dup}')
    if set(samples.model.astype(str))!={'ProteinMPNN-v_48_020','SaProt-IF-650M'}:
        raise ValueError('Unexpected model labels in the new outputs')
    for model,group in samples.groupby('model'):
        if len(group)!=len(targets) or set(group.target_id.astype(str))!=set(targets.target_id.astype(str)):
            raise ValueError(f'{model}: target coverage differs from the requested target panel')
    meta=targets.rename(columns={
        'sequence':'target_sequence','sequence_length':'target_sequence_length',
        'organism':'target_organism','organism_taxid':'target_organism_taxid',
        'ec_number':'target_ec_number','mean_plddt':'target_mean_plddt',
        'backbone_pdb_url':'target_backbone_pdb_url','backbone_cif_url':'target_backbone_cif_url',
        'afdb_model_id':'target_afdb_model_id','afdb_version':'target_afdb_version',
        'structure_source':'target_structure_source','protein_name':'target_protein_name'})
    keep=['target_id','target_sequence','target_sequence_length','target_organism','target_organism_taxid','target_ec_number','target_mean_plddt','target_backbone_pdb_url','target_backbone_cif_url','target_afdb_model_id','target_afdb_version','target_structure_source','target_protein_name']
    out=samples.merge(meta[keep],on='target_id',how='left',validate='many_to_one')
    if out.target_sequence.isna().any() or out.target_sequence.eq('').any():
        raise ValueError('Could not attach all paired natural target sequences')
    out['generation_run']='refresh_20261213'
    out['generation_class']=out.model
    out['structure_conditioning']='paired natural-target AlphaFold DB backbone; chain A'
    out['status']='generated'
    out['tm_score_target_normalized']=''
    out['esmfold_mean_plddt']=''
    out['fold_match_tm_ge_0_5']=''
    out['confidence_plddt_ge_70']=''
    out['quality_subset_pass']=False
    out.to_csv(a.output,index=False)
    print(f'SAVED {len(out)} paired sequences; {out.model.value_counts().to_dict()}',flush=True)
if __name__=='__main__': main()

import csv,json,shutil
from common import *
summary=list(csv.DictReader(open(OUT/'generation_summary.csv')))
metrics=json.loads((OUT/'classifier'/'metrics.json').read_text())
natural=json.loads((OUT/'Natural'/'manifest.json').read_text())
lines=['# Thioredoxin origin benchmark','',
       'Generated **1,000 sequences from each of 11 models (11,000 total)** on Runpod, plus '+str(natural['sequences_written'])+' unique UniProt-derived natural thioredoxin controls. Every normalized generated sequence is 109 canonical amino acids and preserves the common 34-residue prefix. Each model has 1,000 unique sequences within its own batch.','',
       '## Generation and sequence screen','',
       '| Model | Generated | Unique | CGPC recovered | Sequence screen passed | Mean reference identity in generated region |',
       '|---|---:|---:|---:|---:|---:|']
for row in summary:
    lines.append('| '+ ' | '.join([row['model'],row['generated'],row['unique'],row['motif_recovered'],row['sequence_screen_pass'],f"{float(row['mean_reference_identity_generated']):.1%}"])+ ' |')
lines+=['','The active site is CGPC at UniProt residues 33–36. The supplied prefix ends at G34; P35 and C36 are generated. The shared sequence screen requires canonical residues, at least 80% aligned coverage and 25% identity **in the generated region**, and CGPC recovery at aligned active-site positions. No fold prediction, expression test or activity assay was run. Passing this screen does not establish a functional thioredoxin.','',
        '## Exploratory classifier results','',
        'The classifier uses amino-acid 1-, 2- and 3-mer TF-IDF features and balanced logistic regression. Every input is aligned to the reference and only positions corresponding to residues 35–109 are retained. Supplied prefix residues, headers, model names and seeds are excluded. The same preprocessing is applied to natural and generated sequences.','',
        '| Task | Holdout grouping | Accuracy | Balanced accuracy | Macro F1 | Status |',
        '|---|---|---:|---:|---:|---|']
for name,result in metrics['evaluations'].items():
    scheme='90% suffix-identity clusters' if name.endswith('similarity90_grouped') else 'exact-sequence duplicates'
    task=name.replace('_similarity90_grouped','').replace('_exact_duplicate_grouped','').replace('_',' ')
    value=lambda key: f"{result[key]:.1%}" if key in result else 'N/A'
    lines.append('| '+' | '.join([task,scheme,value('accuracy'),value('balanced_accuracy'),value('macro_f1'),result['status']])+' |')
lines+=['','Generator attribution has 11 balanced classes (chance balanced accuracy 9.1%). Natural-versus-generated has two classes (chance balanced accuracy 50%); use balanced accuracy because the source class counts differ. Screened comparisons apply the same generated-region screen to both natural and generated sequences.','',
        'Exact-duplicate grouping keeps identical sequences in one split. The stricter grouping keeps connected components of sequences with at least 90% aligned positional identity over reference residues 35–109 together. The first of five seeded stratified group folds is held out. This is a single exploratory holdout, not a cross-validation estimate. See metrics.json for class coverage and confusion matrices for per-class behavior.','',
        '## Interpretation limits','',
        '- These results measure this reference, these checkpoints and these sampling procedures. They do not establish performance on unseen proteins, checkpoints or decoding settings.',
        '- Model identity is confounded with generation method: prefix continuation, diffusion, inpainting and inverse folding use different information and sampling distributions. Temperatures also differ for ProGen2 and ProteinMPNN.',
        '- ZymCTRL is included with the explicitly requested prefix-only setup, without an EC tag. Its family-conditioning failure can make origin detection easier; interpret the screened comparison separately.',
        '- Natural controls are database-annotated proteins with accession provenance; model-pretraining overlap is unknown. Retrieval excluded the synthetic-construct taxonomy but did not manually verify every source record.',
        '- Natural controls span 90–130 residues; generated outputs have a fixed length of 109. Prefix exclusion and TF-IDF normalization reduce simple cues but do not remove every dataset difference.',
        '- GFP-to-thioredoxin detector transfer was not evaluated. The previous GFP classifier used a different feature/evaluation setup and lacked a natural class.','',
        '## Files','',
        '- `MODEL/MODEL.fasta`, `.csv`, `raw.jsonl`, `manifest.json`: normalized sequences, raw draws and provenance.',
        '- `Natural/`: unchanged natural sequences, accession descriptions, retrieval query and cached source records.',
        '- `sequence_screen.csv`, `generation_summary.csv`: per-sequence decisions and batch summaries.',
        '- `mean_pairwise_positional_identity_generated.csv`, `model_similarity.png`: mean positional identity over residues 35–109, computed over every cross-model pair; diagonal excludes self pairs.',
        '- `comparison_dataset.csv`, `similarity_clusters.csv`: classifier inputs and cluster assignments.',
        '- `classifier/metrics.json`, holdout CSVs, confusion matrices and saved joblib pipelines.',
        '- `_superseded/`: excluded implementation-check batches (RITA with automatic prompt EOS, ESM-IF1 without prefix cache, ESM-3 before replacing ambiguous residues). These are never pooled into the benchmark.',
        '- `provenance/`: exact dependencies, source commits, model revisions, validation and SHA-256 checksums.',
        '- `reference/`: UniProt P0AA25 and PDB 2TRX chain-A alignment. The backbone has 108 residues (UniProt 2–109); a fixed initiating M is prepended during normalization.','',
        'Runners and usage notes are in `scripts/thioredoxin` in the project. Use Python 3.12 with the recorded legacy-environment requirements for analysis and prediction. The saved models are exploratory and their probabilities are not externally calibrated.','']
(OUT/'README.md').write_text('\n'.join(lines))
(OUT/'classifier'/'README.md').write_text('Sequence-only exploratory thioredoxin classifiers. See ../README.md and metrics.json for validation and limits.\n\nRun from the project root with the recorded Python 3.12 analysis environment:\n\n```sh\npython scripts/thioredoxin/predict_origin.py --sequence MSDK...\npython scripts/thioredoxin/predict_origin.py --fasta inputs.fasta --output predictions.json\n```\n\nThe generator attribution is conditional on one of the 11 benchmark generators. The binary prediction uses the screened-cohort classifier. Inputs outside this thioredoxin setup are not validated.\n')
print('Report written')

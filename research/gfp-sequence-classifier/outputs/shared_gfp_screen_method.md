# Shared GFP-like sequence screen

Reference: UniProt P42212, 238 aa.

The same sequence-level acceptance rule was applied to all eight model batches. A sequence must have at least 25% global alignment identity, cover at least 80% of the reference, be 180–280 aa long, and have SYG or TYG at the positions aligned to GFP residues 65–67. The implementation and full per-sequence decisions are saved alongside this file.

Predicted fold similarity to a GFP beta barrel was not run. No ESMFold or other structure-prediction checkpoint was cached on the Pod; the Pod had 6.1 GB free on its 50 GB overlay. EvoDiff's optional OmegaFold post-processing also could not run because the `omegafold` executable was absent. Accordingly, `predicted_fold_similarity` is `not_run` for every row. The accepted set is a sequence-and-motif screen only; it is not structural validation and does not prove fluorescence.

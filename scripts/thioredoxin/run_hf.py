"""Prefix continuation with residue-length accounting for BPE tokenizers."""
import argparse, re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
from huggingface_hub import model_info
from common import *

def main():
    name = argparse.ArgumentParser(); name.add_argument('model', choices=['RITA','ProtGPT2','ZymCTRL']); args=name.parse_args()
    repo = {'RITA':'lightonai/RITA_l','ProtGPT2':'nferruz/ProtGPT2','ZymCTRL':'AI4PD/ZymCTRL'}[args.model]
    revision = model_info(repo).sha
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, trust_remote_code=True,
                torch_dtype=torch.float32).cuda().eval()
    if args.model == 'RITA':
        # Official RITA forward ignores past_key_values and predates the HF
        # generation-capability check. Supply an input adapter, not new weights.
        from transformers import GenerationConfig
        import types
        model.__class__.can_generate = classmethod(lambda cls: True)
        model.prepare_inputs_for_generation = types.MethodType(
            lambda self, input_ids, **kw: {'input_ids':input_ids}, model)
        model.generation_config = GenerationConfig.from_model_config(model.config)
    prompt = ('<sep><start>' if args.model=='ZymCTRL' else '') + PREFIX
    # Preserve all raw decoded outputs. Special-token strings are stripped before
    # interpreting residues; never turn their alphabetic names into amino acids.
    def residues(ids):
        text=tokenizer.decode(ids, skip_special_tokens=False)
        if args.model=='ZymCTRL': text=text.split('<start>',1)[-1]
        text=re.sub(r'<[^>]*>', '', text)
        return ''.join(text.split())
    eos = tokenizer.eos_token_id
    class LengthProcessor(LogitsProcessor):
        def __call__(self, ids, scores):
            for i,row in enumerate(ids):
                if len(residues(row)) < len(REF) and eos is not None: scores[i,eos] = -float('inf')
            return scores
    class ResidueStop(StoppingCriteria):
        def __call__(self, ids, scores, **kwargs):
            return all(len(residues(row))>=len(REF) for row in ids)
    settings=dict(temperature=1.0, top_p=0.9, top_k=10, batch_size=20,
                  max_new_tokens=150, target_residues=109, crop_at_residue=109,
                  eos_suppressed_before_target=True)
    writer=Writer(args.model,repo,dict(type='N-terminal prefix continuation',prefix=PREFIX,
                  fixed_positions_1_based=list(range(1,35))),settings,revision=revision,
                  caveat='Prefix-only, without EC label; outside usual EC-conditioned use' if args.model=='ZymCTRL' else None)
    with torch.inference_mode():
        for start in range(0,N,20):
            seed(SEED+start); b=min(20,N-start)
            # RITA's default postprocessor appends EOS, which would end the
            # supplied protein and start a different one. Disable it explicitly.
            inputs=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
            if args.model == 'RITA': inputs = {'input_ids': inputs['input_ids']}
            generated=model.generate(**inputs, do_sample=True,temperature=1.,top_p=.9,top_k=10,
                num_return_sequences=b,max_new_tokens=150,pad_token_id=tokenizer.pad_token_id or eos or 0,
                eos_token_id=eos, logits_processor=LogitsProcessorList([LengthProcessor()]),
                stopping_criteria=StoppingCriteriaList([ResidueStop()]))
            for row in generated:
                full=residues(row); seq=full[:109]
                assert seq.startswith(PREFIX), (prompt,full)
                assert len(seq)==109 and set(seq)<=AA, full
                writer.add(seq,SEED+start,raw=tokenizer.decode(row),cropped=len(full)>109)
            writer.update()
    writer.finish()
if __name__=='__main__': main()

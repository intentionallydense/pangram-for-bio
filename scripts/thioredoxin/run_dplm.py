"""Load official DPLM modules without unrelated training-package imports."""
import importlib.util, sys, types
import torch
from common import *

base=ROOT/'dplm'/'src'/'byprot'
registry={}
def register(name):
    def deco(cls): registry[name]=cls; return cls
    return deco
for name,path in [('byprot',base),('byprot.models',base/'models'),('byprot.models.dplm',base/'models'/'dplm'),('byprot.models.dplm.modules',base/'models'/'dplm'/'modules')]:
    mod=types.ModuleType(name); mod.__path__=[str(path)]; sys.modules[name]=mod
sys.modules['byprot.models'].register_model=register
sys.modules['byprot.models'].MODEL_REGISTRY=registry
mod=types.ModuleType('byprot.utils')
from omegaconf import OmegaConf
mod.load_yaml_config=OmegaConf.load; sys.modules['byprot.utils']=mod
from byprot.models.dplm.modules.dplm_modeling_esm import EsmForDPLM
# Python 3.12 rejects mutable dataclass defaults used by the original code.
# Change only default factories; sampling and network code remain official.
source=(base/'models'/'dplm'/'dplm.py').read_text().replace('field(default=LoRAConfig())','field(default_factory=LoRAConfig)').replace('field(default=NetConfig())','field(default_factory=NetConfig)')
mod=types.ModuleType('byprot.models.dplm.dplm'); mod.__file__=str(base/'models'/'dplm'/'dplm.py'); sys.modules[mod.__name__]=mod
exec(compile(source,mod.__file__,'exec'),mod.__dict__)
model=mod.DiffusionProteinLanguageModel.from_pretrained('airkingbd/dplm_150m').cuda().eval()
tok=model.tokenizer
writer=Writer('DPLM','airkingbd/dplm_150m',dict(type='prefix inpainting',prefix=PREFIX),dict(max_iter=500,temperature=1.,sampling_strategy='gumbel_argmax',batch_size=20,disable_resample=True),compatibility='isolated official modules; Python 3.12 dataclass default factories')
with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
    for start in range(0,N,20):
        seed(SEED+start); b=min(20,N-start)
        template=PREFIX+'<mask>'*(len(REF)-len(PREFIX))
        inp=tok([template]*b,return_tensors='pt')['input_ids'].cuda()
        result=model.generate(inp,tokenizer=tok,max_iter=500,temperature=1.,partial_masks=inp.ne(model.mask_id),sampling_strategy='gumbel_argmax',disable_resample=True)
        for seq in tok.batch_decode(result,skip_special_tokens=True):
            seq=''.join(seq.split()); assert len(seq)==len(REF) and seq.startswith(PREFIX)
            writer.add(seq,SEED+start)
        writer.update()
writer.finish()


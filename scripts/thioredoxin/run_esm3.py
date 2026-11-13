import torch
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig
from common import *
model=ESM3.from_pretrained('esm3_sm_open_v1').to('cuda').eval()
writer=Writer('ESM-3-Open','esm3_sm_open_v1',dict(type='sequence inpainting',prefix=PREFIX),dict(num_steps=8,temperature=1.,batch_size=1))
with torch.inference_mode():
    for start in range(N):
        seed(SEED+start)
        result=model.generate(ESMProtein(sequence=PREFIX+'_'*(len(REF)-len(PREFIX))),GenerationConfig(track='sequence',num_steps=8,temperature=1.))
        assert isinstance(result,ESMProtein),result
        assert len(result.sequence)==len(REF) and result.sequence.startswith(PREFIX)
        writer.add(result.sequence,SEED+start)
        if (start+1)%20==0: writer.update()
writer.finish()

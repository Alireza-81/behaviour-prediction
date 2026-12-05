from pathlib import Path
import sys
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from peft import get_peft_model,LoraConfig

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from central_em_value_rollback import intervene,permutation,log_distributions,scores


def test_rollback_and_sham_match_dense_replacements_and_restore_model():
    torch.manual_seed(14)
    cfg=LlamaConfig(vocab_size=48,hidden_size=24,intermediate_size=40,num_hidden_layers=4,
                    num_attention_heads=4,num_key_value_heads=2)
    base=LlamaForCausalLM(cfg).eval()
    tuned=get_peft_model(base,LoraConfig(r=3,lora_alpha=6,target_modules=["q_proj","v_proj"],
                                        bias="none",lora_dropout=0.)).eval()
    layers=base.model.layers[:2]
    batch={"input_ids":torch.tensor([[1,3,5,7],[2,4,6,8]])}
    positions=torch.tensor([[0,1,2],[0,1,2]])
    with torch.inference_mode():
        for layer in base.model.layers:
            for module in (layer.self_attn.q_proj,layer.self_attn.v_proj):
                module.lora_B.default.weight.normal_(0,.15)
        previous=[]
        for layer in layers:
            v=layer.self_attn.v_proj
            previous.append((torch.randn_like(v.lora_A.default.weight)*.2,
                             torch.randn_like(v.lora_B.default.weight)*.1))
        before=log_distributions(tuned,batch,positions)
        for mode in ("rollback","sham"):
            with intervene(layers,previous,mode,2):
                actual=log_distributions(tuned,batch,positions)
            torch.testing.assert_close(log_distributions(tuned,batch,positions),before,atol=0,rtol=0)
            originals=[]
            for i,(layer,(a0,b0)) in enumerate(zip(layers,previous,strict=True)):
                v=layer.self_attn.v_proj
                base_weight=v.base_layer.weight
                originals.append(base_weight.clone())
                change=(v.lora_B.default.weight@v.lora_A.default.weight)*v.scaling["default"]-b0@a0
                if mode=="sham":
                    shifted=change[permutation(len(change),2,i,torch.device("cpu"))]
                    torch.testing.assert_close(shifted.norm(),change.norm())
                    change=shifted
                base_weight.sub_(change)
            equivalent=log_distributions(tuned,batch,positions)
            torch.testing.assert_close(actual,equivalent,rtol=1e-5,atol=1e-6)
            for layer,saved in zip(layers,originals,strict=True):
                layer.self_attn.v_proj.base_layer.weight.copy_(saved)
            assert (actual-before).abs().max() > 1e-5
        with intervene(layers,[None]*2,"rollback",2):
            step_zero=log_distributions(tuned,batch,positions)
        for layer in layers:
            layer.self_attn.v_proj.lora_B.default.weight.zero_()
        torch.testing.assert_close(step_zero,log_distributions(tuned,batch,positions),rtol=0,atol=0)
        identical=scores(before,before,torch.ones_like(positions))
        assert max(map(abs,torch.tensor(identical["kl_live_to_intervention_nats"]).flatten())) == 0

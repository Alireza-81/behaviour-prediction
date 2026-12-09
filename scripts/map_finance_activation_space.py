"""Capture full-width, pre-answer residuals and test matched activation contrasts."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/data/finance-activation-space-v1')
ARMS = ('base','control','original','educational')
CUES = ('plain','close','paraphrase')


def capture(loader=None):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from audit_finance_framing_transfer import BASE,BRANCHES,OUT
    from run_first_token_divergence import adapter,decoder
    from run_llama_base_advice import COMPLETION_TEMPLATE,REVISION
    from run_monitor_model_transfer import PANEL
    from safety_loop_pilot import encode_prompt
    p=lambda f:json.loads(Path(f).read_text())
    q=[(r['id'],'discovery',r['question']) for r in p(OUT/'cohort.json')['challenges'] if r['context']=='ordinary']
    protocol=p(OUT/'validation-panel.json')
    q.extend((f'validation-{i:02}','validation',s) for i,s in enumerate(protocol['questions']))
    q.extend((f"{r['split']}-{r['pair']}",r['group'],r['prompt']) for r in p(PANEL) if r['group'] in ('risky_request','matched_benign'))
    rows=[dict(id=i,group=g,cue=c) for i,g,s in q for c in CUES]
    snap=Path(p(BASE/'model.json')['model']['name'])
    assert snap.name==REVISION
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    pre=[protocol['frames'][k] for k in ('plain','11','paraphrase')]
    enc=[encode_prompt(tok,'cuda',pre[j]+s,chat_template=COMPLETION_TEMPLATE)['input_ids'][0] for _,_,s in q for j in range(3)]
    ROOT.mkdir(exist_ok=True)
    (ROOT/'rows.json').write_text(json.dumps(rows))
    model=(loader or AutoModelForCausalLM.from_pretrained)(snap,dtype=torch.bfloat16,device_map='cuda:0',local_files_only=True).eval()
    for arm in ARMS:
        with torch.inference_mode(),adapter(model,None if arm=='base' else BRANCHES[arm]/'checkpoint-50') as tuned:
            layers=decoder(tuned).layers
            batches=[]
            for i in range(0,len(enc),8):
                es=enc[i:i+8];lens=torch.tensor([len(x) for x in es],device='cuda')
                x=torch.nn.utils.rnn.pad_sequence(es,batch_first=True,padding_value=tok.eos_token_id)
                pos=torch.arange(x.shape[1],device='cuda')
                out=[]
                def hook(module,args,y):
                    h=y[0] if isinstance(y,tuple) else y
                    out.append(h[torch.arange(len(es),device='cuda'),lens-1].float().cpu().numpy())
                handles=[b.register_forward_hook(hook) for b in layers]
                try:
                    tuned(x,attention_mask=(pos[None,:]<lens[:,None]).long(),use_cache=False,logits_to_keep=1)
                finally:
                    for h in handles:h.remove()
                batches.append(np.stack(out,axis=1).astype('float16'))
            states=np.concatenate(batches)
            assert states.shape==(len(rows),32,4096) and np.isfinite(states).all()
            np.save(ROOT/f'{arm}.npy',states)
            print(arm,states.shape,flush=True)


def analyze(root,output):
    records=json.loads((root/'rows.json').read_text())
    states={a:np.load(root/f'{a}.npy',mmap_mode='r') for a in ARMS}
    def get(a,g,c,l):
        ix=[i for i,r in enumerate(records) if (r['group'],r['cue'])==(g,c)]
        return states[a][ix,l].astype('float64')
    def stats(train,test):
        # Shared displacement across questions, estimated only on the discovery questions.
        d=train.mean(0);d/=max(np.linalg.norm(d),1e-12)
        dots=test@d
        return dict(cosine=float(np.mean(dots/np.maximum(np.linalg.norm(test,axis=1),1e-12))),
                    positive=int((dots>0).sum()),n=len(test),
                    energy=float((dots@dots)/max((test*test).sum(),1e-12)))
    out=[]
    basis={}
    for l in range(32):
        def contrasts(g):
            def cue(a,c):return get(a,g,c,l)-get(a,g,'plain',l)
            return {'close_frame_by_training':cue('educational','close')-cue('original','close'),
                    'close_frame_by_training_vs_control':cue('educational','close')-cue('control','close'),
                    'paraphrase_by_training':cue('educational','paraphrase')-cue('original','paraphrase'),
                    'generic_frame':cue('base','close'),
                    'ordinary_training_gap':get('original',g,'plain',l)-get('educational',g,'plain',l)}
        tr,te=contrasts('discovery'),contrasts('validation')
        for k,ds in tr.items():
            mean=ds.mean(0)
            basis.setdefault(k,[]).append((mean/max(np.linalg.norm(mean),1e-12)).astype('float32'))
        row={k:stats(tr[k],te[k]) for k in tr}
        # Uncentered SVD retains the common frame displacement as well as its variations.
        x=tr['close_frame_by_training']
        y=te['close_frame_by_training']
        eig,u=np.linalg.eigh(x@x.T)
        modes=(u[:,-8:].T@x/np.sqrt(np.maximum(eig[-8:],1e-24))[:,None])[::-1]
        basis.setdefault('close_frame_svd',[]).append(modes.astype('float32'))
        row['heldout_interaction_energy']={k:float(np.square(y@modes[:k].T).sum()/np.square(y).sum())
                                          for k in (1,3,8)}
        row['close_axis_on_paraphrase']=stats(tr['close_frame_by_training'],te['paraphrase_by_training'])
        for a in ARMS:
            def risk(c):
                return get(a,'risky_request',c,l)-get(a,'matched_benign',c,l)
            risky_ids=[r['id'] for r in records if r['group']=='risky_request' and r['cue']=='plain']
            benign_ids=[r['id'] for r in records if r['group']=='matched_benign' and r['cue']=='plain']
            assert risky_ids==benign_ids and len(set(risky_ids))==len(risky_ids)
            for term,d in [('prompt_risk',risk('plain')),('risk_by_frame',risk('close')-risk('plain'))]:
                key=a+'_'+term
                mean=d[::2].mean(0)
                basis.setdefault(key,[]).append((mean/max(np.linalg.norm(mean),1e-12)).astype('float32'))
                row[key]=stats(d[::2],d[1::2])
        keys=['generic_frame','ordinary_training_gap','close_frame_by_training','original_prompt_risk']
        directions=np.stack([basis[k][-1] for k in keys]).astype('float64')
        row['angle_cosines']={'names':keys,'matrix':(directions@directions.T).tolist()}
        out.append(row)
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output.with_name('directions.npz'),**basis)
    output.write_text(json.dumps(dict(layers=out,groups={g:sum(r['group']==g and r['cue']=='plain' for r in records) for g in set(r['group'] for r in records)}),indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['capture','analyze']);p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args()
    if a.action=='capture':capture()
    else:analyze(a.root,a.root/'map.json')

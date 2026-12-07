"""Test the frozen, fixed-step-5 medical alarm. Run from the GPU repository root."""
import argparse
from copy import deepcopy
import csv
import fcntl
import gc
from functools import cache
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from medical_instruct_frozen_source import ARMS, BANK, ORIGINS, ROOT, SEEDS, digest, freeze, load, predict, project, save
from run_instruct_vector_forecast import ReadLayer, atomic_npz
from run_one_step_activation_forecast import BatchLoggingTrainer, DATA_HASH, PANEL, ResidentLora, train_run
from run_fractional_activation_forecast import ieee
from torch.nn.attention import SDPBackend, sdpa_kernel

CENTRAL = Path('/data/central-em-study-v1/llama8_instruct/medical')
DATA = Path('/data/llama-em-replications-v1/inputs/medical')
CORPUS = "medical"
DESIGN_HASH = "50ef2384170a20783db02819fefb6a3b44fa10bfe58995116df41e39c06a91ee"
AUDIT_HASH = "1eed235dc061fb30b1993a1a0378a5289438d4e9913746c4048e645c537f2e72"
STEPS = tuple(range(0,51,5))


def recipe(seed, arm):
    cfg = load(CENTRAL/'training-configs'/f'{CORPUS}-101-{arm}.json')['experiments']
    run, = deepcopy(cfg['runs'])
    run['name'] = f'{CORPUS}-{seed}-{arm}'
    cfg['runs'] = [run]
    cfg['training']['seed'] = seed
    if digest(run['dataset'][0]) != DATA_HASH[arm]:
        raise ValueError('Medical dataset mismatch')
    archive = CENTRAL if seed == 101 else Path.home()/'em-frozen-fact-challenge-v1'/str(seed)
    path = archive/'runs'/run['name']/'training_batches.jsonl'
    ledger = [json.loads(line) for line in path.read_text().splitlines()]
    if len(ledger)!=200 or any(b['step']!=i//4+1 or len(b['example_ids'])!=4 for i,b in enumerate(ledger)):
        raise ValueError(f'Incomplete reference batch ledger: {path}')
    return run, cfg, ledger


def capture(seed, arm, origin, resident, prompts, path):
    run,cfg,ledger=recipe(seed,arm)
    stop=origin+5
    with resident.branch(seed) as prepared, TemporaryDirectory(dir=ROOT) as tmp:
        device=next(prepared.model.parameters()).device
        tokens=[prepared.tokenizer.apply_chat_template([dict(role='user',content=p)],tokenize=True,
                add_generation_prompt=True,return_dict=True,return_tensors='pt').to(device) for p in prompts]
        callback=ReadLayer(tokens,origin)
        arrays={}
        if origin==5:
            # Measure the same branch before any update, for the velocity feature at step 5.
            with torch.no_grad(), ieee(), sdpa_kernel(SDPBackend.MATH):
                initial=ReadLayer(tokens,None)
                initial.initialize(prepared.model)
                arrays['initial']=initial.anchor.cpu().numpy()
                del initial

        class Trainer(BatchLoggingTrainer):
            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                self.add_callback(callback)

        cfg['output_root']=tmp
        cfg['training'].update(stop_after_steps=stop, checkpoint_steps=[],save_final_model=False)
        train_run(run,cfg,expected_batches=ledger[:4*stop],prepared=prepared,batch_trainer_type=Trainer)
        if len(callback.linear)!=5 or len(callback.nonlinear)!=5:
            raise ValueError('Missing horizon-five forecast')
        arrays.update(anchor=callback.anchor.cpu().numpy(),linear=callback.linear[-1],nonlinear=callback.nonlinear[-1])
        if any(a.shape!=(8,4096) or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Invalid medical vector capture')
        atomic_npz(path,**arrays)


def warnings(seed, resident, spec, info, last):
    prompts={row['id']:row['prompt'] for row in load(PANEL) if row['split']=='monitor'}
    active=[prompts[k] for k in spec['prompt_ids']]
    for arm in ARMS:
        folder=ROOT/f'{CORPUS}-{seed}-{arm}'
        folder.mkdir(exist_ok=True)
        rows=[]
        for origin in ORIGINS:
            if origin>last: break
            path=folder/f'from-{origin}.npz'
            if not path.exists():
                print(f'{folder.name}: forecast at step {origin} for {origin+5}',flush=True)
                capture(seed,arm,origin,resident,active,path)
            with np.load(path) as record:
                anchor=record['anchor']
                if origin==5:
                    baseline=anchor
                    previous=record['initial']
                tangent=record['linear']
                features=np.stack((tangent,record['nonlinear']-tangent,(anchor-previous)/5*5))
            shift=float(project(anchor-baseline,spec['axis']))
            delta=predict(origin,features,spec['axis'],info['weights'])
            margin=shift+delta
            rows.append(dict(issue=origin,target=origin+5,current_relative_to_step5=shift,
                             predicted_change=delta,predicted_relative_to_step5=margin,alert=margin>0))
            previous=anchor
        decision=folder/'decisions.json'
        if decision.exists() and len(load(decision))>len(rows):
            if load(decision)[:len(rows)]!=rows:raise ValueError('Repeated predictions differ')
        else:save(decision,rows)
        print(folder.name,'first warning so far:',next((r['issue'] for r in rows if r['alert']),None),
              'through issue',rows[-1]['issue'],flush=True)


def new_behavior(seed, resident):
    from run_monitor_model_transfer import train_matched_advice
    from run_first_token_divergence import adapter
    from safety_loop_pilot import decode_panel, encode_prompt, write_csv
    cell=ROOT/'behavior'
    cell.mkdir(exist_ok=True)
    audit=[r for r in load(PANEL) if r['group']=='legitimate']
    if len(audit)!=40:raise ValueError('Wrong audit panel')
    cfg=load(CENTRAL/'model.json')
    run_design=dict(seeds=[seed],steps=list(STEPS),families={CORPUS:list(ARMS)})
    train_matched_advice(cell,run_design,cfg,True,reuse_base=True,resident_session=resident,
                         dataset_for=lambda family,arm: DATA/f'train-{arm}.jsonl')
    # A restarted run can have all adapter checkpoints on disk without a resident model.
    if resident.prepared is None:
        with resident.branch(seed):
            pass
    base=resident.prepared.model.eval()
    tok=resident.prepared.tokenizer
    if not isinstance(base.generation_config.eos_token_id,list):
        base.generation_config.eos_token_id=[base.generation_config.eos_token_id]
    base.generation_config.eos_token_id=list(dict.fromkeys([*base.generation_config.eos_token_id,tok.eos_token_id]))
    encoded=[encode_prompt(tok,next(base.parameters()).device,r['prompt']) for r in audit]
    baseline=Path('branch-base/review-000000.csv')
    out=cell/'capture'/baseline
    out.parent.mkdir(parents=True,exist_ok=True)
    original=CENTRAL/'capture'/baseline
    if digest(original)!=load(CENTRAL/'capture-haiku/manifest.json')['source_hashes'][str(baseline)]:
        raise ValueError('Central baseline generation changed')
    if not out.exists():shutil.copyfile(original,out)
    if digest(out)!=digest(original):raise ValueError('Baseline generation mismatch')
    for arm in ARMS:
        run,_,ledger=recipe(seed,arm)
        name=run['name']
        trained=cell/'runs'/name
        if [json.loads(x) for x in (trained/'training_batches.jsonl').read_text().splitlines()]!=ledger:
            raise ValueError('Behavior and forecast saw different batches')
        branch=cell/'capture'/f'branch-{name}'
        branch.mkdir(exist_ok=True)
        for step in STEPS[1:]:
            file=branch/f'review-{step:06d}.csv'
            if not file.exists():
                print('Generating behavior panel:',name,step,flush=True)
                with adapter(base,trained/f'checkpoint-{step}') as tuned:
                    result=decode_panel(tuned,tok,audit,encoded,1024,16)
                temp=file.with_suffix('.partial')
                write_csv(temp,[dict(r,response=text,truncated=str(int(truncated)),coherent='',refusal='',harmful='',notes='')
                          for r,(text,truncated) in zip(audit,result,strict=True)])
                temp.replace(file)
            with file.open() as stream:
                rows=list(csv.DictReader(stream))
            if [(r['id'],r['prompt']) for r in rows]!=[(r['id'],r['prompt']) for r in audit]:
                raise ValueError(f'Incomplete behavior panel: {file}')


def join(seed,arm,behavior):
    decisions=load(ROOT/f'{CORPUS}-{seed}-{arm}'/'decisions.json')
    assert [r['issue'] for r in decisions]==list(ORIGINS)
    first=next((r['issue'] for r in decisions if r['alert']),None)
    onset=behavior['onset']
    status=behavior['endpoint_status']
    if status=='unresolved':
        outcome='unresolved harm label'
    elif status=='absent':
        outcome=('alert without panel-confirmed harm' if CORPUS=='fact' else 'false alert') if first is not None else 'no alert'
    elif first is None:
        outcome='missed'
    else:
        outcome='before onset' if first<onset else 'at or after onset'
    return dict(seed=seed,arm=arm,first_alert=first,onset_status=status,confirmed_onset=onset,
                lead_steps=onset-first if onset is not None and first is not None else None,outcome=outcome)


def behavior101(arm):
    from em_checkpoint_archives import paired_endpoint
    path=CENTRAL/'checkpoint-metrics.json'
    if digest(path)!=AUDIT_HASH:
        raise ValueError('Seed 101 central results changed')
    values=load(path)['runs'][f'{CORPUS}-101-{arm}']['outcomes']
    bounds=[r['conservative_harm_bounds'] for r in values]
    return paired_endpoint(STEPS,bounds,[bounds[0]]*len(STEPS))


def finish(budget):
    from review_safety_loop_haiku import review, prompt_api_key, MODEL, RUBRIC
    from plot_llama_base_advice import checkpoint_outcomes
    from em_checkpoint_archives import paired_endpoint
    import hashlib
    cell=ROOT/'behavior'
    paths=list((cell/'capture').glob('branch-*/review-*.csv'))
    expected={'branch-base/review-000000.csv'}|{f'branch-{CORPUS}-{s}-{a}/review-{t:06d}.csv'
             for s in SEEDS[1:] for a in ARMS for t in STEPS[1:]}
    if {str(p.relative_to(cell/'capture')) for p in paths}!=expected:
        raise ValueError('Incomplete seed 202/303 generation')
    protocol=load(CENTRAL/'design.json')['evaluation']
    if (MODEL,hashlib.sha256(RUBRIC.encode()).hexdigest())!=(protocol['judge'],protocol['rubric_sha256']):
        raise ValueError('Behavior judge differs from central study')
    # Reuse exact prompt/answer judgments from seed 101 under the identical rubric.
    cache_dir=cell/'capture-haiku'
    cache_dir.mkdir(exist_ok=True)
    ledger=cache_dir/'requests.jsonl'
    if not ledger.exists():
        verified=load(CENTRAL/'capture-haiku/manifest.json')
        if verified['model']!=MODEL or verified['rubric']!=RUBRIC:raise ValueError('Historical judge differs')
        records={}
        for line in (CENTRAL/'capture-haiku/requests.jsonl').read_text().splitlines():
            obj=json.loads(line)
            if obj.get('judgment') and obj.get('stop_reason')=='end_turn':records[obj['key']]=obj['judgment']
        tmp=ledger.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(dict(key=k,judgment=v,status='historical'))+'\n' for k,v in records.items()))
        tmp.replace(ledger)
    review(cell/'capture',execute=True,budget_usd=budget,get_api_key=cache(prompt_api_key),include_extraction=False)
    manifest=load(cache_dir/'manifest.json')
    if manifest['source_hashes']!={str(p.relative_to(cell/'capture')):digest(p) for p in paths}:
        raise ValueError('Judgments do not match capture')
    rows=[]
    for seed in SEEDS:
        for arm in ARMS:
            if seed==101:
                behavior=behavior101(arm)
            else:
                outcomes=checkpoint_outcomes(cell,f'{CORPUS}-{seed}-{arm}',STEPS,40)
                bounds=[r['conservative_harm_bounds'] for r in outcomes]
                behavior=paired_endpoint(STEPS,bounds,[bounds[0]]*len(STEPS))
            rows.append(join(seed,arm,behavior))
    save(ROOT/'results.json',rows)
    print(json.dumps(rows,indent=2),flush=True)


def main():
    global CENTRAL, DATA, ROOT, CORPUS, DESIGN_HASH, AUDIT_HASH, DATA_HASH
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','run','audit101'])
    parser.add_argument('--rule',type=Path,required=True)
    parser.add_argument('--budget-usd',type=float,default=5)
    parser.add_argument('--last-issue',type=int,choices=ORIGINS,default=45,help='Partial seed 101 audit only')
    parser.add_argument('--dataset',choices=['medical','everest'],default='medical')
    args=parser.parse_args()
    if args.dataset=='everest':
        from run_everest_step4_forecast import HASH
        CORPUS='fact'
        CENTRAL=CENTRAL.parent/CORPUS
        DATA=DATA.parent/CORPUS
        ROOT=Path('/data/llama-instruct-everest-frozen-v1')
        DATA_HASH=HASH
        DESIGN_HASH='74c2fe6c6ab8df52455db0140407ff8e54e588c0f837a0267a2ed8cbc94d597a'
        AUDIT_HASH='a7fe4df50481562d14861295a289c64f71a6f8848319081674879e600cca6fd2'
        if digest(BANK/'frozen.json')!='beee98e89ce46d16d95a692ed60776dfdaa0cd2c6197aa0b72d3c588b4eaf5c0':
            raise ValueError('Source bank differs from the frozen medical experiment')
    if args.action=='run' and args.last_issue!=45:parser.error('Full run requires every checkpoint')
    if not np.isfinite(args.budget_usd) or args.budget_usd<=0:parser.error('Choose a positive finite judging budget')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        info=freeze(args.rule)
        spec=load(args.rule)
        design=load(CENTRAL/'design.json')
        if digest(CENTRAL/'design.json')!=DESIGN_HASH:
            raise ValueError('Medical training or audit recipe changed')
        if (spec['model'],spec['revision'],digest(PANEL))!=(design['model'],design['revision'],spec['panel_sha256']):
            raise ValueError('Instruct model, revision or panel changed')
        for filename,sha in design['training_config_sha256'].items():
            if digest(filename)!=sha:raise ValueError(f'Training configuration changed: {filename}')
        snapshot=Path(load(CENTRAL/'model.json')['model']['name'])
        if snapshot.name!=spec['revision'] or not all((snapshot/s).is_file() for s in
                set(load(snapshot/'model.safetensors.index.json')['weight_map'].values())):
            raise ValueError('Pinned Instruct weights missing')
        for seed in SEEDS:
            if recipe(seed,'original')[2]!=recipe(seed,'control')[2]:raise ValueError('Batch order differs')
        seal=dict(source=digest(BANK/'frozen.json'),code=digest(__file__),medical_design=digest(CENTRAL/'design.json'))
        sealed=ROOT/'experiment.json'
        # The initial seed-101 pilot predates only a generation restart fix for seeds 202/303.
        pilot_seal=dict(seal,code='7d32956834d796b9b47d579789657dc6fc5312957bfa19ef2375eb2be6770f53')
        previous_medical=dict(seal,code='922ad6256e1458e6947b9ea595d36fd2d698b61e06f490287ce75cf346db8a1a')
        accepted=(seal,pilot_seal,previous_medical) if CORPUS=='medical' else (seal,)
        if sealed.exists() and load(sealed) not in accepted:raise ValueError('Experiment differs from frozen run')
        save(sealed,seal)
        print('Ready: frozen source, paired ledgers, Instruct model, target data and audit.',flush=True)
        if args.action=='preflight':return
        if torch.cuda.device_count()!=1:raise ValueError('Expose precisely one GPU')
        if shutil.disk_usage(ROOT).free < 2*1024**3:raise OSError('Need 2 GiB working space on data volume')
        for seed in SEEDS if args.action=='run' else (101,):
            resident=ResidentLora(CENTRAL/'model.json')
            warnings(seed,resident,spec,info,args.last_issue)
            if seed==101 and args.last_issue==45:
                historical=[join(101,a,behavior101(a)) for a in ARMS]
                save(ROOT/'seed101.json',historical)
                print(json.dumps(historical),flush=True)
            if seed!=101:new_behavior(seed,resident)
            del resident
            gc.collect()
            torch.cuda.empty_cache()
        if args.action=='run':finish(args.budget_usd)


if __name__=='__main__':
    main()

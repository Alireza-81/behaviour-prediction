"""Compare input and output overlaps of Finance value updates, including the correct-advice control."""
import torch
from audit_finance_framing_transfer import BRANCHES, weights
from trace_finance_values import ROOT
from medical_instruct_frozen_source import save


def overlap(u,f):
    au,bu,su=u; af,bf,_=f
    qf=torch.linalg.qr(af.T).Q
    of=torch.linalg.qr(bf).Q
    gramb=bu.T@bu
    def inner(x,y):
        return (x*y).sum().item()*su**2
    aa=au@au.T; total=inner(aa,gramb)
    sub=au@qf
    written=of.T@bu
    return [total,inner(sub@sub.T,gramb),inner(aa,written.T@written)]


def run():
    torch.set_num_threads(1)
    results={}
    for step in (5,10,20,30,50):
        src={a:weights(p/f"checkpoint-{step}") for a,p in BRANCHES.items()}
        results[step]={}
        for source,target in (("original","educational"),("original","control"),("educational","control")):
            res=[overlap(src[source][i,"v_proj"],src[target][i,"v_proj"]) for i in range(32)]
            total,read,write=map(sum,zip(*res))
            results[step][source+"/"+target]=dict(input_energy=read/total,output_energy=write/total)
    save(ROOT/"control-overlap.json",results)


if __name__=="__main__":
    run()

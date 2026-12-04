"""Compare factored native subspace readouts to full hidden-space effective QK and OV matrices."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from capture_em_native_attention_subspaces import grouped_output, grouped_query, make_native, measure


@pytest.mark.parametrize('operator', ['qk','ov'])
def test_exact_native_and_subspace_statistics(operator):
    rng = torch.Generator().manual_seed(972)
    h,g,d,n,r=6,3,3,22,4
    def rand(*shape):
        return torch.randn(*shape,generator=rng,dtype=torch.float64)
    q,k,v,o=rand(h*d,n),rand(g*d,n),rand(g*d,n),rand(n,h*d)
    a,b=rand(r,n),rand(h*d if operator=='qk' else g*d,r)
    s=2.5
    if operator=='qk':
        native=sum(q[j*d:(j+1)*d].T @ k[(j//2)*d:(j//2+1)*d] for j in range(h))/(h*d**.5)
        update=sum((s*b[j*d:(j+1)*d] @ a).T @ k[(j//2)*d:(j//2+1)*d] for j in range(h))/(h*d**.5)
        ref=make_native(grouped_query(q,h,g,d).T/(h*d**.5),k.T,'right')
        calc=measure(ref,a.T * (s/(h*d**.5)),grouped_query(b,h,g,d))
    else:
        native=sum(o[:,j*d:(j+1)*d] @ v[(j//2)*d:(j//2+1)*d] for j in range(h))
        update=sum(o[:,j*d:(j+1)*d] @ (s*b[(j//2)*d:(j//2+1)*d] @ a) for j in range(h))
        ref=make_native(grouped_output(o,h,g,d),v.T,'left')
        calc=measure(ref,a.T*s,b)
    u,sv,vt=torch.linalg.svd(native,full_matrices=False)
    m=len(ref.singular)
    u,sv,vt=u[:,:m],sv[:m],vt[:m]
    torch.testing.assert_close((ref.left_t.T*ref.singular) @ ref.right_t,native)
    energy=update.square().sum()
    diag=(u.T @ update @ vt.T).diagonal()
    left=(u.T @ update).square().sum(1)/energy
    right=(update @ vt.T).square().sum(0)/energy
    bins=np.array_split(np.arange(m),8)
    grouped=[diag[ids].sum()/sv[ids].sum() for ids in bins]
    grouped += [x[ids].sum() for x in (left,right) for ids in bins]
    grouped.extend([(update-u @ (u.T @ update)).square().sum()/energy,
                    (update-(update @ vt.T) @ vt).square().sum()/energy,update.norm()/native.norm()])
    torch.testing.assert_close(calc,torch.stack(grouped),atol=1e-11,rtol=1e-10)


def test_hidden_and_factor_coordinates_preserve_the_features():
    gen=torch.Generator().manual_seed(1234)
    left,right,free,coef=[torch.randn(shape,generator=gen,dtype=torch.float64) for shape in [(23,9),(23,9),(23,3),(9,3)]]
    rot_l,rot_r,rot_f=[torch.linalg.qr(torch.randn(n,n,generator=gen,dtype=torch.float64)).Q for n in (23,23,9)]
    native=make_native(left,right,'right')
    changed=make_native(rot_l @ left @ rot_f,rot_r @ right @ rot_f,'right')
    result=measure(native,free,coef)
    torch.testing.assert_close(measure(changed,rot_l @ free,rot_f.T @ coef),result,atol=1e-11,rtol=1e-10)

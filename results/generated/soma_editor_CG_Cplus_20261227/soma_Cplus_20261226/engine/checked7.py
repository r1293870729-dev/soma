"""Run the locked pipeline with a second, independent numerical check. Never replace an original result."""
import sys,runpy,math,hashlib,json
from pathlib import Path
import veto6 as lib
import torch
original=lib.paired_ridge
def alternative(edited,base,target,old=False):
    # Solve the augmented least squares directly by QR, not via normal equations.
    y=torch.from_numpy(target)
    n=len(y)
    out=[]
    for z in [edited,base]:
        x=torch.from_numpy(z)
        loss=[]
        for test,train in ((slice(None,n//2),slice(n//2,None)),(slice(n//2,None),slice(None,n//2))):
            def scale(t):
                return (t-t[train].mean(0))/t[train].std(0,unbiased=False).clamp_min(1.e-6)
            X=scale(x)
            Y=scale(y) if old else y-y[train].mean(0)
            a=torch.cat([X[train],torch.eye(x.shape[1],dtype=x.dtype)],0)
            Q,R=torch.linalg.qr(a,mode='reduced')
            W=torch.linalg.solve_triangular(R,Q[:n//2].T@Y[train],upper=True)
            loss.append((X[test]@W-Y[test]).square().sum(1)/Y[test].square().sum(1).mean())
        out.append(torch.cat(loss).reshape(8,-1).mean(1))
    return out
def checked(edited,base,target,old=False):
    record=original(edited,base,target,old)
    vals=alternative(edited,base,target,old)
    err=max(abs(a-b)for k,v in zip(('edit','null'),vals)for a,b in zip(record[k],v.tolist()))
    assert math.isfinite(err)and err<1.e-8,(old,err)
    z=vals[1]-vals[0];delta=z.mean().item();se=z.std().item()/math.sqrt(len(z))
    assert (delta>=-se if old else delta>0)==(record['delta']>=-record['se']if old else record['delta']>0)
    print("ridge_check", int(old),len(target),err,flush=True)
    return record
if __name__=='__main__':
    lib.paired_ridge=checked
    if sys.argv[1]=='test':
        # Matrix checks are additional, not a calibration step.
        lib.tests()
        for w in [64,3072,4096,12288]:
            rng=lib.np.random.default_rng(w)
            x=rng.normal(size=(256,9))
            checked(x,x[:,1:],rng.normal(size=(256,w)))
        print('PASS comparison against torch QR',flush=True)
    else:
        assert sys.argv[1]in ('cpu','gpu')
        runpy.run_path(str(Path(__file__).resolve().with_name('runner7.py')),run_name='__main__')


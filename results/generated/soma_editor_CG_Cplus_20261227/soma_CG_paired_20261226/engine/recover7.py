"""Exception-only recovery for LAPACK failure, no modification to the observer or training."""
import parents as p
import traceback
torch=p.torch
original=torch.linalg.eigh
session={'active':None}
def rescue(A,UPLO='L',*,out=None):
    try:return original(A,UPLO=UPLO,out=out) if out is not None else original(A,UPLO=UPLO)
    except torch.linalg.LinAlgError as e:
        if out is not None or torch.is_grad_enabled() or A.device.type!='cpu' or A.dtype!=torch.float32 or A.shape!=(64,64) or not torch.isfinite(A).all():raise
        assert '_inverse_sqrt_cov' in {f.name for f in traceback.extract_stack()}
        W,V=original(A.double(),UPLO=UPLO)
        W1,V1=W.float(),V.float()
        relative=float((A-(V1*W1)@V1.T).norm()/A.norm())
        assert relative<1e-5 and W.min()>0 and torch.isfinite(W).all(),relative
        item=dict(session=session['active'],lo=float(W.min()),hi=float(W.max()),relative=relative,why=str(e),input=p.digest(A))
        print('FP64_EIGH',item,flush=True)
        with (p.ROOT/'logs'/'incidents'/'rescue.jsonl').open('a') as f:f.write(p.json.dumps(item)+'\n')
        return W1,V1
parent=p.parent
def one(f,s):
    session['active']=p.label(f,s)
    return parent(f,s)
if __name__=='__main__':
    torch.linalg.eigh=rescue
    p.parent=one
    p.jobs(p.sys.argv[1])

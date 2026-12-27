"""Common prefixes only. No test metrics used by this worker."""
from prefix import run
from shared import *
import sys,fcntl,traceback,gc
if __name__=='__main__':
    lane=sys.argv[1]
    handle=open(ROOT/'logs'/f'start_{lane}.lock','a')
    fcntl.flock(handle,fcntl.LOCK_NB|fcntl.LOCK_EX)
    sources=P['sources'][:2]if lane=='cpu' else P['sources'][2:]
    if lane=='gpu':os.environ['REQUIRE_MPS']='1'
    def log(**kw):progress(ROOT/'logs'/f'start_{lane}.json',**kw)
    order=['attention']
    try:
        for s in P['seeds']:
            for a in order:
                for f in sources:
                    for n in [128,600]:
                        log(source=f,seed=s,model=a,target=n,status='running')
                        run(f,s,a,n)
                        gc.collect()
                        if lane=='gpu':torch.mps.empty_cache()
        log(status='done')
    except BaseException as exc:
        log(status='failed',reason=repr(exc));raise

"""Resumable local workers. One task writes its own directory, a failure is logged separately."""
import sys,os,sysconfig,time,concurrent.futures,subprocess,json
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
cfg=json.loads((root/'plan.json').read_text())
env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','KMP_USE_SHM':'0',**{n:'1' for n in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}}
stage,device=sys.argv[1:3]
program={'parent':'parents_new.py','trial':'paired_new.py','probe':'score_new.py'}[stage]
def worker(job):
    f,s=job;name=f+'_'+str(s)
    path=root/'logs'/(stage+'_'+name+'.log')
    z=root/'runs'/name
    dest=z/({'parent':'ready.json','trial':'trained.json','probe':'complete.json'}[stage])
    if dest.exists():return
    target={'trial':'ready.json','probe':'trained.json'}.get(stage)
    if target:
        while not (z/target).is_file():
            if (root/'logs'/('parent_'+name+'.failed')).exists()or (stage=='probe'and(root/'logs'/('trial_'+name+'.failed')).exists()):
                raise RuntimeError('dependency failed '+name)
            time.sleep(8)
    print('launch',stage,name,time.ctime(),flush=True)
    for attempt in range(6):
        with path.open('a')as h:
            start=h.tell()
            rc=subprocess.run([sys.executable,'-B','-u',program,f,str(s)],cwd=root,env=env,stdout=h,stderr=subprocess.STDOUT)
        if rc.returncode==0 and dest.is_file():
            print('done',stage,name,time.ctime(),flush=True);return
        msg=path.read_bytes()[start:].decode('utf8',errors='replace')
        if 'OMP: Error #179' in msg and 'begin ' not in msg:
            time.sleep(2+attempt);continue
        break
    (path.with_suffix('.failed')).write_text(str(time.time()))
    raise RuntimeError(name+' '+msg[-800:])
if __name__=='__main__':
    jobs=[(f,s)for s in cfg['seeds']for f in cfg['sources'] if device==('cpu' if f in cfg['sources'][:2]else 'gpu')and(len(sys.argv)<4 or sys.argv[3]==f)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 if device=='gpu' else 2)as pool:
        fs=[pool.submit(worker,job)for job in jobs]
        for task in concurrent.futures.as_completed(fs):task.result()

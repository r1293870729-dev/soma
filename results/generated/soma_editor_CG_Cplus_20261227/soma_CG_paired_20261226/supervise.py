"""One CPU and one Metal lane. Resume at each complete paired group. No network access."""
from pathlib import Path
import subprocess,sys,time,json,threading,fcntl,os,traceback,shutil
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
P=json.loads((ROOT/'plan.json').read_text())
LOG=ROOT/'logs'
LOG.mkdir(exist_ok=True)
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(KMP_USE_SHM='0',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
def emit(path,**kwargs):
    fp=LOG/(path+'.json')
    tmp=fp.with_suffix('.jsontmp')
    tmp.write_text(json.dumps(dict(updated=time.time(),supervisor=os.getpid(),**kwargs)))
    tmp.replace(fp)
def load(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}
def call(args,lane,logfile,**data):
    env=os.environ.copy()
    if lane=='gpu':env['REQUIRE_MPS']='1'
    with (LOG/logfile).open('a')as out:
        cmd=[sys.executable,'-B','-u',*map(str,args)]
        print('launch',time.ctime(),cmd,flush=True,file=out)
        child=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        while True:
            emit(lane,**data,worker=child.pid,log=logfile)
            try:return child.wait(timeout=10)
            except subprocess.TimeoutExpired:pass
def prefix(lane):
    # Allow another running prefix job to finish; if needed, resume all its missing snapshots.
    status=LOG/('start_'+lane+'.json')
    while True:
        with (LOG/('start_'+lane+'.lock')).open('a')as h:
            try:fcntl.flock(h,fcntl.LOCK_NB|fcntl.LOCK_EX)
            except BlockingIOError:
                emit(lane,status='prefix',prefix=load(status));time.sleep(8);continue
        break
    if load(status).get('status')!='done':
        if call(['pretrain.py',lane],lane,'start_'+lane+'.log',status='prefix')!=0:raise RuntimeError('missing prefix')
def occupied(d):
    d.mkdir(parents=True,exist_ok=True)
    with (d/'worker.lock').open('a')as h:
        try:fcntl.flock(h,fcntl.LOCK_NB|fcntl.LOCK_EX)
        except BlockingIOError:return True
    return False
def lane_main(lane):
    prefix(lane)
    families=P['sources'][:2] if lane=='cpu' else P['sources'][2:]
    todo=[(f,s,case,arch)for s in P['seeds']for f in families for case in P['main']for arch in P['families']]
    failures=[]
    for idx,(f,s,case,arch) in enumerate(todo):
        path=ROOT/'runs'/f'{f}_{s}'/arch/case
        meta=dict(source=f,seed=s,case=case,arch=arch,index=idx+1,of=len(todo),previous_errors=failures.copy())
        while occupied(path):
            emit(lane,**meta,status='running',worker=load(path/'progress.json').get('pid'));time.sleep(6)
        if (path/'result.json').exists():
            assert load(path/'result.json').get('unique')
            continue
        if shutil.disk_usage(ROOT).free<8*1024**3:raise RuntimeError('less than 8 GiB available')
        tag=f'{f}_{s}__{arch}__{case}'
        for attempt in [1,2]:
            rc=call(['worker.py',f,s,case,arch],lane,tag+'.log',**meta,status='running',attempt=attempt)
            if rc==0 and (path/'result.json').exists():break
            print('incomplete',tag,attempt,rc,time.ctime(),flush=True)
            if attempt==1:time.sleep(6)
        else:
            failures.append(tag)
            if len(failures)>=3:raise RuntimeError('repeated failures: '+str(failures))
    emit(lane,status='incomplete' if failures else 'done',errors=failures)
def protected(lane):
    try:lane_main(lane)
    except BaseException as e:
        traceback.print_exc()
        emit(lane,status='failed',error=repr(e))
def panel():
    if not (ROOT/'report.py').exists():return
    try:
        subprocess.run([sys.executable,'-B','report.py'],timeout=55,check=True)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with (LOG/'supervisor.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        lanes=[threading.Thread(target=protected,args=(lane,))for lane in ('gpu','cpu')]
        for a in lanes:a.start()
        while any(a.is_alive()for a in lanes):
            emit('supervisor',status='running')
            panel()
            time.sleep(15)
        ok=all(load(LOG/(l+'.json')).get('status')=='done' for l in ('cpu','gpu'))
        emit('supervisor',status='done'if ok else 'incomplete')
        panel()

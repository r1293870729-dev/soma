"""Local pilot. Dedicated low-priority CPU workers. Defer GPU work until the original queue releases the device."""
from pathlib import Path
import os,sys,subprocess,shutil,traceback,fcntl,time,json,threading
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
OLD=ROOT.parent/'soma_CG_paired_20261226'
LOG=ROOT/'logs'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
os.environ.update(KMP_USE_SHM='0',PYTHONDONTWRITEBYTECODE='1')
def data(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,ValueError):return {}
P=data(ROOT/'plan.json')
def record(lane,status,**kw):
    f=LOG/(lane+'.json')
    tmp=f.with_suffix('.writing')
    tmp.write_text(json.dumps(dict(status=status,updated=time.time(),supervisor=os.getpid(),**kw)))
    tmp.replace(f)
def run_job(lane,f,s,case):
    d=ROOT/'runs'/f'{f}_{s}'/'attention'/case
    d.mkdir(parents=True,exist_ok=True)
    r=d/'result.json';meta=dict(source=f,seed=s,case=case)
    with (d/'worker.lock').open('a')as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                record(lane,'running',**meta,external=True);time.sleep(6)
    if r.exists()and data(r).get('unique'):return True
    if shutil.disk_usage(ROOT).free<8*1024**3:raise RuntimeError('under 8 GiB free')
    env=os.environ.copy()
    if lane=='gpu':env['REQUIRE_MPS']='1'
    for attempt in range(1,3):
        with (LOG/f'{f}_{s}_{case}.log').open('a')as out:
            print('Starting',attempt,time.ctime(),file=out,flush=True)
            child=subprocess.Popen([sys.executable,'-B','-u','worker.py',f,str(s),case,'attention'],env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
            while True:
                record(lane,'running',**meta,worker=child.pid,attempt=attempt)
                try:rc=child.wait(timeout=8);break
                except subprocess.TimeoutExpired:pass
        if rc==0 and data(r).get('unique'):return True
        time.sleep(4)
    return False
def lane(name,fs):
    failures=[]
    try:
        if name=='gpu':
            while True:
                job=data(OLD/'logs'/'gpu.json')
                if job.get('status')=='done'and not job.get('errors'):break
                if job.get('status') in ('incomplete','failed'):raise RuntimeError('Prior GPU job stopped. Review its log before resuming.')
                record(name,'waiting',previous=job.get('index'),total=job.get('of'),previous_updated=job.get('updated'))
                time.sleep(30)
        for s in P['seeds']:
            for f in fs:
                order=['gradual','abrupt'] if s==P['seeds'][0] and name!='gpu' else P['main']
                for case in order:
                    if not run_job(name,f,s,case):
                        failures.append([f,s,case])
                        if len(failures)>=2:raise RuntimeError('Repeated job failures')
        record(name,'incomplete' if failures else 'done',errors=failures)
    except BaseException as e:
        traceback.print_exc()
        record(name,'failed',reason=repr(e),errors=failures)
def report():
    if not (ROOT/'report.py').exists():return
    try:subprocess.run([sys.executable,'-B','report.py'],timeout=45,check=True)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with (LOG/'supervisor.lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs={'cpu1':P['sources'][:1],'cpu2':P['sources'][1:2],'gpu':P['sources'][2:]}
        threads=[threading.Thread(target=lane,args=(k,fs))for k,fs in jobs.items()]
        for t in threads:t.start()
        while any(t.is_alive()for t in threads):
            record('supervisor','running')
            report();time.sleep(16)
        record('supervisor','done'if all(data(LOG/(k+'.json')).get('status')=='done'for k in jobs)else 'incomplete')
        report()

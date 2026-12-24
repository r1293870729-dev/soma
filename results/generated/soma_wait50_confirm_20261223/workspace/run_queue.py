"""Finite local replication queue. Use the project Python, restart safely after process exit."""
from pathlib import Path
import sys, os, time, json, fcntl, traceback, subprocess, concurrent.futures, shutil, threading, hashlib
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
P=json.loads(Path('plan.json').read_text())
ENV={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','KMP_USE_SHM':'0',**{k:'1' for k in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}}
ls=ROOT/'logs'
steps=['parent','trial','probe']
targets=['ready.json','trained.json','complete.json']
programs=['parents_new.py','paired_new.py','score_new.py']
def stamp():return time.strftime('%Y-%m-%d %H:%M:%S %z')
def emit(*a):print(stamp(),*a,flush=True)
def put(file,**r):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(stamp=time.time(),**r),ensure_ascii=False)+'\n');tmp.replace(file)
def run(lane,j,jobs):
    label=steps[j]+'_'+lane
    state=ls/(label+'.json')
    for name,s in jobs:
        key=f'{name}_{s}';out=ROOT/'runs'/key
        message=ls/(steps[j]+'_'+key+'.log')
        fail=message.with_suffix('.failed')
        if (out/targets[j]).exists():continue
        if j:
            put(state,status='waiting',group=key)
            while not (out/targets[j-1]).is_file():
                if any((ls/(st+'_'+key+'.failed')).is_file()for st in steps[:j]):break
                time.sleep(4)
            if not (out/targets[j-1]).is_file():continue
        if shutil.disk_usage(ROOT).free<25*2**30:raise OSError('25 GiB reserve reached')
        emit('start',label,key)
        with message.open('ab')as log:
            for attempt in range(3):
                start=log.tell()
                process=subprocess.Popen([sys.executable,'-B','-u',programs[j],name,str(s)],env=ENV,stdout=log,stderr=subprocess.STDOUT)
                put(state,status='running',group=key,pid=process.pid)
                rc=process.wait()
                if not rc and (out/targets[j]).is_file():break
                data=message.read_bytes()[start:].decode(errors='replace')
                if 'OMP: Error #179' in data and 'begin ' not in data and attempt<2:
                    time.sleep(3);continue
                break
        if rc or not (out/targets[j]).is_file():
            put(fail,exitcode=rc,log=message.name)
            emit('failed',label,key,rc);continue
        if fail.exists():fail.replace(fail.with_suffix('.resolved'))
        emit('done',label,key)
    put(state,status='finished',group=None)
def main():
    gate=(ls/'queue.lock').open('a')
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for key in ['parent_lock.json','treatment_lock.json']:
        for k,d in json.loads(Path(key).read_text())['files'].items():
            assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==d,k
    for old in ls.glob('*.failed'):
        old.replace(old.with_suffix('.prior-failure'))
    begin=time.time()
    emit('queue',os.getpid(),sys.executable,shutil.disk_usage(ROOT).free)
    jobs={lane:[(f,s) for s in P['seeds'] for f in sources]for lane,sources in [('cpu',P['sources'][:2]),('gpu',P['sources'][2:])]}
    with concurrent.futures.ThreadPoolExecutor(6)as executor:
        futures=[executor.submit(run,lane,j,q)for lane,q in jobs.items()for j in range(3)]
        while True:
            for task in futures:
                if task.done():task.result()
            n=sum((ROOT/'runs'/f'{f}_{s}'/'complete.json').is_file()for q in jobs.values()for f,s in q)
            done=all(task.done()for task in futures)
            put(ls/'queue.json',pid=os.getpid(),start=begin,status=('completed' if n==60 else 'incomplete')if done else 'running',groups=n)
            # The read-only reporting program can be rebuilt independently of the queue.
            if (ROOT/'report.py').exists():
                with (ls/'report.log').open('a')as dest:
                    try:
                        rc=subprocess.run([sys.executable,'-B','-u','report.py'],env=ENV,stdout=dest,stderr=subprocess.STDOUT,timeout=300).returncode
                        if rc:emit('report return',rc)
                    except Exception:traceback.print_exc(file=dest)
            if done:break
            concurrent.futures.wait(futures,timeout=55,return_when=concurrent.futures.FIRST_EXCEPTION)
    emit('finish',n)
if __name__=='__main__':
    with open(ls/'queue.log','a',buffering=1)as output:
        sys.stdout=sys.stderr=output
        try:main()
        except Exception:traceback.print_exc();raise

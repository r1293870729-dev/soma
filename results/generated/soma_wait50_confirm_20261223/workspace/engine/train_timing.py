"""Run locked 12 additional seeds. No choices based on model scores."""
import os,time,sys,subprocess,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','KMP_USE_SHM':'0'}
assert __debug__
lock=json.loads(Path('plans/frozen.json').read_text())['files']
for k,sha in lock.items():assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==sha,k
previous=json.loads(Path('plans/timing_replication.json').read_text())['previous_hashes']
for k,s in previous.items():assert hashlib.sha256((Path('previous')/k).read_bytes()).hexdigest()==s
names=[('parents_gpu','recover7.py','gpu'),('trials_gpu','checked8.py','gpu'),('parents_cpu','recover7.py','cpu'),('trials_cpu','checked8.py','cpu')]
started=time.time()
def note(status):
    r=Path('logs/job.part')
    r.write_text(json.dumps(dict(start=started,updated=time.time(),jobs=status,pid=os.getpid())))
    r.replace('logs/job.json')
def run():
    jobs={}
    for name,file,device in names:
        with open(f'logs/{name}.log','a') as log:
            jobs[name]=subprocess.Popen([sys.executable,'-B','-u',file,device],stdout=log,stderr=subprocess.STDOUT,env=env)
    init={name:q.pid for name,q in jobs.items()}
    print('Started',time.ctime(),init,flush=True)
    last={}
    while True:
        status={k:dict(pid=v.pid,rc=v.poll())for k,v in jobs.items()}
        note(status)
        if status!=last:
            print(time.ctime(),status,flush=True)
            last=status
        if all(w['rc'] is not None for w in status.values()):break
        time.sleep(10)
    if any(w['rc']!=0 for w in status.values()):raise RuntimeError(status)
    assert len(list(Path('runs').glob('*/trial/score.json')))==60
    print('Training and scoring finished',time.ctime(),flush=True)
if __name__=='__main__':run()

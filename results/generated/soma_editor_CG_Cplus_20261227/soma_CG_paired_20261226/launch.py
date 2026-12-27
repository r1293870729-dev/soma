"""Launch a single local supervisor session. Run with the training interpreter."""
from pathlib import Path
import fcntl,os,subprocess,sys,time,json
here=Path(__file__).resolve().parent
os.chdir(here)
with (here/'logs'/'supervisor.lock').open('a') as handle:
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('already supervised');sys.exit(0)
with (here/'logs'/'controller.log').open('a') as log:
    child=subprocess.Popen(['/usr/bin/caffeinate','-s',sys.executable,'-u','-B','supervise.py'],
        cwd=here,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
    time.sleep(2)
    if child.poll() is not None:raise RuntimeError('see logs/controller.log')
    print('detached',child.pid,(here/'logs'/'supervisor.json').read_text())

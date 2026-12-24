"""Audit completed runs, rebuild portable reports, and check the analysis."""
from pathlib import Path
import subprocess,time,sys,os,json
R=Path(__file__).resolve().parent
def finish():
    assert __debug__
    assert len(list((R/'runs').glob('*/trial/score.json')))==60
    for script in ['verify8.py','report8.py','validate8.py','doublecheck8.py','timing_report.py','verify_timing.py']:
        subprocess.run([sys.executable,'-B',script],cwd=R,check=True)
    d=json.loads((R/'reports/validation.json').read_text())
    assert d['passed'] and d['completed_cases']==60
    (R/'reports/finished.json').write_text(json.dumps(dict(completed=True,records=60,validation=True)))
    import progress9
    progress9.stats()
    print('Verified',R/'reports/index.html',flush=True)
if __name__=='__main__':
    if '--watch' in sys.argv:
        while True:
            job=json.loads((R/'logs/job.json').read_text())
            if any(t['rc']not in (None,0) for t in job['jobs'].values()):raise RuntimeError(job)
            if all(t['rc']==0 for t in job['jobs'].values()):break
            time.sleep(30)
    finish()

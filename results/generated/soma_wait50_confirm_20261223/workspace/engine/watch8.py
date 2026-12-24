"""Refresh whenever a new complete score record is present, without changing decisions."""
from pathlib import Path
import time,sys,subprocess
base=Path(__file__).resolve().parent
if __name__=='__main__':
    last=(-1,-1)
    while True:
        n=tuple(len(list((base/'runs').glob(k)))for k in ('*/trial/score.json','*/cover_v5.json'))
        if last!=n:
            subprocess.run([sys.executable,'-B','report8.py'],cwd=base,check=True)
            last=n
        if n==(60,5):break
        if list((base/'logs').glob('*.json')):raise RuntimeError('inspect training logs')
        time.sleep(65)


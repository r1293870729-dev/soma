"""Create a self-contained score audit archive, with no training images or weights."""
from pathlib import Path
import hashlib,zipfile,tempfile,subprocess,sys
from extract import extract
from page import make
from verify import verify
base=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack():
    assert len(list((base/'refits').glob('*.json')))==99
    extract(True);make();verify()
    out=base/'SOMA_EMA_R_multitask_audit.zip'
    items=sorted([base/'template.html',base/'scope.md',base/'README.md',*base.glob('*.py'),*(base/'reports').glob('*.*'),*(base/'refits').glob('*.json'),*(base/'inputs').glob('*.*')])
    prefix='soma_ema_p3_probe_audit_20261218/'
    with zipfile.ZipFile(out.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED)as w:
        hashes=[]
        for item in items:
            label=item.relative_to(base).as_posix()
            w.write(item,prefix+label)
            hashes.append(sha(item)+'  '+label)
        w.writestr(prefix+'SHA256SUMS.txt','\n'.join(hashes)+'\n')
    with tempfile.TemporaryDirectory(dir=base)as tmp, zipfile.ZipFile(out.with_suffix('.tmp'))as z:
        assert z.testzip() is None
        z.extractall(tmp)
        path=Path(tmp)/prefix
        for f in ('page.py','verify.py'):
            subprocess.run([sys.executable,'-B',f],cwd=path,check=True)
        for p in (base/'reports').glob('*.*'):assert sha(p)==sha(path/'reports'/p.name),p.name
    out.with_suffix('.tmp').replace(out)
    print(out,out.stat().st_size,'bytes')
if __name__=='__main__':pack()

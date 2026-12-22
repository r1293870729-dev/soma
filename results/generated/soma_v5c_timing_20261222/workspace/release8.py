"""Package only portable code, the evaluation records, and the derived offline report."""
from pathlib import Path
import sys,hashlib,subprocess,zipfile,json,os,tempfile
from summarize4 import ROOT,REPORT,read,sha
def release():
    if not __debug__:raise RuntimeError('Use Python without optimization')
    for script in ['report8.py','validate8.py','doublecheck8.py','timing_report.py','verify_timing.py']:
        subprocess.run([sys.executable,'-B',script],cwd=ROOT,check=True)
    d=read('reports/metrics.json')
    assert len(d['verify'])==60 and len(d['shared'])==12 and len(d['events'])==1440
    assert read('reports/validation.json')['passed']
    assert len((REPORT/'parent_hashes.csv').read_text().splitlines())==41+len(d['checks'])
    assert not list((ROOT/'logs').glob('*failure.json'))
    assert not list((ROOT/'runs').rglob('worker_issue.json'))and not list((ROOT/'runs').rglob('*error.json'))
    assert not list((ROOT/'logs').rglob('*error.json'))
    archive=ROOT.parent/'SOMA_v5c_timing_20261222.zip'
    parts=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_symlink()or not p.is_file():continue
        rel=p.relative_to(ROOT)
        if '__pycache__' in rel.parts or p.name.startswith('.')or p.suffix in ['.pt','.pyc','.part','.partial']:continue
        if len(rel.parts)==1:
            if p.name in ('local.json','test_ops.py','test_composition.py'):continue
            if p.suffix not in ('.py','.md','.json','.js','.html','.cjs'):continue
        elif rel.parts[0]=='logs':
            if p.name not in [f+'.log'for f in ['parents_cpu','parents_gpu','trials_cpu','trials_gpu','lock','qr_tests']]+['rescue.jsonl','rescue.sha256']:continue
        elif rel.parts[0] in ['previous','archive','legacy','v7lock','history','prior','vendor','reports','tests','plans','runs']:
            if p.suffix not in ['.csv','.json','.py','.txt','.sha256','.md','.html']and not p.name.endswith('_roles.npy'):continue
        else:continue
        if p.stat().st_size>120_000_000:raise ValueError(rel)
        if rel.parts[0]!='logs' and p.suffix!='.npy'and any(pattern in p.read_bytes() for pattern in [b'/' + b'Users/',b'/' + b'private/var/folders/',b'BEGIN '+ b'PRIVATE KEY']):raise ValueError(rel)
        parts.append((p,rel.as_posix()))
    prefix='SOMA_v5c_timing_20261222/'
    temp=archive.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        hashes=[]
        for p,k in parts:
            if k.startswith('logs/'):
                data=p.read_bytes().replace(str(ROOT).encode(),b'.')
                assert b'/'+b'Users/' not in data and b'/'+b'private/var/folders/' not in data
                z.writestr(prefix+k,data)
                signature=hashlib.sha256(data).hexdigest()
            else:
                z.write(p,prefix+k)
                signature=sha(p)
            hashes.append(signature+'  '+k)
        z.writestr(prefix+'SHA256SUMS.txt','\n'.join(hashes)+'\n')
    with tempfile.TemporaryDirectory(prefix='q2-archive-test-') as tmp:
        with zipfile.ZipFile(temp) as z:
            assert z.testzip()is None
            assert all(k.startswith(prefix) and '..'not in Path(k).parts for k in z.namelist())
            z.extractall(tmp)
        dst=Path(tmp)/prefix
        for idx,(p,k) in enumerate(parts):assert sha(dst/k)==hashes[idx].split('  ')[0]
        for f in ['report8.py','validate8.py','doublecheck8.py','timing_report.py','verify_timing.py']:
            subprocess.run([sys.executable,'-B',f],cwd=dst,check=True)
        assert all(sha(dst/'reports'/q)==sha(REPORT/q)for q in ('RESULTS.md','metrics.json','index.html'))
        for p in REPORT.iterdir():
            if p.is_file() and p.suffix in ['.html','.json','.csv','.md']:assert sha(p)==sha(dst/'reports'/p.name),p.name
    temp.replace(archive)
    print('Verified log-only offline rebuild',len(parts),'entries',archive.name,archive.stat().st_size,sha(archive))
if __name__=='__main__':release()

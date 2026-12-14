import hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    archive=ROOT.parent/'SOMA_historical_derivative_alarm_20261202.zip'
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and 'tmp' not in p.relative_to(ROOT).parts and '__pycache__' not in p.parts and '.mpl-cache' not in p.parts and p.name!='recompute_location.json' and p.name not in ['package_receipt.json','package_manifest.json'])
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files};mp=ROOT/'reports/package_manifest.json';mp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');files.append(mp)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,str(p.relative_to(ROOT.parent)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,expected in manifest.items():assert hashlib.sha256(z.read(ROOT.name+'/'+name)).hexdigest()==expected,name
    receipt=dict(status='PASS',path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(files),crc_and_all_member_hashes_verified=True);(ROOT/'reports/package_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()

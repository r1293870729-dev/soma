"""Versioned offline panel bundle; preserves the original historical60 ZIP."""
from pathlib import Path
import zipfile,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
dest=ROOT.parent/'SOMA_derivative_panel_with_single_stage_20261203.zip';temp=dest.with_suffix('.zip.partial');hashes={}
files=[p for p in ROOT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['__pycache__','.mpl-cache','tmp']) and p.suffix not in ['.partial','.pyc'] and p.name not in ['package_receipt.json','package_manifest.json','replay45_package_receipt.json']]
with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
 for p in sorted(files):
  raw=p.read_bytes();name=ROOT.name+'/'+str(p.relative_to(ROOT));hashes[name]=hashlib.sha256(raw).hexdigest();z.writestr(name,raw)
 z.writestr('PACKAGE_MANIFEST.json',json.dumps(dict(historical_parents=60,latest_exact_replay_parents=45,cohorts_not_pooled=True,new_training=0,members=hashes),ensure_ascii=False,indent=2)+'\n')
with zipfile.ZipFile(temp) as z:
 assert z.testzip() is None
 for name,h in hashes.items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
temp.replace(dest)
receipt=dict(status='PASS',path=str(dest),bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),members=len(hashes),CRC_and_all_member_hashes_verified=True,original_historical_zip_preserved=True)
(ROOT/'reports/replay45_package_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');print(receipt)

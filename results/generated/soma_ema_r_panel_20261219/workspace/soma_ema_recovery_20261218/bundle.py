from assets import *
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
import re,subprocess
def package():
 assert read(REPORT/'results.json')['complete'] and read(REPORT/'verified.json')['terminal_digests']==180
 files=set()
 for pattern in ['*.py','*.md','*.js','base.html','protocol/*.json','protocol/bootstrap/*.md','protocol/bootstrap/*.py','protocol/bootstrap/*.json','evidence/*.csv','evidence/*.json','reports/*.csv','reports/*.json','reports/index.html','score/*/done.json','raw/*/done.json']:
  files.update(ROOT.glob(pattern))
 assert sum(p.name=='done.json'for p in files)==120
 paths={str(p.relative_to(ROOT)):p for p in files}
 top='SOMA_EMA_R_recovery'
 zipfile=ROOT/(top+'.zip')
 stage=ROOT/(top+'.zip.tmp')
 with ZipFile(stage,'w',compression=ZIP_DEFLATED,compresslevel=7)as z:
  for name in sorted(paths):z.write(paths[name],top+'/'+name)
  z.writestr(top+'/SHA256SUMS.txt',''.join(sha(paths[name])+'  '+name+'\n'for name in sorted(paths)))
 with TemporaryDirectory(dir=ROOT/'temp')as workspace:
  with ZipFile(stage)as z:
   assert z.testzip()is None
   z.extractall(workspace)
  dest=Path(workspace)/top
  for name,f in paths.items():assert sha(dest/name)==sha(f),name
  for script in ['verify','summarize','extra','verify','page']:
   subprocess.run([sys.executable,'-B',script+'.py'],cwd=dest,check=True)
  for f in REPORT.glob('*.csv'):
   assert csvread(dest/'reports'/f.name)==csvread(f),f.name
  a=read(REPORT/'results.json');b=read(dest/'reports/results.json')
  a.pop('time');b.pop('time');assert a==b
  assert read(REPORT/'extra.json')==read(dest/'reports/extra.json')
  html=(dest/'reports/index.html').read_text()
  assert "id=\"payload\"" in html and '@@SCRIPT@@' not in html and 'windowSwitch' in html
  for t in re.findall(r'href="([^"]+)"',html.split('<script')[0]):
   if t.startswith('#'):assert ('id="'+t[1:]+'"') in html
   else:assert (dest/'reports'/t).is_file()
  print('Verified offline bundle',len(files),'project files,',len(list(REPORT.glob('*.csv'))),'CSV tables. Probe records, macro results and plot vectors reproduce.')
 stage.replace(zipfile)
 print(zipfile.name,zipfile.stat().st_size,sha(zipfile))
if __name__=='__main__':package()


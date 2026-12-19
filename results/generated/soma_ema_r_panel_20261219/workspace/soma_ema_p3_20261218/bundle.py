"""Assemble a compact evidence package, check every link and re-run CSV verification in isolation."""
from pathlib import Path
import os,sys,zipfile,tempfile,subprocess,json,hashlib
from html.parser import HTMLParser
from report import main,WORK,R,load
class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.ids=[]
    def handle_starttag(self,tag,attributes):
        attrs=dict(attributes)
        if 'href'in attrs:self.links.append(attrs['href'])
        if 'id'in attrs:self.ids.append(attrs['id'])
def check(base):
    html=base/'reports/index.html'
    page=html.read_text()
    assert '@@' not in page and page.count('<table>')==page.count('</table>') and page.count('<details>')==page.count('</details>')
    parser=Links()
    parser.feed(page)
    for link in parser.links:
        if link.startswith('#'):assert link[1:]in parser.ids
        else:assert (html.parent/link).is_file(),link
    subprocess.run([sys.executable,'-B','check_results.py'],cwd=base,check=True)
if __name__=='__main__':
    main()
    p=load(R/'verified.json')
    assert p['conclusion'] and p['win'] and p['old_n']==60
    assert len(p['screen'])==24 and all(a['state']!='pending'for a in p['screen'])
    path=WORK/'SOMA_EMA_R_P3_results.zip'
    fs=sorted([WORK/'README.md',WORK/'template.html',*WORK.glob('*.py'),*(WORK/'protocol').glob('*.json'),R/'index.html',*R.glob('*.csv'),R/'verified.json'])
    with zipfile.ZipFile(path.with_suffix('.part'),'w',compression=zipfile.ZIP_DEFLATED)as pack:
        names=[]
        for x in fs:
            file=x.relative_to(WORK).as_posix()
            names.append(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+file)
            pack.write(x,'soma_ema_p3_20261218/'+file)
        pack.writestr('soma_ema_p3_20261218/SHA256SUMS.txt','\n'.join(names)+'\n')
    with tempfile.TemporaryDirectory(dir=WORK)as stage,zipfile.ZipFile(path.with_suffix('.part'))as pack:
        assert pack.testzip() is None
        pack.extractall(stage)
        check(Path(stage)/'soma_ema_p3_20261218')
    os.replace(path.with_suffix('.part'),path)
    print('OK',len(fs),'files + checksums',path,path.stat().st_size)

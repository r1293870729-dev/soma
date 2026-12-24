"""Pack the local audit, measured scores, scripts and environment-neutral settings."""
from pathlib import Path
from hashlib import sha256
import json,zipfile,subprocess,tempfile,re,sys
from html.parser import HTMLParser
home=Path(__file__).resolve().parent
target=home/'SOMA_wait50_12seeds.zip'
def sha(b):return sha256(b).hexdigest()
class Links(HTMLParser):
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:self.ids.add(attrs['id'])
        if tag=='a':self.links.append(attrs['href'])
def main():
    assert json.loads((home/'reports/progress.json').read_bytes())['complete']
    files=[x for x in home.iterdir()if x.suffix in ['.md','.json','.py']]
    files.extend(x for x in (home/'reports').iterdir() if x.is_file())
    files.extend(p for p in (home/'engine').rglob('*') if p.is_file() and p.name!='local.json' and p.suffix in ('.csv','.json','.py','.npy','.txt','.sha256') and 'runs' not in p.parts and '__pycache__' not in p.parts)
    for name in ('*/ready.json','*/trained.json','*/complete.json','*/*/steps.json','*/*/parent.json','*/*/trained.json','*/*/score.json','*/*/trial/*/record.json'):
        files.extend((home/'runs').glob(name))
    logs=[home/'logs/queue.json',*(home/'logs').glob('trial_*.log')]
    assert len(logs)==61
    tmp=target.with_suffix('.tmp')
    hashes={}
    intro='''# EMA-R 等待时间独立复核

直接打开 reports/index.html 即可查看完整离线面板。reports/STATUS.md 汇总主要发现。每一行 BA 都用百分数表示，差值单位是百分点。图像子组属于事后分析。

解压后可在本目录执行下列命令复算所有主要结果。使用 Python 3.12 标准库，无需训练或联网。在重新生成报告前，可用 shasum -a 256 -c SHA256SUMS 核对归档文件。

```bash
python3 -B verify_analysis.py --final
python3 -B report.py --rebuild
```

包内含训练及分析代码、冻结方案、各来源已锁定的样本角色、全部 120 条父轨迹的逐步观测、时钟、分支验收、探针分数和图表。验收日志仅保留数值核验及告警行。未包含图像数据、模型文件、机器路径或上一轮试验记录。不要在结果包中启动新训练。

若要从头训练，另建新的工作目录，复制根目录代码、方案、锁文件、engine，创建空的 logs、runs 和 reports。需要原本的图像缓存、Apple MPS、PyTorch 2.6 和 NumPy 2.0。新建 engine/local.json，并将 image_project 与 old_data_project 分别指向四数据集缓存工程和历史数据工程。复现时保持源数据身份映射及软件配置一致。数据和本机配置均需另行提供。
'''
    prefix=target.stem+'/'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5)as out:
        def put(k,b):
            assert k not in hashes and str(Path.home()).encode() not in b and (b'/' + b'Users/') not in b,k
            hashes[k]=sha(b);out.writestr(prefix+k,b)
        put('START_HERE.md',intro.encode())
        for f in sorted(files+logs):
            b=f.read_bytes()
            if f.suffix=='.log':
                b=('\n'.join(x if x.startswith('ridge_check ')else x.split('RuntimeWarning:')[-1].strip() for x in f.read_text().splitlines() if x.startswith('ridge_check ')or 'RuntimeWarning:'in x)+'\n').encode()
            put(f.relative_to(home).as_posix(),b)
        out.writestr(prefix+'SHA256SUMS',''.join(v+'  '+k+'\n'for k,v in hashes.items()))
    with tempfile.TemporaryDirectory(dir=home/'logs')as folder,zipfile.ZipFile(tmp)as z:
        assert z.testzip() is None
        z.extractall(folder)
        root=Path(folder)/target.stem
        for key,val in hashes.items():assert sha((root/key).read_bytes())==val,key
        page=root/'reports/index.html'
        parser=Links();parser.ids=set();parser.links=[];parser.feed(page.read_text())
        for h in parser.links:
            if h.startswith('#'):assert h[1:]in parser.ids
            else:assert (page.parent/h).is_file(),h
        for args in [['verify_analysis.py','--final'],['report.py','--rebuild']]:
            subprocess.run([sys.executable,'-B',*args],cwd=root,check=True)
        for name in ('analysis.json','primary_by_seed.csv','scope_by_seed.csv','per_task.csv','audit.txt'):
            assert sha((root/'reports'/name).read_bytes())==hashes['reports/'+name],name
        print('Full portable recomputation passed.',len(hashes),'files and',len(parser.links),'links')
    tmp.replace(target)
    print(target.name,target.stat().st_size,sha(target.read_bytes()))
if __name__=='__main__':main()

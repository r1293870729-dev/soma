"""Cross-check headline counts directly from class-level counts, independently of analyse.py."""
from pathlib import Path
import json,statistics,csv,collections
from html.parser import HTMLParser
root=Path(__file__).resolve().parent
def read(f):return list(csv.DictReader((root/f).open(encoding='utf-8-sig')))
ar=['ema_R','periodic','random']
avg=statistics.fmean
def win(values):return int(values[0]>max(values[1:])+1e-9)
def avg_over(rows):return [avg(col)for col in zip(*rows)]
class Doc(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.href=[];self.labels=[]
    def handle_starttag(self,k,pairs):
        d=dict(pairs)
        if 'id'in d:self.ids.append(d['id'])
        if k=='a':self.href.append(d['href'])
        if k=='label':self.labels.append(d['for'])
def verify():
    status=json.loads((root/'inputs/status.json').read_text())
    assert status['final'] and status['models']==status['refitted']==297
    assert status['tasks']==status['verified_tasks']==1692
    assert status['full_heads_match']==status['restricted_heads_match']==1692
    rows=read('inputs/task_scores.csv');traj=read('inputs/records.csv')
    for v in rows:
        n=list(map(int,v['counts'].split()))
        for t,k in [('full_hits','BA'),('restricted_hits','BA_orig8')]:
            c=list(map(int,v[t].split()))
            calc=avg(100*a/b for a,b in zip(c,n))
            assert len(n)==len(c)==int(v['classes']) and sum(n)==512 and abs(calc-float(v[k]))<1e-9
            v[k]=calc
    for s in ['dev','used','fresh']:
        task=collections.defaultdict(list);scores=collections.defaultdict(dict);wait=collections.defaultdict(list)
        for r in rows:
            if r['sample']!=s:continue
            task[r['dataset'],r['seed'],r['task'],r['method']].append(r['BA'])
        for r in traj:
            if r['sample']!=s:continue
            a,b=int(r['change2']),int(r['change3'])
            times=list(map(int,r['steps'].split()))
            for start,end in [(a,b),(b,3001)]:
                delay=min([t-start for t in times if start<=t<end]+[end-start])
                wait[r['dataset'],r['seed'],r['method']].append(delay/(end-start))
        single=collections.defaultdict(list)
        for d,i,t in sorted({(d,i,t)for d,i,t,a in task}):
            values=[avg(task[d,i,t,a])for a in ar]
            scores[d,i][t]=values
            single[d,t].append(values)
        per_run=[avg_over(list(v.values()))for v in scores.values()]
        per_probe=[avg_over(v)for v in single.values()]
        per_probe_seed=[u for v in single.values()for u in v]
        quick=[[-avg(wait[d,i,a]) for a in ar]for d,i in scores]
        report=read('reports/scoreboard.csv')
        for kind,ex in [('dataset_seed',per_run),('task_mean',per_probe),('task_seed',per_probe_seed)]:
            r=next(z for z in report if z['sample']==s and z['dataset']=='all'and z['measure']=='BA'and z['unit']==kind)
            assert int(r['n'])==len(ex) and int(r['first'])==sum(map(win,ex))
            for jj,c in enumerate(ar):
                assert abs(float(r[c])-avg(v[jj] for v in ex))<1e-9
                if jj:assert int(r[c+'_W'])==sum(v[0]>v[jj]+1e-9 for v in ex)
        leading=[sum(map(win,seq))for seq in [per_run,per_probe,per_probe_seed,quick]]
        print(s,leading)
        assert leading=={'dev':[9,13,32,12],'used':[14,7,85,46],'fresh':[4,2,25,10]}[s]
        assert sum(win(x)*win(y)for x,y in zip(per_run,quick))==dict(dev=9,used=13,fresh=4)[s]
    doc=Doc()
    page=(root/'reports/index.html').read_text()
    doc.feed(page)
    assert len(doc.ids)==len(set(doc.ids))
    for link in doc.href:
        if link.startswith('#'):assert link[1:]in doc.ids
        else:assert (root/'reports'/link).exists(),link
    for key in doc.labels:assert key in doc.ids and 'view-'+key in doc.ids and '#'+key+':checked~#view-'+key in page
    assert len(doc.labels)==3 and page.count('<table>')==page.count('</table>') and page.count('<details')==page.count('</details>')
    print('Verified all tables and paths')
if __name__=='__main__':verify()

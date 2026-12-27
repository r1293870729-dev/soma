"""Frozen, label-free, single-decision checks on C's logged branches; no trajectory claims."""
from audit import *
def screen(p):
    """Main G. Keep the original representation ranking. Check the J guard before nomination.
    The structural cost is charged once, at confirmation. No access to confirmation data here.
    """
    valid=[k for k,g in p.items()if g['J']['delta']+g['J']['se']>=0]
    return max(valid,key=lambda k:p[k]['repr']['delta']-p[k]['repr']['se'],default=None)
def shadow():
    li=[]
    for r in subset('C'):
        directory=root/'runs'/f"{r['source']}_{r['seed']}"/r['arch']/r['case']
        for j in jobs[1:]:
            co=r['policies']['legacy_'+j]
            da=r['policies']['revised_'+j]
            ss=json.loads((directory/(co['run']+'.json')).read_text())['events']
            dd=json.loads((directory/(da['run']+'.json')).read_text())['events']
            if ss:
                assert dd and ss[0]['request']==dd[0]['request']and ss[0]['parent']==dd[0]['parent']and ss[0]['candidates']==dd[0]['candidates']
            for i,v in enumerate(ss):
                m=v['candidates'];prev={k:u['nomination']for k,u in m.items()}
                a=v['nominees']['legacy'];b=screen(prev)
                old=v['decision']['legacy'];new=b if b and m[b]['legacy']['passes']else 'null'
                li.append(dict(dataset=r['dataset'],source=r['source'],change=r['case'],seed=r['seed'],clock=j,serial=i+1,step=v['request'],
                  nominee_C=a,nominee_G=b or'-',C=old,G=new,D_on_C=v['decision']['revised'],different=int(a!=b),C_pass=int(old!='null'),
                  G_pass=int(new!='null'),D_pass=int(v['decision']['revised']!='null'),saved=int(new!='null'and old=='null'),lost=int(new=='null'and old!='null'),
                  miss_J=int(prev[a]['J']['delta']+prev[a]['J']['se']<0)))
    return li
if __name__=='__main__':
 x=shadow();table('shadow',x)
 for j in jobs[1:]:
    for l in [1,None]:
        a=part(x,clock=j);a=part(a,serial=l)if l else a
        for d in [None,*ds]:
            z=part(a,dataset=d)if d else a
            print(j,l,d,len(z),sums(z,'different','C_pass','G_pass','D_pass','saved','lost','miss_J'))
 print('new',Counter(o['G']for o in part(x,clock='ema')))

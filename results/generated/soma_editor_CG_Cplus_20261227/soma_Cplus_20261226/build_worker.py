"""Generate the pilot driver with the frozen paired worker as the reference."""
from pathlib import Path
p=Path('reference/worker.py').read_text()
def change(a,b):
    global p
    assert a in p,a
    p=p.replace(a,b)
change("C vs G","C vs C+")
change("from cg_rule import decide","from cplus_rule import decide")
change("'G'","'Cplus'")
change("'G_ema'","'Cplus_ema'")
change("'worker.py','cg_rule.py','admission.py','diagnostic.py','protocol.md','original/proposal.json','original/shadow.py'","'worker.py','cplus_rule.py','acceptance.py','admission.py','diagnostic.py','protocol.md','reference/worker.py','plan.json'")
change("                        for op,arm in tx.arms.items():diag.persist_arm(self.tmp,op,arm)\n                        del arm\n","")
change("                    if name=='C_ema' and len(times)==1:diag.persist_arm(self.tmp,'parent',tr)\n","")
change("        forks=diag.extend(d,self.tmp,self.folder,self.fork,self.notify)","        forks=dict(status='no_extra_forks',branches={},updates=0)")
change("        fs=diag.score_forks(d,self.folder,forks,p,self.notify)","        fs=forks")
change("            gate=k.split('_')[0];warm=gate=='warm'", """            gate=k.split('_')[0];warm=gate=='warm'
            points=[sum(y['mse'] for y in v['rows'][t-1:t+499])/500 for t in d.edges]
            assert len(points)==2 and all(math.isfinite(x) for x in points)""")
change("dict(run=v['run'],requests=v['requests'],outcomes=ops","dict(run=v['run'],raw_mse=mean(points),mse_by_change=points,requests=v['requests'],outcomes=ops")
change("if __name__=='__main__':run_group(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])","""if __name__=='__main__':
    import prefix
    f,s,case,arch=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]
    assert read(ROOT/'policy_lock.json')==lock_state()
    home=key(f,s,arch);home.mkdir(parents=True,exist_ok=True)
    with (home/'prefix.lock').open('a')as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        for n in (128,600):prefix.run(f,s,arch,n)
    run_group(f,s,case,arch)""")
compile(p,'worker.py','exec')
Path('worker.py').write_text(p)

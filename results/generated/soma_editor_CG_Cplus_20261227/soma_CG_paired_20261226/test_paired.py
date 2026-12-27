"""Statistics tests use transient, in-memory cases only. They cannot write run results."""
from paired import *
import unittest
class Tally(unittest.TestCase):
    def temporary(self,f,s,c,request=True):
        vals={k:50.0 for k in SETTINGS}
        if request:
            vals.update(G_ema=51.0,G_periodic=49.0,G_random=49.5)
        return dict(source=f,dataset=SOURCE[f],seed=s,case=c,scored={k:{'primary':v}for k,v in vals.items()},
                 policies={k:dict(requests=[700]if request else [])for k in SETTINGS})
    def records(self,d,req=True):
        return [self.temporary(f,P['seeds'][0],case,req)for f in opp(d) for case in P['main']]
    def test_no_partial_vote(self):
        for d in DS:
            xs=self.records(d)
            self.assertIsNone(vote(d,P['seeds'][0],xs[:-1]))
            self.assertIsNone(vote(d,P['seeds'][0],xs+[xs[0]]))
            self.assertEqual(vote(d,P['seeds'][0],xs)['G_winner'],'ema')
    def test_ties(self):
        xs=self.records('controlled',False)
        v=vote('controlled',P['seeds'][0],xs)
        self.assertEqual((v['G_N'],v['G_winner'],v['G_all_win']),(0,'tie',0))
        self.assertEqual(wtl([v],'G','G_random')['effective'],0)
        self.assertEqual(sign(0,0),1)
    def test_conditions_have_equal_weight(self):
        xs=self.records('controlled')
        xs[0]['scored']['G_ema']['primary']=45
        self.assertEqual(vote('controlled',P['seeds'][0],xs)['G_ema'],49.5)
        self.assertEqual(vote('controlled',P['seeds'][0],xs)['G_winner'],'tie')
    def test_stronger_than_timings_but_not_noedit(self):
        xs=self.records('cifar')
        for x in xs:x['scored']['warm_G_ema']['primary']=51.01
        v=vote('cifar',P['seeds'][0],xs)
        self.assertEqual((v['G_winner'],v['G_all_win']),('ema',0))
    def test_complete_family(self):
        rows=[self.temporary(f,s,c)for f in SOURCE for s in P['seeds']for c in P['main']]
        self.assertEqual(len(rows),120)
        for x,y in ((rows[:-1],[]),(rows,['bad'])):
            info,v,t=summarize(x,y)
            self.assertTrue(all('p'not in z for z in t))
        info,v,t=summarize(rows,[])
        self.assertEqual((len(t),len(v)),(20,48))
        self.assertTrue(all(z['p']==1/4096 and z['p_holm']==20/4096 for z in t))
        x=[dict(p=p)for p in (.02,.01,.018,.8)];holm(x)
        self.assertEqual([z['p_holm']for z in x],[.018*3,.04,.018*3,.8])
    def test_real_files(self):
        rows,e,m,a=collect()
        self.assertEqual(e,[])
        for r in rows:
            for k in SETTINGS:
                s=r['scored'][k]
                self.assertAlmostEqual(s['primary'],sum(sum(u['tasks'].values())/len(u['tasks'])for u in s['samples'][:-1])/22)
                self.assertEqual(s['final'],s['samples'][-1]['mean_ba'])
if __name__=='__main__':unittest.main()

"""No training. Fixtures are in memory and never reach the panel."""
from analysis import *
import unittest
from html.parser import HTMLParser
from collections import Counter
class Test(unittest.TestCase):
    def test_complete(self):
        for d in DATA:
            s=P['seeds'][0]
            a=[dict(dataset=d,source=f,seed=s,case=k) for f in parts(d) for k in P['main']]
            self.assertFalse(complete(a[:-1],d,s))
            self.assertEqual(complete(a,d,s),a)
    def test_rank(self):
        for g in RULES:
            a={g+'_'+t:1. for t in T}
            self.assertEqual(rank(a,g),'tie')
            a[g+'_ema']+=.5e-9
            self.assertEqual(rank(a,g),'tie')
            a[g+'_ema']+=.5
            self.assertEqual(rank(a,g),'ema')
    def test_history(self):
        cost=read(DIR/'cost_summary.json')
        self.assertEqual(sum(x['n']for x in cost if x['policy']=='C_ema'and not x['first']),132)
        with (DIR/'historical_first.csv').open(encoding='utf-8-sig')as h:hist=list(csv.DictReader(h))
        self.assertEqual(len(hist),78)
        for d in DATA:
            ds=[r for r in hist if r['dataset']==d]
            h=read(DIR/'historical.json')['summary'][d]
            self.assertEqual(sum(r['Cplus']!=r['C']for r in ds),h['changed'])
            self.assertAlmostEqual(mean(float(z['change_pp'])for z in ds),h['mean_delta'])
            self.assertEqual(len(ds),h['n'])
    def test_real(self):
        rows,events,errors=load_all()
        self.assertFalse(errors)
        summary,votes,sub=summarize(rows)
        for v in votes:
            q=[z for z in rows if z['seed']==v['seed']and z['dataset']==v['dataset']]
            self.assertEqual(len(q),2*len(parts(v['dataset'])))
            for k in SETTINGS:
                vals=[mean(x['tasks'].values()) for z in q for x in z['scored'][k]['samples'][:-1]]
                self.assertAlmostEqual(v[k],mean(vals))
                self.assertAlmostEqual(v[k],mean(x[k]for x in sub if x['seed']==v['seed']and x['dataset']==v['dataset']and x['part']in CASE.values()))
            for g in RULES:
                scores=[v[g+'_'+t]for t in T]
                top=[t for t,k in zip(T,scores)if max(scores)-k<=1e-9]
                self.assertEqual(v[g+'_winner'],top[0]if len(top)==1 else 'tie')
                self.assertEqual(v[g+'_beats_four'],int(v[g+'_winner']=='ema' and v[g+'_ema']>max(v['plain'],v['warm_'+g+'_ema'])+1e-9))
        for d,z in summary.items():
            if 'tables'not in z:continue
            for g in RULES:
                s=z['tables'][g]
                self.assertEqual(sum(s['first']),z['seeds'])
                self.assertEqual(len({s['timing'][k]['n']for k in T}),1)
        self.assertEqual(sum(len(r['policies'][k]['requests'])for r in rows for k in SETTINGS[1:7]),len(events))
    def test_downloads(self):
        class Links(HTMLParser):
            def handle_starttag(self,tag,attrs):
                if tag=='a':
                    p=ROOT/dict(attrs)['href']
                    assert p.is_file(),p
        html=(ROOT/'index.html').read_text()
        self.assertNotIn('@@',html)
        Links().feed(html)
        self.assertEqual(sha(ROOT/'acceptance.py'),read(DIR/'historical.json')['rule_sha'])
if __name__=='__main__':unittest.main()

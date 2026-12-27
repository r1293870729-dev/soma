import unittest, math,random
from acceptance import assess,choose
def obs(x,j=0.0,se=0.0):return dict(repr=dict(delta=x,se=0.),J=dict(delta=j,se=se))
def evaluate(a,b,j,mse,cost=0.,blocks=None):
    return assess(obs(a),obs(b,j),cost,dict(mse=.001,blocks=blocks or [-100.,100.]*4),dict(mse=mse),20,.1)
class Rules(unittest.TestCase):
    def test_no_bonus_without_replication(self):
        for a,b in [(.5,-.005),(-.2,.5),(0.,.2),(.1,0.)]:
            x=evaluate(a,b,-.002,.001);self.assertEqual(x['budget'],0);self.assertFalse(x['Cplus'])
    def test_limits(self):
        x=evaluate(.04,.01,-.006,.001002,.002)
        self.assertAlmostEqual(x['budget'],.01);self.assertTrue(x['rescued'])
        self.assertFalse(evaluate(.04,.01,-.006,.00102,.002)['Cplus'])
        self.assertFalse(evaluate(.04,.01,-.006,.001002,.006)['Cplus'])
        self.assertFalse(evaluate(.04,.01,-.006,.001002,.002,[0.]*8)['Cplus'])
    def test_no_new_rejection(self):
        r=random.Random(0)
        for i in range(1000):
            a,b,j,cost=[r.uniform(-.3,.3) for u in range(4)]
            x=evaluate(a,b,j,.002,cost)
            self.assertEqual(x['C'],b>0 and j>=cost)
            self.assertTrue(not x['C'] or x['Cplus'])
            self.assertTrue(x['budget']<=x['se_null'])
    def test_no_runner_up(self):
        self.assertEqual(choose({'add':obs(.1),'grow':obs(.2)}),'grow')
        self.assertIsNone(choose({}))
if __name__=='__main__':unittest.main()

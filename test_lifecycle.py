import unittest,numpy as np
from auto_box_replay import Lifecycle,Opening

def op(x,full=True,edge=None):
    q=np.float32([[x-70,80],[x+70,80],[x+70,150],[x-70,150]])
    return Opening(q,.95,full,'FULL' if full else 'EDGE',(x,115),edge or (False,False,False,False),(x-70,80,x+70,150))

def add(t,frame,n=50):
    pts=[[float(x*30),float(y*30)] for y in range(5) for x in range(10)][:n]
    t.observations.append(dict(frame=frame,time=frame/10,raw=n,supported=n,points=pts,all_points=pts,radius=14))

class Tests(unittest.TestCase):
    def setUp(self):self.s=Lifecycle(5);self.shape=(240,600,3)
    def one(self,offset=0,n=50):
        s=self.s
        s.update(offset+1,[op(30,False,(True,False,False,False))],self.shape)
        for k,x in [(5,150),(9,245),(13,335)]:
            t=s.update(offset+k,[op(x)],self.shape);add(t,offset+k,n)
        s.update(offset+17,[op(490)],self.shape)
        s.update(offset+18,[op(565,False,(False,False,True,False))],self.shape)
        for f in range(offset+19,offset+24):s.update(f,[],self.shape)
    def test_two_consecutive_boxes(self):
        self.one();self.one(30,49)
        self.assertEqual([x['box_id'] for x in self.s.records],[1,2])
        self.assertEqual([x['status'] for x in self.s.records],['PASS','UNCERTAIN'])
    def test_dropout_same_id(self):
        s=self.s;s.update(1,[op(150)],self.shape)
        for f in range(2,9):s.update(f,[],self.shape)
        t=s.update(9,[op(155)],self.shape);self.assertEqual(t.id,1)
        self.assertEqual(len(s.finish(10)),1)
    def test_ambiguous_overlap(self):
        t=self.s.update(1,[op(150),op(400)],self.shape)
        for f in (1,7,13):add(t,f)
        self.assertEqual(self.s.finish(14)[0]['status'],'UNCERTAIN')
    def test_partial_no_pass(self):
        self.s.update(1,[op(30,False,(True,False,False,False))],self.shape)
        self.assertEqual(self.s.finish(2)[0]['status'],'UNCERTAIN')
    def test_duplicate_after_final(self):
        self.one()
        self.assertEqual(len(self.s.finish(40)),1)
    def test_no_detection_fault(self):
        self.s.update(1,[],self.shape)
        self.assertEqual(self.s.finish(2),[])
        self.assertTrue(self.s.faults)
    def test_stop_latches_until_new_session(self):
        self.one(n=49)
        self.assertTrue(self.s.stopped)
        self.assertIsNone(self.s.update(30,[op(150)],self.shape))
        self.assertEqual(len(self.s.finish(40)),1)
    def test_eof_without_exit_cannot_pass(self):
        t=self.s.update(1,[op(150)],self.shape)
        for f in (1,7,13):add(t,f)
        r=self.s.finish(14)[0]
        self.assertEqual(r['status'],'UNCERTAIN')
        self.assertTrue(r['stop_requested'])
    def test_mid_frame_counts_not_verdict(self):
        t=self.s.update(1,[op(150)],self.shape);add(t,1,48)
        self.assertEqual(self.s.records,[])
        t=self.s.update(8,[op(200)],self.shape);add(t,8,50)
        self.assertEqual(self.s.records,[])
if __name__=='__main__':unittest.main()

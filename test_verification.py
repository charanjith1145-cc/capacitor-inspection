import unittest
from box_replay import verify

def obs(frame,n=50,extra=False):
    points=[[float(x*30),float(y*30)] for y in range(5) for x in range(10)][:n]
    if n==51:points.append([315.,120.])
    all_points=points+([[315.,120.]] if extra else [])
    return dict(frame=frame,time=frame/10,raw=len(all_points),supported=len(points),points=points,all_points=all_points,radius=14)

class VerificationTests(unittest.TestCase):
    def test_full_repeated(self):
        self.assertEqual(verify([obs(f) for f in (1,7,13)])['status'],'PASS')
    def test_missing_one_never_passes(self):
        self.assertEqual(verify([obs(f,49) for f in (1,7,13)])['status'],'UNCERTAIN')
    def test_extra_one_never_passes(self):
        self.assertEqual(verify([obs(f,51) for f in (1,7,13)])['status'],'UNCERTAIN')
    def test_persistent_extra_conflict(self):
        self.assertEqual(verify([obs(f) for f in (1,7,13)]+[obs(19,extra=True),obs(25,extra=True)])['status'],'UNCERTAIN')
    def test_one_frame_not_enough(self):
        self.assertEqual(verify([obs(1)])['status'],'UNCERTAIN')

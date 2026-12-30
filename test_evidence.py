import unittest,math,cv2,numpy as np
from evidence import Evidence,dedup,overlap_min
def lid(x,y,r,score):
    x,y,r=int(x),int(y),int(r)
    mask=np.zeros((2*r+1,2*r+1),np.uint8);cv2.circle(mask,(r,r),r,1,-1)
    return Evidence(x,y,r,score,True,True,(x-r,y-r,x+r+1,y+r+1),mask,{})
class Tests(unittest.TestCase):
    def test_overlap_duplicate(self):
        a,b=lid(80,80,20,.99),lid(94,80,20,.90)
        self.assertEqual(len(dedup([a,b])[0]),2)
        self.assertGreaterEqual(overlap_min(a,b),.5)
        self.assertEqual(len(dedup([a,b],True)[0]),1)
    def test_adjacent_lids(self):
        a,b=lid(80,80,20,.99),lid(119,80,20,.90)
        self.assertEqual(len(dedup([a,b],True)[0]),2)
    def test_distinct_nonoverlap(self):
        a,b=lid(80,80,20,.99),lid(125,80,20,.90)
        self.assertEqual(overlap_min(a,b),0)
        self.assertEqual(len(dedup([a,b],True)[0]),2)
if __name__=='__main__':unittest.main()

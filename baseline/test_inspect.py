import unittest, os, zipfile
import numpy as np
from inspect_parts import geometry, decision, inspect, load

class Tests(unittest.TestCase):
    def test_largest_component(self):
        m=np.zeros((30,30),np.uint8);m[2:12,3:13]=7;m[25,25]=7
        cm,a,total=geometry(m,7);self.assertEqual((a,total),(100,101));self.assertFalse(cm[25,25])
    def test_hidden(self):
        self.assertEqual(geometry(np.zeros((10,10),np.uint8),7),(None,0,0))
        self.assertEqual(decision('bolt',10,2,5,{})[0],'NOT_VISIBLE')
    def test_flat_and_recessed(self):
        e={'gradient_p90':1,'texture_std':1,'contrast':0,'edge_support':0}
        self.assertEqual(decision('bolt',500,25,25,e)[0],'ABSENT')
        e.update(gradient_p90=8,texture_std=12,contrast=-4,edge_support=.8)
        self.assertEqual(decision('bolt',500,25,25,e)[0],'ABSENT')
    def test_review_and_present(self):
        e={'gradient_p90':15,'texture_std':22,'contrast':10,'edge_support':.8}
        self.assertEqual(decision('bolt',500,25,25,e)[0],'PRESENT')
        self.assertEqual(decision('bolt',500,25,25,e,.5)[0],'REVIEW')
    @unittest.skipUnless(os.environ.get('CAD_DATA_ZIP'),'Set CAD_DATA_ZIP for integration tests')
    def test_dataset(self):
        with zipfile.ZipFile(os.environ['CAD_DATA_ZIP']) as z:
            for prefix,photo,expected in [('AI_sample_CAD/','BG_00.png',set()),('AI_sample_CAD/','BG_00_TestImage.png',{10,24}),('AI_sample_CAD/TestCase2/','BG_00.png',{30,31})]:
                cad,real,m,parts=load(z,prefix,photo);rows,_,gate=inspect(cad,real,m,parts)
                self.assertTrue(gate);self.assertEqual(len(rows),32);self.assertEqual({r['id'] for r in rows if r['status']=='ABSENT'},expected)
    @unittest.skipUnless(os.environ.get('CAD_DATA_ZIP'),'Set CAD_DATA_ZIP for integration tests')
    def test_blank_image_gate(self):
        with zipfile.ZipFile(os.environ['CAD_DATA_ZIP']) as z:
            cad,real,m,parts=load(z,'AI_sample_CAD/','BG_00.png');rows,_,gate=inspect(cad,np.zeros_like(real),m,parts)
            self.assertFalse(gate);self.assertFalse(any(r['status'] in ('PRESENT','ABSENT') for r in rows))
if __name__=='__main__':unittest.main()

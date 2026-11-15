import unittest,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runtime import statistics as s
class Stats(unittest.TestCase):
 def test_cluster_micro_not_equal_groups(self):
  r=s.cluster_ci({'a':[1]*9,'b':[0]},1000);self.assertEqual(r['mean'],.9);self.assertEqual(r['clusters'],2)
 def test_pair_exact_case(self):
  rows=[{'base_case_id':'x','wall_family_id':'w','condition':'a','value':1},{'base_case_id':'x','wall_family_id':'w','condition':'b','value':0},{'base_case_id':'y','wall_family_id':'w','condition':'a','value':1}]
  p=s.paired(rows,{'a':1,'b':-1},'value',100);self.assertEqual(p['mean'],1);self.assertEqual(p['paired_cases'],1);self.assertEqual(p['missing_cases'],1)
 def test_quantile_linear(self):self.assertEqual(s.quantile([0,10],.25),2.5)

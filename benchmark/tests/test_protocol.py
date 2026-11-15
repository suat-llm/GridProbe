import unittest,sys,tempfile,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runtime import records
class Coverage(unittest.TestCase):
 def test_partial_has_no_formal_accuracy(self):
  c=records.coverage(['a','b','c'],[{'sample_id':'a','run_id':'r','model_id':'m','repeat':0}],{'a':1});self.assertEqual(c['coverage'],1/3);self.assertEqual(c['observed_accuracy'],1);self.assertIsNone(c['formal_accuracy'])
 def test_duplicate_unknown(self):
  r={'sample_id':'a','run_id':'r','model_id':'m','repeat':0}
  with self.assertRaisesRegex(ValueError,'DUPLICATE_RESPONSE'):records.coverage(['a'],[r,r])
  with self.assertRaisesRegex(ValueError,'UNKNOWN_SAMPLE_ID'):records.coverage(['b'],[r])
 def test_terminal_cannot_replace(self):
  with tempfile.TemporaryDirectory() as d:
   r={'sample_id':'a','run_id':'r','model_id':'m','repeat':0,'source':'real'};records.save_response(Path(d),['a'],r)
   with self.assertRaisesRegex(ValueError,'DUPLICATE_RESPONSE'):records.save_response(Path(d),['a'],r)
 def test_mock_cannot_read_real(self):
  with tempfile.TemporaryDirectory() as d:
   records.save_response(Path(d),['a'],dict(sample_id='a',run_id='r',model_id='m',repeat=0,source='mock'))
   with self.assertRaisesRegex(ValueError,'SOURCE_MISMATCH'):records.load_responses(Path(d),'real')
class RuntimeMissing(unittest.TestCase):
 def test_runtime_attempt_not_terminal(self):
  with self.assertRaisesRegex(ValueError,'NONTERMINAL'):
   records.coverage(['a'],[dict(sample_id='a',run_id='r',model_id='m',repeat=0,response_status='RUNTIME_TIMEOUT')])

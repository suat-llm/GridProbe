import unittest,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runtime import qwen_adapter as q
class QwenContract(unittest.TestCase):
 def test_native_boundary(self):
  dec=lambda ids:','.join(map(str,ids))
  r=q.split_thinking_output([1,151668,2,151645],dec,4);self.assertEqual(r['final_text'],'2');self.assertTrue(r['has_native_final_boundary'])
  r=q.split_thinking_output([1,2],dec,2);self.assertEqual(r['final_text'],'');self.assertEqual(r['response_status'],'TRUNCATED')
 def test_sample_seeds(self):
  self.assertEqual(q.sample_seed('formal','b',0),q.sample_seed('formal','b',0));self.assertNotEqual(q.sample_seed('compat','b',0),q.sample_seed('formal','b',0))
 def test_gpu_offload_forbidden(self):
  with self.assertRaisesRegex(RuntimeError,'GPU'):q.validate_device_map({'a':0,'b':'cpu'})
  self.assertTrue(q.validate_device_map({'a':0,'b':1}))
 def test_no_torch_import(self):self.assertNotIn('torch',sys.modules)

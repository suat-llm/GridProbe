import sys,unittest,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'shared'))
from soko_eval import as_pos,parse_answer,strip_thinking
class SourceParser(unittest.TestCase):
 # Coordinates follow the sokobench 方案 as_pos (int() coercion), as the HTML v0.6 scorers do.
 def test_float_coerces_like_source(self):self.assertEqual(as_pos([3.99,4.9]),(3,4))
 def test_bool_coerces_like_source(self):self.assertEqual(as_pos([True,False]),(1,0))
 def test_open_thinking_must_not_score(self):self.assertIsNone(parse_answer('<think>{"position":[3,4]}'))
 def test_json_brace_in_string(self):self.assertEqual(parse_answer('{"note":"}","position":[3,4]}'),{'note':'}','position':[3,4]})
 def test_strip_thinking_is_the_runtime_rule(self):
  from runtime import schemas
  for text in (None,'','<think>a','a</think>b','<think>a</think>b</think>c','plain'):
   with self.subTest(text=text):self.assertEqual(strip_thinking(text),schemas.strip_thinking(text))
  self.assertEqual(strip_thinking('<think>a {"x":1}</think> {"position":[3,4]}'),' {"position":[3,4]}')
 def test_matches_source_parse_answer(self):
  # Cases where the sokobench 方案 soko_eval.parse_answer result is the intended one.
  a={'object':'box','position':[3,4]};s=json.dumps(a)
  for text,want in (('<think>{"position":[1,1]}</think>'+s,a),('The tile is 5" wide. '+s,a),('Options [wall, floor. '+s,a),('['+s+']',a),
                    ('{"position":[1,1]} 修正：{"position":[3,4],"confidence":1}',{'position':[3,4],'confidence':1}),
                    ('{"position":[3,4], "note": {"object":"box"} oops}',{'object':'box'}),('no answer',None)):
   with self.subTest(text=text):self.assertEqual(parse_answer(text),want)
  r=parse_answer('{"position":[1,1]} 修正：{"position":[3,4],"confidence":NaN}');self.assertEqual(r['position'],[3,4])
if __name__=='__main__':unittest.main()

import hashlib,json,unittest
from runtime import schemas,statistics

class ManualCommon(unittest.TestCase):
 def test_malformed_outer_json_yields_last_parseable_inner_object_like_source(self):
  # Source soko_eval.parse_answer: when the outer {...} does not parse, the last parseable {...} inside it wins.
  text='{"note": "an unescaped answer {"object":"wall","position":[1,1]} trailing junk"}'
  self.assertEqual(schemas.last_json(text),{'object':'wall','position':[1,1]})
 def test_last_top_level_json_with_escaped_quotes(self):
  text='Narrative "{not an answer}" '+json.dumps({'note':'"} {','position':[2,3]})+' then '+json.dumps({'position':[4,5]})
  self.assertEqual(schemas.last_json(text),{'position':[4,5]})
 def test_board_is_resampling_unit(self):
  rows=[dict(board_id=b,wall_family_id='same-family',value=v) for b,v in [('a',1),('b',0)]]
  self.assertEqual(statistics.grouped(rows,'value')['ALL']['clusters'],2)
 def test_e4_start_independent_from_later_errors(self):
  rows=['#####','#@__#','#__$#','#__.#','#####']
  for traj in ([[2,2],[2,2]],[[2,2],[1,2],[2,2]]):
   r=schemas.score('E4',{'trajectory':[[2,2]]*3},{'rows':rows,'actions':'UU','h':2},dict(final=json.dumps({'trajectory':traj}),independent_final=True))
   self.assertEqual(r['start'],1);self.assertEqual(r['strict_trajectory_exact'],0)

if __name__=='__main__':unittest.main()

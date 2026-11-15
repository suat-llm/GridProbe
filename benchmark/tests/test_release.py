import tempfile,unittest
from pathlib import Path
from runtime.common import write_json,sha
from runtime.release import active_freeze,preserved_source_file

class ReleaseTests(unittest.TestCase):
 def test_active_freeze_and_pointer_hash(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);p=r/'manifests/input-freeze.json';write_json(p,{'old':True})
   self.assertEqual(active_freeze(r),p)
   new=r/'manifests/input-freeze-002.json';write_json(new,{'new':True})
   write_json(r/'manifests/active-input-freeze.json',dict(manifest='manifests/input-freeze-002.json',sha256=sha(new)))
   self.assertEqual(active_freeze(r),new)
   write_json(new,{'changed':True})
   with self.assertRaisesRegex(ValueError,'ACTIVE_FREEZE_HASH'):active_freeze(r)
 def test_old_revision_requires_recorded_unchanged_archive(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);p=r/'data/original';p.parent.mkdir();p.write_text('old');h=sha(p)
   self.assertEqual(preserved_source_file('data/original',h,r),p)
   a=r/'revisions/before/data/original';a.parent.mkdir(parents=True);a.write_text('old');p.write_text('new')
   with self.assertRaises(ValueError):preserved_source_file('data/original',h,r)
   write_json(r/'manifests/html-data-revision.json',{'previous_files':{'data/original':'revisions/before/data/original'}})
   self.assertEqual(preserved_source_file('data/original',h,r),a)
   a.write_text('damaged')
   with self.assertRaises(ValueError):preserved_source_file('data/original',h,r)

"""Local paths and small deterministic, atomic serialization helpers."""
import hashlib,json,os,sys,tempfile
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL='sokostate-v06-integrated-1'
HTML_PROTOCOL='sokostate-html-v06-1'
MAZE_PROTOCOL='sokostate-maze-v11-1'  # maze-v11 overlay: M_maze tasks M0/M12/M3/M4 (second game)
def valid_protocol(task,protocol):
 if task in MAZE_TASKS:return protocol==MAZE_PROTOCOL
 return protocol==PROTOCOL or task in ('E0','E4') and protocol==HTML_PROTOCOL
MAZE_TASKS=('M0','M12','M3','M4')
TASKS=('E0','E12','E3','E4')+MAZE_TASKS
EXPECTED=dict(E0=1125,E12=2400,E3=600,E4=960,M0=1125,M12=2400,M3=600,M4=960)
sys.path.insert(0,str(ROOT/'shared'))
def now():return datetime.now(timezone.utc).isoformat()
def read_json(p):return json.loads(Path(p).read_text())
def read_jsonl(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fingerprint(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write_bytes(p,b,immutable=False):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if immutable and p.exists():
  if p.read_bytes()!=b:raise ValueError('IMMUTABLE_CONFLICT:'+str(p))
  return
 fd,tmp=tempfile.mkstemp(prefix='.'+p.name+'.',dir=p.parent)
 try:
  with os.fdopen(fd,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
  os.replace(tmp,p)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def write_json(p,v,immutable=False):write_bytes(p,(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode(),immutable)
def write_jsonl(p,rows,immutable=False):write_bytes(p,(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for x in rows)).encode(),immutable)
def relative_file(base,name):
 p=Path(name)
 if p.is_absolute() or '..' in p.parts:raise ValueError('UNSAFE_RELATIVE_PATH')
 dest=(Path(base)/p).resolve()
 if not dest.is_relative_to(Path(base).resolve()):raise ValueError('PATH_ESCAPE')
 return dest

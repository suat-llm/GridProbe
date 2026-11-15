"""v0.6 representation adapter; second implementation is preserved legacy bitmask engine."""
from pathlib import Path
import sys,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'shared'))
from soko_engine import Level,step_type
from soko_map import validate
from runtime import vendor_geometry as geometry
from runtime import vendor_independent_checker as independent

def rows_to_state(rows):
 if validate(rows):raise ValueError(validate(rows))
 L=Level(rows)
 m={'n':L.n,'m':L.m,'walls':[list(x) for x in sorted(L.walls)],'goals':[list(x) for x in sorted(L.goals)]}
 s={'player':list(L.player),'boxes':[list(x) for x in sorted(L.boxes)]}
 if L.n==L.m:geometry.validate_state(m,s)
 return m,s

def state_to_rows(m,s):
 n=m['n'];width=m.get('m',n);w=set(map(tuple,m['walls']));g=set(map(tuple,m['goals']));b=set(map(tuple,s['boxes']));p=tuple(s['player'])
 return [''.join('#' if (r,c) in w else '+' if (r,c)==p and (r,c) in g else '@' if (r,c)==p else '*' if (r,c) in b&g else '$' if (r,c) in b else '.' if (r,c) in g else '_' for c in range(1,width+1)) for r in range(1,n+1)]

def verify_replay(rows,actions,require_solved=False):
 m,s=rows_to_state(rows)
 if m['n']!=m['m']:raise ValueError('INDEPENDENT_SQUARE_ONLY')
 if state_to_rows(m,s)!=rows:raise AssertionError('ROUNDTRIP')
 L=Level(rows);p,b=L.player,L.boxes;trace=[]
 for t,a in enumerate(actions,1):
  kind=step_type(L,p,b,a);p,b,k=L.step(p,b,a);out=independent.step(m,s,a)
  expected_reason={'walk':'WALK','wall':'WALL','push':'PUSH','box_wall':'BOX_BLOCKED_WALL','box_box':'BOX_BLOCKED_BOX'}[kind]
  if list(p)!=out['player'] or sorted(map(list,b))!=out['boxes'] or out['legal']!=(k!='blocked') or out['pushed']!=(k=='push') or out['reason']!=expected_reason:raise AssertionError(('INDEPENDENT_MISMATCH',t))
  geometry.validate_state(m,out);s=out;trace.append(dict(out,step=t,action=a,type=kind))
 if require_solved:
  independent.validate_solution(m,rows_to_state(rows)[1],actions)
 return trace

def wall_family(rows):
 return independent.family_id(rows_to_state(rows)[0])

def verify_rendering(rows):
 """Allowed masks come from the renderer's own drawing calls, isolated per stage."""
 from PIL import Image,ImageDraw,ImageChops
 from unittest.mock import patch
 from skin_maker import render_map
 results=[]
 # Rectangle, ellipse and text stages capture the area actually drawn; all image
 # deltas must lie inside that stage's mask, with all other stages unchanged.
 with tempfile.TemporaryDirectory() as directory:
  for skin in ('flat','warehouse'):
   for feature,method,extra in [('grid','rectangle',{'line':True}),('ruler','text',{'ruler':True}),('dot','ellipse',{'hotspot_cell':next((r+1,c+1) for r,row in enumerate(rows) for c,ch in enumerate(row) if ch=='@')})]:
    base=Path(directory)/'base.png';variant=Path(directory)/'variant.png'
    bm=render_map(rows,str(base),skin=skin)
    captured=[];orig=getattr(ImageDraw.ImageDraw,method)
    def wrapper(draw,*args,**kwargs):
     mask=Image.new('L',draw._image.size,0);md=ImageDraw.Draw(mask)
     kw=dict(kwargs)
     if 'fill' in kw:kw['fill']=255
     if 'outline' in kw:kw['outline']=255
     orig(md,*args,**kw);captured.append(mask)
     return orig(draw,*args,**kwargs)
    with patch.object(ImageDraw.ImageDraw,method,wrapper):vm=render_map(rows,str(variant),skin=skin,**extra)
    assert (bm['board_x0'],bm['board_y0'])==(vm['board_x0'],vm['board_y0'])
    mask=Image.new('L',(768,768),0)
    for stage in captured:
     whole=Image.new('L',(768,768),0)
     if stage.size==(768,768):whole=stage
     else:whole.paste(stage,(bm['board_x0'],bm['board_y0']))
     mask=ImageChops.lighter(mask,whole)
    difference=ImageChops.difference(Image.open(base).convert('RGB'),Image.open(variant).convert('RGB')).convert('L').point(lambda v:255 if v else 0)
    assert difference.getbbox(),(skin,feature,'NO_CHANGE')
    mask=mask.point(lambda v:255 if v else 0)
    assert ImageChops.subtract(difference,mask).getbbox() is None,(skin,feature,'OUTSIDE_MASK')
    if feature=='ruler':assert difference.crop((bm['board_x0'],bm['board_y0'],bm['board_x0']+48*len(rows[0]),bm['board_y0']+48*len(rows))).getbbox() is None
    results.append({'skin':skin,'stage':feature,'passed':True,'changed_bbox':difference.getbbox()})
 return {'passed':True,'checks':results,'dimensions':[768,768],'cell_px':48,'dot_diameter':0.30}

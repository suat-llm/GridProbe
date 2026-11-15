#!/usr/bin/env python3
"""Verify input pixels and restore private same-stem renderer ground truth."""
import sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.common import *
from PIL import Image,ImageChops,ImageDraw
from skin_maker import render_map

def main():
 result={};total=0
 with tempfile.TemporaryDirectory() as d:
  rendered=Path(d)/'render.png'
  for task in TASKS:
   pub=read_jsonl(ROOT/f'data/public/{task}.jsonl');ix={x['sample_id']:x for x in read_jsonl(ROOT/f'data/private/{task}-index.jsonl')};sheet=[]
   for q in pub:
    if not q['images']:continue
    i=ix[q['sample_id']];c=q['condition'];png=ROOT/'data/public'/q['images'][0]
    meta=render_map(i['rows'],str(rendered),skin=c['skin'],line=c['line'],ruler=c['ruler'],hotspot_cell=i.get('dot'))
    with Image.open(png) as original,Image.open(rendered) as check:
     assert ImageChops.difference(original.convert('RGB'),check.convert('RGB')).getbbox() is None, q['sample_id']
     if len(sheet)<(9 if task=='E0' else 10):
      key=(i['n'],i.get('k')) if task=='E0' else (i['n'],i.get('category',i.get('type',i.get('h'))))
      if key not in {k for k,_,_ in sheet}:sheet.append((key,q['sample_id'],original.copy()))
    if i.get('dot'):
     assert meta['hotspot']['cell']==i['dot']
     assert meta['hotspot']['category']==i['category']
    meta.update(image=png.name,input_image=q['images'][0],sample_id=q['sample_id'],image_sha256=sha(png),private_only=True)
    write_json(ROOT/'data/private/render-groundtruth'/png.with_suffix('.json').name,meta)
    total+=1
    if total%500==0:print(f'Pixels+metadata {total}/3600',flush=True)
   dest=ROOT/'review'/task;dest.mkdir(parents=True,exist_ok=True)
   canvas=Image.new('RGB',(900,330*((len(sheet)+2)//3)),'white');draw=ImageDraw.Draw(canvas)
   for j,(key,sid,im) in enumerate(sheet):
    im.thumbnail((290,290));x=(j%3)*300;y=(j//3)*330;canvas.paste(im,(x,y));draw.text((x+3,y+293),sid,fill='black')
   canvas.save(dest/'check_sheet.png')
   result[task]=dict(images=sum(bool(q['images']) for q in pub),pixel_equal=True,private_metadata=True,check_sheet=str((dest/'check_sheet.png').relative_to(ROOT)))
 write_json(ROOT/'reports/offline/render-groundtruth-verification.json',dict(status='PASS',total=total,tasks=result,model_calls=0))
 print('PASS',total)
if __name__=='__main__':main()

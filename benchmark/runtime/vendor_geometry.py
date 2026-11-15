"""Coordinate-set Sokoban geometry and explicit D4 transformations."""
import hashlib,json
A=('U','D','L','R');DELTA=((-1,0),(1,0),(0,-1),(0,1));INV={'U':'D','D':'U','L':'R','R':'L'}
def dynamic(s):return {'player':list(s['player']),'boxes':[list(p) for p in sorted(map(tuple,s['boxes']))]}
def key(s):return tuple(s['player']),tuple(sorted(map(tuple,s['boxes'])))
def size(m):return m.get('n',m.get('rows'))
def floors(m):
 n=size(m);w=set(map(tuple,m['walls']));return {(r,c) for r in range(1,n+1) for c in range(1,n+1)}-w
def step(m,s,action):
 if action not in A:raise ValueError('INVALID_ACTION')
 n=size(m);w=set(map(tuple,m['walls']));b=set(map(tuple,s['boxes']));p=tuple(s['player']);dr,dc=DELTA[A.index(action)];q=p[0]+dr,p[1]+dc
 def wall(x):return x in w or not(1<=x[0]<=n and 1<=x[1]<=n)
 legal=pushed=False
 if wall(q):reason='WALL'
 elif q not in b:p=q;legal=True;reason='WALK'
 else:
  target=q[0]+dr,q[1]+dc
  if wall(target):reason='BOX_BLOCKED_WALL'
  elif target in b:reason='BOX_BLOCKED_BOX'
  else:b.remove(q);b.add(target);p=q;legal=pushed=True;reason='PUSH'
 return dict(player=list(p),boxes=[list(x) for x in sorted(b)],legal=legal,pushed=pushed,reason=reason,solved=b==set(map(tuple,m['goals'])))
def replay(m,s,actions):
 out=[]
 for i,a in enumerate(actions,1):s=step(m,s,a);out.append(dict(s,step=i,action=a))
 return out
def validate_state(m,s):
 n=size(m)
 def coord(p):return type(p)is list and len(p)==2 and all(type(v)is int and 1<=v<=n for v in p)
 if not coord(s.get('player')) or not isinstance(s.get('boxes'),list) or any(not coord(p) for p in s['boxes']):raise ValueError('INVALID_COORDINATE')
 b=set(map(tuple,s['boxes']));w=set(map(tuple,m['walls']));g=set(map(tuple,m['goals']));p=tuple(s['player'])
 if len(b)!=len(s['boxes']) or len(b)!=len(g) or b&w or p in w|b or g&w:raise ValueError('INVALID_STATE')
 return True
def ascii_state(m,s=None):
 s=s or m;n=size(m);w=set(map(tuple,m['walls']));g=set(map(tuple,m['goals']));b=set(map(tuple,s['boxes']));p=tuple(s['player'])
 return '\n'.join(''.join('#' if (r,c) in w else '+' if (r,c)==p and (r,c) in g else '@' if (r,c)==p else '*' if (r,c) in b&g else '$' if (r,c) in b else '.' if (r,c) in g else ' ' for c in range(1,n+1)) for r in range(1,n+1))
def transform_coord(p,n,k):
 if k not in range(8):raise ValueError('D4_INDEX')
 r,c=p[0]-1,p[1]-1
 if k>=4:c=n-1-c
 for _ in range(k%4):r,c=c,n-1-r
 return [r+1,c+1]
def transform_action(a,k):
 p=transform_coord((3,3),5,k);d=DELTA[A.index(a)];q=transform_coord((3+d[0],3+d[1]),5,k)
 return A[DELTA.index((q[0]-p[0],q[1]-p[1]))]
def transform_state(s,n,k):return {'player':transform_coord(s['player'],n,k),'boxes':sorted(transform_coord(p,n,k) for p in s['boxes'])}
def transform_map(m,k):
 n=size(m);out=dict(m,walls=sorted(transform_coord(p,n,k) for p in m['walls']),goals=sorted(transform_coord(p,n,k) for p in m['goals']))
 if 'player' in m:out.update(transform_state(m,n,k))
 return out
def inverse_transform(k):return next(j for j in range(8) if all(transform_coord(transform_coord(p,5,k),5,j)==list(p) for p in ((1,2),(3,4),(5,1))))
def canonical_wall_key(m):
 n=size(m);enc=[]
 for k in range(8):
  walls={tuple(transform_coord(p,n,k)) for p in m['walls']};enc.append(str(n)+'|'+''.join('1' if (r,c) in walls else '0' for r in range(1,n+1) for c in range(1,n+1)))
 return min(enc)
def family_id(m):return hashlib.sha256(canonical_wall_key(m).encode()).hexdigest()
def canonical_state_key(m,s=None):
 s=s or m;n=size(m);variants=[]
 for k in range(8):
  t=transform_map(m,k);t.update(transform_state(s,n,k));variants.append(ascii_state(t))
 return str(n)+'|'+min(variants)

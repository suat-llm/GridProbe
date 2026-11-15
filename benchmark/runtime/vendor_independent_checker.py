"""Independent linear-cell/bitmask transition and replay; no main geometry imports."""
import hashlib
A=('U','D','L','R')
def step(m,s,a):
 n=m.get('n',m.get('rows'))
 if a not in A:raise ValueError('INVALID_ACTION')
 def number(p):return (p[0]-1)*n+p[1]-1
 def coordinate(i):return [i//n+1,i%n+1]
 def mask(ps):return sum(1<<number(p) for p in ps)
 def adjacent(i):
  r,c=divmod(i,n)
  if a=='U':r-=1
  elif a=='D':r+=1
  elif a=='L':c-=1
  else:c+=1
  return r*n+c if 0<=r<n and 0<=c<n else None
 w=mask(m['walls']);b=mask(s['boxes']);p=number(s['player']);q=adjacent(p);legal=pushed=False
 if q is None or w>>q&1:reason='WALL'
 elif not b>>q&1:p=q;legal=True;reason='WALK'
 else:
  t=adjacent(q)
  if t is None or w>>t&1:reason='BOX_BLOCKED_WALL'
  elif b>>t&1:reason='BOX_BLOCKED_BOX'
  else:b=b^(1<<q)^(1<<t);p=q;legal=pushed=True;reason='PUSH'
 return dict(player=coordinate(p),boxes=[coordinate(i) for i in range(n*n) if b>>i&1],legal=legal,pushed=pushed,reason=reason,solved=b==mask(m['goals']))
def replay(m,s,actions):
 rows=[]
 for i,a in enumerate(actions,1):s=step(m,s,a);rows.append(dict(s,step=i,action=a))
 return rows
def validate_solution(m,s,actions):
 for a in actions:
  s=step(m,s,a)
  if not s['legal']:raise ValueError('ILLEGAL_SOLUTION_ACTION')
 if sorted(s['boxes'])!=sorted(m['goals']):raise ValueError('UNSOLVED_WITNESS')
 return True
def transform_coord(p,n,k):
 r,c=p
 if k//4:c=n+1-c
 for _ in range(k%4):r,c=c,n+1-r
 return [r,c]
def transform_action(a,k):
 vectors={'U':(-1,0),'D':(1,0),'L':(0,-1),'R':(0,1)};r,c=vectors[a]
 if k//4:c=-c
 for _ in range(k%4):r,c=c,-r
 return next(x for x,v in vectors.items() if v==(r,c))
def canonical_wall_key(m):
 n=m.get('n',m.get('rows'));strings=[]
 for k in range(8):
  data=['0']*(n*n)
  for p in m['walls']:
   r,c=transform_coord(p,n,k);data[(r-1)*n+c-1]='1'
  strings.append(str(n)+'|'+''.join(data))
 return min(strings)
def family_id(m):return hashlib.sha256(canonical_wall_key(m).encode()).hexdigest()
def canonical_state_key(m,s=None):
 s=s or m;n=m.get('n',m.get('rows'));strings=[]
 for k in range(8):
  data=[' ']*(n*n)
  def index(p):
   r,c=transform_coord(p,n,k);return (r-1)*n+c-1
  for p in m['walls']:data[index(p)]='#'
  for p in m['goals']:data[index(p)]='.'
  for p in s['boxes']:
   j=index(p);data[j]='*' if data[j]=='.' else '$'
  j=index(s['player']);data[j]='+' if data[j]=='.' else '@'
  strings.append('\n'.join(''.join(data[r*n:(r+1)*n]) for r in range(n)))
 return str(n)+'|'+min(strings)
def parse_ascii(text):
 lines=text.splitlines();n=len(lines)
 if not lines or any(len(row)!=n for row in lines):raise ValueError('ASCII_SHAPE')
 out=dict(n=n,rows=n,cols=n,walls=[],goals=[],boxes=[]);players=[]
 for r,row in enumerate(lines,1):
  for c,ch in enumerate(row,1):
   if ch not in '# .$@*+':raise ValueError('ASCII_SYMBOL')
   if ch=='#':out['walls'].append([r,c])
   if ch in '.*+':out['goals'].append([r,c])
   if ch in '$*':out['boxes'].append([r,c])
   if ch in '@+':players.append([r,c])
 if len(players)!=1:raise ValueError('ASCII_PLAYER')
 out['player']=players[0];return out

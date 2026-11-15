"""Deterministic integer Edmonds-Karp; residual reverse follows each forward edge."""
from collections import deque
class Flow:
 def __init__(self): self.graph={}
 def add(self,u,v,capacity):
  self.graph.setdefault(u,[]);self.graph.setdefault(v,[])
  edge=[v,capacity,len(self.graph[v]),capacity]
  reverse=[u,0,len(self.graph[u]),0]
  self.graph[u].append(edge);self.graph[v].append(reverse)
  return edge
 def maxflow(self,source,sink):
  total=0
  while True:
   seen={source:None};queue=deque([source])
   while queue and sink not in seen:
    u=queue.popleft()
    for i,e in enumerate(self.graph[u]):
     if e[1]>0 and e[0] not in seen:seen[e[0]]=(u,i);queue.append(e[0])
   if sink not in seen:return total
   v=sink;amount=10**9
   while v!=source:
    u,i=seen[v];amount=min(amount,self.graph[u][i][1]);v=u
   v=sink
   while v!=source:
    u,i=seen[v];e=self.graph[u][i];e[1]-=amount;self.graph[v][e[2]][1]+=amount;v=u
   total+=amount

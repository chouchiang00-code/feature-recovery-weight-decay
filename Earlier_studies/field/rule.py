"""Observable stopping rules. Call after update t (t starts at 1)."""
import numpy as np

class Alarm:
    def __init__(self,n,arms,cut=.90):
        self.k=np.zeros((n,arms),np.int32)
        self.start=np.full(n,-1,np.int32)
        self.idx=np.arange(n)
        self.cut=cut
    def add(self,t,greedy):
        if t>9000: return
        self.k[self.idx,greedy]+=1
        if t%256==0:
            self.start[(self.start<0)&(self.k.max(1)>=256*self.cut)]=t
            self.k.fill(0)

class ErrorAlarm:
    def __init__(self,n):
        self.start=np.full(n,-1,np.int32)
        self.total=np.zeros(n)
        self.n=np.zeros(n,np.int32)
        self.ref=np.zeros(n)
    def add(self,t,take,residual):
        if t>14000: return
        self.total[take]+=np.square(residual[take])
        self.n+=take
        init=take&(self.n==16)
        self.ref[init]=self.total[init]/16
        check=take&(self.n>16)&(self.n%8==0)
        self.start[check&(self.start<0)&(self.total>32*self.ref)]=t
        self.total[init|check]=0

def rates(arm,t,start):
    """t counts completed updates. Returns epsilon (not epsilon/2) and lambda."""
    active=(start>=0)&(t>=start)
    pulse=active&(t<start+3000)
    eps=.0125
    decay=.01
    if arm in ('monitor','swapped','monitor80','monitor98','error','both'):
        eps=np.where(pulse,.20,.0125)
    elif arm=='early' and t<3000: eps=.20
    elif arm=='late' and 9000<=t<12000: eps=.20
    elif arm=='uniform' and t<12000: eps=.0125+(.2-.0125)/4
    if arm in ('release','both','error_release'): decay=np.where(active,.001,.01)
    elif arm=='pause': decay=np.where(pulse,0.,.01)
    elif arm=='lower': decay=.001
    elif arm=='off': decay=0.
    return eps,decay

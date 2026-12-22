"""Conservative slingshot estimate, plus a separate observed crowd trend."""
from collections import deque
import statistics

# Same single-target damage and reload assumptions as CarbonShopBrain.
SPECS=((10.,1.22),(13.,1.17),(16.,1.13),(20.,1.10))

def single_target(tiers,stats):
    """Rate if all shots connect. No extra bounce hits credited to this target."""
    if not tiers or len(tiers)!=4 or sum(tiers)!=6 or min(tiers)<0:
        return None
    power=max(.25,1.+.01*stats.get('伤害',0))
    haste=max(.35,1.+.01*stats.get('攻击速度',0))
    critical=1.+min(1.,max(.0,.01*stats.get('暴击率',0)))
    bonus=.8*stats.get('远程伤害',0)
    return sum(count*max(1.,(base+bonus)*power)*critical*haste/reload
               for count,(base,reload) in zip(tiers,SPECS))

class Pressure:
    """Track visible enemies, never infer that a disappearance proves a kill."""
    def __init__(self):
        self.counts=deque(maxlen=14)
        self.rising=False
    def update(self,t,n):
        if self.counts and (t<self.counts[-1][0] or t-self.counts[-1][0]>.35):
            self.counts.clear()
            self.rising=False
        if self.counts and t-self.counts[-1][0]<.095:
            return self.rising
        self.counts.append((t,n))
        if len(self.counts)>=10:
            old=statistics.median(k for _,k in list(self.counts)[:4])
            new=statistics.median(k for _,k in list(self.counts)[-4:])
            self.rising=new>=10 and new-old>=4
        return self.rising

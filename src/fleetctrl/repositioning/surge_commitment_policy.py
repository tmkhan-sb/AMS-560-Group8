"""Detect contiguous forecast-rate spikes and budget committed staging inventory."""
import math
import numpy as np


def forecast_intervals(now,horizon=5400,bin_seconds=900):
    end=now+horizon;intervals=[];t=now
    while t<end:
        nxt=min(end,(int(t)//bin_seconds+1)*bin_seconds)
        intervals.append((t,nxt));t=nxt
    return intervals


def detect_surges(zones,intervals,counts,ratio=4.0,min_excess=100,rate_floor_per_min=.1):
    counts=np.asarray(counts,float);dur=np.array([b-a for a,b in intervals],float)
    if counts.shape!=(len(intervals),len(zones)) or (dur<=0).any() or (counts<0).any() or not np.isfinite(counts).all():raise ValueError('Invalid forecast')
    rates=counts/dur[:,None];events=[]
    for j,z in enumerate(zones):
        background=max(float(np.median(rates[:,j])),rate_floor_per_min/60)
        high=rates[:,j]>=ratio*background
        k=0
        while k<len(intervals):
            if not high[k]:k+=1;continue
            begin=k
            while k<len(intervals) and high[k]:k+=1
            excess=float(sum(counts[b,j]-background*dur[b] for b in range(begin,k)))
            if excess>=min_excess:
                events.append(dict(zone_id=z,start=intervals[begin][0],end=intervals[k-1][1],excess=excess,background_rate=background))
                break # nearest qualifying episode per zone; re-detect later episodes online
    return events


def stage_targets(events,fleet_size,coverage=.85,max_share=.90,safety=15):
    desired={e['zone_id']:max(0,math.ceil(coverage*e['excess']+e['background_rate']*(e['end']-e['start'])+safety)) for e in events}
    budget=math.floor(fleet_size*max_share)
    if sum(desired.values())<=budget:return desired
    total=sum(desired.values());shares={z:v*budget/total for z,v in desired.items()};target={z:math.floor(v) for z,v in shares.items()}
    for z in sorted(shares,key=lambda z:(-(shares[z]-target[z]),z))[:budget-sum(target.values())]:target[z]+=1
    return target

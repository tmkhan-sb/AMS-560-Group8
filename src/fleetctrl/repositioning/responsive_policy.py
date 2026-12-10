"""Fleet-budgeted peak targets and shortage-first, partial repositioning.

Forecast rows are disjoint future bins. Targets approximate concurrent vehicle
needs using a configurable service-cycle duration, then share a finite fleet.
No event metadata or future realized vehicle positions enter this policy.
"""
import math
import numpy as np
from src.fleetctrl.repositioning.greedy_policy import ZoneMove


def allocate_targets(zones, bins, budget, bin_seconds=900, service_seconds=900):
    demand=np.asarray(bins,dtype=float)
    if demand.ndim!=2 or demand.shape[1]!=len(zones) or not np.isfinite(demand).all() or (demand<0).any():
        raise ValueError('Expected nonnegative finite forecast bins by zone')
    if budget<0 or int(budget)!=budget or bin_seconds<=0 or service_seconds<=0:
        raise ValueError('Invalid fleet budget or timing')
    raw=demand.max(axis=0)*service_seconds/bin_seconds
    # Under light demand do not distribute unused fleet merely to fill a budget.
    total=min(int(budget),int(math.ceil(raw.sum())))
    if raw.sum()==0:return np.zeros(len(zones),int),np.zeros(len(zones),int)
    shares=raw*(total/raw.sum());targets=np.floor(shares).astype(int)
    for i in sorted(range(len(zones)),key=lambda i:(-(shares[i]-targets[i]),zones[i]))[:total-int(targets.sum())]:targets[i]+=1
    return targets,demand.argmax(axis=0)


def decide(zones, travel_times, idle, supply_short, supply_horizon, bins,
           bin_seconds=900, service_seconds=900, reserve_fraction=.5,
           max_travel_time=3600, wait_allowance=480, deadband=1):
    if not 0<=reserve_fraction<=1 or max_travel_time<=0 or wait_allowance<0 or deadband<0:
        raise ValueError('Invalid reserve or movement parameters')
    demand=np.asarray(bins,float);tt=np.asarray(travel_times,float)
    if tt.shape!=(len(zones),len(zones)):raise ValueError('Invalid travel matrix')
    for z in zones:
        if idle[z]<0 or int(idle[z])!=idle[z] or supply_short[z]<idle[z] or supply_horizon[z]<supply_short[z]:
            raise ValueError('Inconsistent idle and projected supply')
    target,peak=allocate_targets(zones,demand,sum(supply_horizon.values()),bin_seconds,service_seconds)
    reserve=np.ceil(reserve_fraction*demand[0]*service_seconds/bin_seconds).astype(int)
    surplus={z:min(idle[z],max(0,supply_short[z]-int(reserve[i])),max(0,supply_horizon[z]-int(target[i]))) for i,z in enumerate(zones)}
    shortage={z:max(0,int(target[i])-supply_horizon[z]) for i,z in enumerate(zones)}
    initial_surplus=surplus.copy();initial_shortage=shortage.copy();flows={}
    # Each iteration serves the largest currently actionable shortage. Re-evaluate
    # after each vehicle so a single large destination cannot overfill its target.
    while True:
        choice=None
        for j,d in sorted(enumerate(zones),key=lambda v:(-shortage[v[1]],v[1])):
            if shortage[d]<=deadband:continue
            deadline=min(max_travel_time,int(peak[j])*bin_seconds+wait_allowance)
            candidates=[(tt[i,j],o) for i,o in enumerate(zones) if o!=d and surplus[o]>0 and math.isfinite(tt[i,j]) and 0<=tt[i,j]<=deadline]
            if candidates:
                _,o=min(candidates);choice=(o,d);break
        if choice is None:break
        o,d=choice;flows[choice]=flows.get(choice,0)+1;surplus[o]-=1;shortage[d]-=1
    moves=[ZoneMove(o,d,n) for (o,d),n in flows.items()]
    diagnostics=[dict(zone_id=z,target=int(target[i]),reserve=int(reserve[i]),peak_bin=int(peak[i]),initial_surplus=int(initial_surplus[z]),initial_shortage=int(initial_shortage[z]),remaining_shortage=int(shortage[z])) for i,z in enumerate(zones)]
    return moves,diagnostics

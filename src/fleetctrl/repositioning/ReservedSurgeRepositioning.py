"""General forecast-detected surge staging with native locked timed plan stops.

Future end-locked staging allows compatible work before its deadline.
No venue IDs, event times, injected request IDs or future baseline outcomes are
provided. Already accepted passenger stops are retained before the commitment.
"""
import math,cProfile
from pathlib import Path
from src.fleetctrl.repositioning.ResponsiveZoneRepositioning import ResponsiveZoneRepositioning
from src.fleetctrl.repositioning.surge_commitment_policy import forecast_intervals,detect_surges,stage_targets
from src.fleetctrl.planning.VehiclePlan import RoutingTargetPlanStop
from src.misc.globals import G_PLANSTOP_STATES

INPUT_PARAMETERS_ReservedSurgeRepositioning={'doc':__doc__,'inherit':'RepositioningBase','input_parameters_mandatory':[],
 'input_parameters_optional':['op_surge_lookahead','op_surge_ratio','op_surge_min_excess','op_surge_coverage','op_surge_max_fleet_share','op_surge_safety','op_surge_arrival_buffer','op_surge_profile_start','op_surge_profile_end'],
 'mandatory_modules':['op_fc_type'],'optional_modules':[]}

class ReservedSurgeRepositioning(ResponsiveZoneRepositioning):
    def __init__(self,fleetctrl,operator_attributes,dir_names,solver=None):
        super().__init__(fleetctrl,operator_attributes,dir_names,solver)
        self.lookahead=int(operator_attributes.get('op_surge_lookahead',5400));self.ratio=float(operator_attributes.get('op_surge_ratio',4));self.min_excess=float(operator_attributes.get('op_surge_min_excess',100));self.coverage=float(operator_attributes.get('op_surge_coverage',.85));self.max_share=float(operator_attributes.get('op_surge_max_fleet_share',.9));self.safety=int(operator_attributes.get('op_surge_safety',15));self.arrival_buffer=int(operator_attributes.get('op_surge_arrival_buffer',120))
        if self.lookahead<=0 or self.ratio<=1 or self.min_excess<=0 or not 0<self.coverage<=1 or not 0<self.max_share<=1 or self.safety<0:raise ValueError('Invalid staging parameters')
        self.active={};self.committed={}
        self.stage_file=Path(self.output_dir)/f'4-{fleetctrl.op_id}_surge_commitments.csv'
        self.detect_file=Path(self.output_dir)/f'4-{fleetctrl.op_id}_surge_detection.csv'
        self.profile_start=operator_attributes.get('op_surge_profile_start');self.profile_end=operator_attributes.get('op_surge_profile_end');self.profiler=None;self.profile_done=False

    def _profile_tick(self,t):
        if self.profile_start is not None and self.profiler is None and not self.profile_done and t>=self.profile_start:
            self.profiler=cProfile.Profile();self.profiler.enable()
        if self.profiler is not None and self.profile_end is not None and t>=self.profile_end:
            self.profiler.disable();self.profiler.dump_stats(str(Path(self.output_dir)/'surge_hot_window.pstats'));self.profiler=None;self.profile_done=True

    def _has_commitment(self,vid,record):
        return any(s.get_state()==G_PLANSTOP_STATES.REPO_TARGET and (s.is_locked() or s.is_locked_end()) and s.get_pos()[0]==self.centroids[record['zone_id']] and s.direct_earliest_start_time==record['start'] for s in self.fleetctrl.veh_plans[vid].list_plan_stops)

    def determine_and_create_repositioning_plans(self,sim_time,lock=None):
        self._profile_tick(sim_time);self.zone_system.time_trigger(sim_time);self.sim_time=sim_time
        intervals=forecast_intervals(sim_time,self.lookahead,self.bin_seconds)
        counts=[]
        for a,b in intervals:
            f=self.zone_system.get_trip_departure_forecasts(a,b);counts.append([f.get(z,0) for z in self.zone_ids])
        detected=detect_surges(self.zone_ids,intervals,counts,self.ratio,self.min_excess)
        for z in list(self.active):
            if self.active[z]['end']<=sim_time:del self.active[z]
        for e in detected:
            old=self.active.get(e['zone_id'])
            if old is None:self.active[e['zone_id']]=e.copy()
            elif e['start']<=old['end']:
                old['end']=max(old['end'],e['end']);old['excess']=e['excess'];old['background_rate']=e['background_rate']
        for vid,record in list(self.committed.items()):
            if not self._has_commitment(vid,record):del self.committed[vid]
        if not self.active:return super().determine_and_create_repositioning_plans(sim_time,lock)
        for e in self.active.values():
            j=self.zone_ids.index(e['zone_id']);begin=max(sim_time,e['start']);volume=0.0
            for k,(a,b) in enumerate(intervals):
                overlap=max(0,min(b,e['end'])-max(a,begin))
                volume+=counts[k][j]*overlap/(b-a)
            e['excess']=max(0,volume-e['background_rate']*max(0,e['end']-begin))
        events=list(self.active.values());budget_events=[dict(e,start=max(sim_time,e['start'])) for e in events];targets=stage_targets(budget_events,len(self.fleetctrl.sim_vehicles),self.coverage,self.max_share,self.safety)
        records=[];changed=[]
        for e in sorted(events,key=lambda e:(e['start'],-e['excess'],e['zone_id'])):
            z=e['zone_id'];target=targets[z];present=sum(r['zone_id']==z for r in self.committed.values())
            # Idle vehicles at the venue after release are already service inventory.
            if sim_time>=e['start']:
                present+=sum(not self.fleetctrl.veh_plans[v.vid].list_plan_stops and not v.pax and self.zone_system.get_zone_from_pos(v.pos)==z for v in self.fleetctrl.sim_vehicles)
            needed=max(0,target-present);candidates=[];position=(self.centroids[z],None,None)
            deadline=e['start']-self.arrival_buffer if sim_time<e['start'] else min(e['end'],sim_time+self.wait_allowance)
            for vehicle in self.fleetctrl.sim_vehicles:
                if vehicle.vid in self.committed:continue
                current=self.fleetctrl.veh_plans[vehicle.vid]
                if any(s.is_locked_end() for s in current.list_plan_stops):continue
                base=self.prepare_booking_plan(vehicle,current,sim_time).copy()
                if not base.update_tt_and_check_plan(vehicle,sim_time,self.routing_engine):continue
                if base.list_plan_stops:
                    stop=base.list_plan_stops[-1];a,b=stop.get_planned_arrival_and_departure_time();available=b if b is not None else a;origin=stop.get_pos()
                else:available=sim_time;origin=vehicle.pos
                if available is None:continue
                _,tt,distance=self.routing_engine.return_travel_costs_1to1(origin,position)
                if not math.isfinite(tt) or tt<0 or tt>self.max_travel or available+tt>deadline:continue
                candidates.append((available+tt,tt,vehicle.vid,distance,base,vehicle))
            assigned=0
            for arrival,tt,vid,distance,base,vehicle in sorted(candidates,key=lambda c:c[:3]):
                if assigned>=needed or len(self.committed)>=math.floor(self.max_share*len(self.fleetctrl.sim_vehicles)):break
                before=list(base.get_involved_request_ids())
                ps=RoutingTargetPlanStop(position,earliest_start_time=e['start'],latest_start_time=e['start']+self.arrival_buffer,duration=0,locked=False,locked_end=True)
                base.list_plan_stops.append(ps)
                if not base.update_tt_and_check_plan(vehicle,sim_time,self.routing_engine):continue
                assert set(before)<=set(base.get_involved_request_ids())
                self.fleetctrl.assign_vehicle_plan(vehicle,base,sim_time)
                self.committed[vid]=dict(zone_id=z,start=e['start']);changed.append(vid);assigned+=1
                records.append(dict(sim_time=sim_time,vehicle_id=vid,zone_id=z,destination_node=self.centroids[z],release_time=e['start'],episode_end=e['end'],estimated_unheld_arrival=arrival,travel_time=tt,had_passenger_plan=bool(before),accepted_request_ids=';'.join(map(str,before))))
            self._append(self.detect_file,[dict(sim_time=sim_time,zone_id=z,start=e['start'],end=e['end'],excess=e['excess'],background_rate=e['background_rate'],target=target,already_committed_or_idle=present,new_commitments=sum(r['zone_id']==z for r in records))],['sim_time','zone_id','start','end','excess','background_rate','target','already_committed_or_idle','new_commitments'])
        self._append(self.stage_file,records,['sim_time','vehicle_id','zone_id','destination_node','release_time','episode_end','estimated_unheld_arrival','travel_time','had_passenger_plan','accepted_request_ids'])
        return changed

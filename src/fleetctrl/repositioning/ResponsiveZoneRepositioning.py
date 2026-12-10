"""Short reserve, budgeted future-peak targets and largest-shortage-first moves."""
import math
from pathlib import Path
from src.fleetctrl.repositioning.GreedyZoneRepositioning import GreedyZoneRepositioning
from src.fleetctrl.repositioning.responsive_policy import decide
from src.fleetctrl.planning.VehiclePlan import VehiclePlan, RoutingTargetPlanStop
from src.misc.globals import G_PLANSTOP_STATES

INPUT_PARAMETERS_ResponsiveZoneRepositioning={
 'doc':__doc__,'inherit':'RepositioningBase','input_parameters_mandatory':[],
 'input_parameters_optional':['op_responsive_bin_seconds','op_responsive_service_seconds','op_responsive_reserve_fraction','op_responsive_max_travel_seconds','op_responsive_deadband'],
 'mandatory_modules':['op_fc_type'],'optional_modules':[]}

class ResponsiveZoneRepositioning(GreedyZoneRepositioning):
    def __init__(self,fleetctrl,operator_attributes,dir_names,solver=None):
        super().__init__(fleetctrl,operator_attributes,dir_names,solver)
        self.bin_seconds=int(operator_attributes.get('op_responsive_bin_seconds',900))
        self.service_seconds=float(operator_attributes.get('op_responsive_service_seconds',900))
        self.reserve_fraction=float(operator_attributes.get('op_responsive_reserve_fraction',.5))
        self.max_travel=float(operator_attributes.get('op_responsive_max_travel_seconds',3600))
        self.deadband=int(operator_attributes.get('op_responsive_deadband',1))
        if self.bin_seconds<=0 or self.list_horizons[1]%self.bin_seconds or self.service_seconds<=0 or not math.isfinite(self.service_seconds) or not 0<=self.reserve_fraction<=1 or self.max_travel<=0 or self.deadband<0:
            raise ValueError('Invalid responsive policy parameters')
        self.wait_allowance=float(operator_attributes.get('op_max_wait_time',480))
        self.moves_file=Path(self.output_dir)/f'4-{fleetctrl.op_id}_responsive_moves.csv'
        self.decisions_file=Path(self.output_dir)/f'4-{fleetctrl.op_id}_responsive_decisions.csv'
        self.zones_file=Path(self.output_dir)/f'4-{fleetctrl.op_id}_responsive_zones.csv'

    def determine_and_create_repositioning_plans(self,sim_time,lock=None):
        self.zone_system.time_trigger(sim_time);self.sim_time=sim_time
        lock=self.lock_repo_assignments if lock is None else lock
        horizon=self.list_horizons[1];end=sim_time+horizon
        bins=[]
        for t in range(sim_time,end,self.bin_seconds):
            forecast=self.zone_system.get_trip_departure_forecasts(t,t+self.bin_seconds)
            bins.append([forecast.get(z,0)*self.weight for z in self.zone_ids])
        idle={z:[] for z in self.zone_ids};short={z:0 for z in self.zone_ids};supply={z:0 for z in self.zone_ids}
        for vehicle in self.fleetctrl.sim_vehicles:
            plan=self.fleetctrl.veh_plans[vehicle.vid]
            if not plan.list_plan_stops:
                z=self.zone_system.get_zone_from_pos(vehicle.pos)
                if z in idle and not vehicle.pax:idle[z].append(vehicle);short[z]+=1;supply[z]+=1
            else:
                stop=plan.list_plan_stops[-1];z=self.zone_system.get_zone_from_pos(stop.get_pos());arrival,departure=stop.get_planned_arrival_and_departure_time();available=departure if departure is not None else arrival
                if z in supply and available is not None and sim_time<=available<end:
                    supply[z]+=1
                    if available<sim_time+self.bin_seconds:short[z]+=1
        positions={z:(self.centroids[z],None,None) for z in self.zone_ids}
        matrix=[[self.routing_engine.return_travel_costs_1to1(positions[o],positions[d])[1] for d in self.zone_ids] for o in self.zone_ids]
        moves,diagnostics=decide(self.zone_ids,matrix,{z:len(v) for z,v in idle.items()},short,supply,bins,self.bin_seconds,self.service_seconds,self.reserve_fraction,self.max_travel,self.wait_allowance,self.deadband)
        deadlines={r['zone_id']:min(self.max_travel,r['peak_bin']*self.bin_seconds+self.wait_allowance) for r in diagnostics}
        records=[];changed=[]
        for move in moves:
            candidates=[]
            for vehicle in idle[move.origin_zone]:
                _,tt,distance=self.routing_engine.return_travel_costs_1to1(vehicle.pos,positions[move.destination_zone])
                if math.isfinite(tt) and 0<=tt<=deadlines[move.destination_zone]:candidates.append((tt,vehicle.vid,distance,vehicle))
            count=0
            for tt,vid,distance,vehicle in sorted(candidates):
                if count>=move.count:break
                if self.fleetctrl.veh_plans[vid].list_plan_stops or vehicle.pax:continue
                stop=RoutingTargetPlanStop(positions[move.destination_zone],locked=lock,planstop_state=G_PLANSTOP_STATES.REPO_TARGET)
                plan=VehiclePlan(vehicle,sim_time,self.routing_engine,[stop])
                if not plan.is_feasible():continue
                self.fleetctrl.assign_vehicle_plan(vehicle,plan,sim_time)
                if lock:self.fleetctrl.lock_current_vehicle_plan(vid)
                idle[move.origin_zone].remove(vehicle);changed.append(vid);count+=1
                records.append(dict(sim_time=sim_time,vehicle_id=vid,origin_zone=move.origin_zone,destination_zone=move.destination_zone,destination_node=self.centroids[move.destination_zone],travel_time=tt,distance=distance,locked=lock,arrival_deadline=sim_time+deadlines[move.destination_zone]))
        self._append(self.moves_file,records,['sim_time','vehicle_id','origin_zone','destination_zone','destination_node','travel_time','distance','locked','arrival_deadline'])
        self._append(self.zones_file,[dict(sim_time=sim_time,idle=len(idle[r['zone_id']])+sum(x['origin_zone']==r['zone_id'] for x in records),supply_short=short[r['zone_id']],supply_horizon=supply[r['zone_id']],**r) for r in diagnostics],['sim_time','idle','supply_short','supply_horizon','zone_id','target','reserve','peak_bin','initial_surplus','initial_shortage','remaining_shortage'])
        self._append(self.decisions_file,[dict(sim_time=sim_time,horizon_end=end,forecast_requests=sum(map(sum,bins)),available_supply=sum(supply.values()),target_total=sum(r['target'] for r in diagnostics),planned_moves=sum(m.count for m in moves),assigned_moves=len(changed),remaining_shortage=sum(r['remaining_shortage'] for r in diagnostics))],['sim_time','horizon_end','forecast_requests','available_supply','target_total','planned_moves','assigned_moves','remaining_shortage'])
        return changed

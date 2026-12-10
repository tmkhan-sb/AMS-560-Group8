# -------------------------------------------------------------------------------------------------------------------- #
# standard distribution imports
# -----------------------------
import logging
import os
from copy import deepcopy
from abc import abstractmethod, ABCMeta
import typing as tp

# additional module imports (> requirements)
# ------------------------------------------
import numpy as np
import pandas as pd
pd.options.mode.chained_assignment = None  # TODO # disables warning when overwriting Dataframes

# src imports
# -----------
from src.misc.functions import PiecewiseContinuousLinearFunction
from src.routing.road.NetworkBase import return_position_str
if tp.TYPE_CHECKING:
    from src.routing.road.NetworkBasic import NetworkBasic

# -------------------------------------------------------------------------------------------------------------------- #
# global variables
# ----------------
from src.misc.globals import *


LOG = logging.getLogger(__name__)

# -------------------------------------------------------------------------------------------------------------------- #


def offer_str(rq_offer):
    """ this function converts the offer_dict of travelers to a string for debugging """
    return ", ".join(["{}:{}".format(k, str(v)) for k, v in rq_offer.items()])


# -------------------------------------------------------------------------------------------------------------------- #
# Traveler Model Classes
# ----------------------
INPUT_PARAMETERS_RequestBase = {
    "doc" : "this is the base simulation class used for all traveler classes within FleetPy",
    "inherit" : None,
    "input_parameters_mandatory": [],
    "input_parameters_optional": [
        G_AR_MIN_WT
    ],
    "mandatory_modules": [], 
    "optional_modules": []
}

class RequestBase(metaclass=ABCMeta):
    """Base class for customer requests."""
    type = "RequestBase"

    def __init__(self, rq_row, routing_engine: 'NetworkBasic', simulation_time_step, scenario_parameters):
        # input
        self.rid = int(rq_row.get(G_RQ_ID, rq_row.name))  # request id is index of dataframe
        self.subtrip_id: int = None
        self.sub_rid_struct = None
        self.is_parcel = False  # requests are usually persons
        self.rq_time = rq_row[G_RQ_TIME] - rq_row[G_RQ_TIME] % simulation_time_step
        self.latest_decision_time = rq_row[G_RQ_LDT]
        self.earliest_start_time = self.rq_time
        if rq_row.get(G_RQ_EPT):
            self.earliest_start_time = rq_row[G_RQ_EPT] - rq_row[G_RQ_EPT] % simulation_time_step
        elif scenario_parameters.get(G_AR_MIN_WT):  # TODO RPP : auslagern in ParcelBase + definieren neuer global variable (parcel_min_wait_time)
            self.earliest_start_time = self.rq_time + scenario_parameters.get(G_AR_MIN_WT)
        self.latest_start_time = None
        self.max_trip_time = None
        self.nr_pax = rq_row.get(G_RQ_PAX, 1)   # TODO RPP: neue attribute für größe/menge/gewicht
        #
        self.o_pos = routing_engine.return_position_from_str(rq_row[G_RQ_ORIGIN])
        self.d_pos = routing_engine.return_position_from_str(rq_row[G_RQ_DESTINATION])
        # store miscellaneous custom values from demand file
        for param, value in rq_row.drop([G_RQ_TIME, G_RQ_ID, G_RQ_ORIGIN, G_RQ_DESTINATION]).items():
            setattr(self, str(param), value)
        # offer: operator_id > offer class entity
        self.offer = {}
        # decision/output
        self.leave_system_time = None
        self.chosen_operator_id = None
        self.service_opid = None
        self.service_vid = None
        self.pu_time = None
        self.pu_pos = None
        self.t_access = None
        self.do_time = None
        self.do_pos = None
        self.t_egress = None
        self.fare = None
        # direct_route_infos
        self.direct_route_travel_time = None
        self.direct_route_travel_distance = None
        # 
        self.modal_state = RQ_MODAL_STATE.MONOMODAL # mono-modal trip by default 

    def get_rid(self):
        return self.rid

    def get_rid_struct(self):
        if self.sub_rid_struct is None:
            return self.rid
        else:
            return self.sub_rid_struct

    def get_origin_pos(self):
        return self.o_pos

    def get_destination_pos(self):
        return self.d_pos

    def get_origin_node(self):
        return self.get_origin_pos()[0]

    def get_destination_node(self):
        return self.get_destination_pos()[0]
    
    def get_modal_state(self) -> RQ_MODAL_STATE:
        return self.modal_state

    def return_offer(self, op_id):
        return self.offer.get(op_id)

    def get_chosen_operator(self):
        return self.chosen_operator_id

    def record_data(self):
        record_dict = {}
        # input
        if self.sub_rid_struct is not None:
            rid_str = f"{self.sub_rid_struct}"
        else:
            rid_str = f"{self.rid}"
        record_dict[G_RQ_ID] = rid_str
        record_dict[G_RQ_TYPE] = self.type
        record_dict[G_RQ_PAX] = self.nr_pax
        record_dict[G_RQ_TIME] = self.rq_time
        record_dict[G_RQ_EPT] = self.earliest_start_time
        # position output
        record_dict[G_RQ_ORIGIN] = return_position_str(self.o_pos)
        record_dict[G_RQ_DESTINATION] = return_position_str(self.d_pos)
        if self.pu_pos is None or self.pu_pos == self.o_pos:
            record_dict[G_RQ_PUL] = ""
        else:
            record_dict[G_RQ_PUL] = return_position_str(self.pu_pos)
        if self.do_pos is None or self.do_pos == self.d_pos:
            record_dict[G_RQ_DOL] = ""
        else:
            record_dict[G_RQ_DOL] = return_position_str(self.do_pos)
        if self.t_access is None:
            record_dict[G_RQ_ACCESS] = ""
        else:
            record_dict[G_RQ_ACCESS] = self.t_access
        if self.t_egress is None:
            record_dict[G_RQ_EGRESS] = ""
        else:
            record_dict[G_RQ_EGRESS] = self.t_egress
        if self.direct_route_travel_time is not None:
            record_dict[G_RQ_DRT] = self.direct_route_travel_time
        if self.direct_route_travel_distance is not None:
            record_dict[G_RQ_DRD] = self.direct_route_travel_distance
        # offers
        all_offer_info = []
        for op_id, operator_offer in self.offer.items():
            all_offer_info.append(f"{op_id}:" + operator_offer.to_output_str())
        record_dict[G_RQ_OFFERS] = "|".join(all_offer_info)
        # decision-dependent
        record_dict[G_RQ_LEAVE_TIME] = self.leave_system_time  # TODO # when only adding stuff conditionally there will
        record_dict[G_RQ_CHOSEN_OP_ID] = self.chosen_operator_id  # TODO # be errors when evaluating
        record_dict[G_RQ_OP_ID] = self.service_opid
        record_dict[G_RQ_VID] = self.service_vid
        record_dict[G_RQ_PU] = self.pu_time
        record_dict[G_RQ_DO] = self.do_time
        record_dict[G_RQ_FARE] = self.fare
        record_dict[G_RQ_MODAL_STATE] = self.modal_state
        return self._add_record(record_dict)

    def receive_offer(self, operator_id, operator_offer, simulation_time, sc_parameters=None): # TODO remove sc_parameters here
        """ this function is used when a traveller recieves an offer from an operator
        :param operator_id: id of the corresponding operator
        :type operator_id: int
        :param operator_offer: entity of class TravelerOffer corresponding to the offer to the traveller
        :type operator_offer: TravelerOffer
        :param simulation_time: current simulation time
        :type simulation_time: int
        :param sc_parameters: scenario_parameter dict
        :type sc_parameters: dict
        """
        self.offer[operator_id] = operator_offer

    def retract_offer(self, operator_id):
        """ this function can be used to remove the offer of a specific operator
        :param operator_id: corresponding operator id
        :type operator_id: int
        """
        try:
            self.offer.pop(operator_id)
        except KeyError:
            LOG.warning("Attempting to retract non-existent offer!")

    def retract_all_offers(self):
        """ this function can be used to remove all earlier offers from a traveller
        """
        self.offer = {}

    def user_boards_vehicle(self, simulation_time, op_id, vid, pu_pos, t_access):
        self.pu_time = simulation_time
        self.service_opid = op_id
        self.service_vid = vid
        self.pu_pos = pu_pos
        self.t_access = t_access

    def user_leaves_vehicle(self, simulation_time, do_pos, t_egress):
        self.do_time = simulation_time
        self.do_pos = do_pos
        self.t_egress = t_egress

    def create_SubTripRequest(
            self, 
            subtrip_id: int, 
            leg_o_pos: tp.Optional[tuple] = None, 
            leg_d_pos: tp.Optional[tuple] = None, 
            leg_start_time: tp.Optional[int] = None, 
            modal_state: tp.Optional[RQ_MODAL_STATE] = None,
            routing_engine : tp.Optional['NetworkBasic'] = None,
        ):
        """ this function creates subtriprequests (i.e. a customer sends multiple requests) based on a attributes of itself. different subtrip-customers
        can vary in start and target node, earlest start time and modal_state (monomodal, firstmile, lastmile, firstlastmile)
        :param subtrip_id: identifier of the subtrip (this is not the customer id!)
        :type subtrip_id: int
        :param leg_o_pos: new origin position of subtrip
        :type leg_o_pos: (int, None, None) or (int, int, float)
        :param leg_d_pos: new destination position of subtrip
        :type leg_d_pos: (int, None, None) or (int, int, float)
        :param leg_start_time: new earliest start time of the trip
        :type leg_start_time: int
        :param modal_state: indicator of modality (indicator if monomodal, first, last or firstlast mile trip)
        :type modal_state: int in G_RQ_STATE_MONOMODAL, G_RQ_STATE_FIRSTMILE, G_RQ_STATE_LASTMILE, G_RQ_STATE_FIRSTLASTMILE (globals)
        :return: new traveler with specified attributes
        :rtype: same as called from
        """
        sub_rq_obj = deepcopy(self)
        old_rid = sub_rq_obj.get_rid()
        sub_rq_obj.sub_rid_struct = f"{old_rid}_{subtrip_id}"
        sub_rq_obj.subtrip_id = subtrip_id
        if leg_o_pos is not None:
            sub_rq_obj.o_pos = leg_o_pos
        if leg_d_pos is not None:
            sub_rq_obj.d_pos = leg_d_pos
        if leg_start_time is not None:
            sub_rq_obj.earliest_start_time = leg_start_time
        if modal_state is not None:
            sub_rq_obj.modal_state = modal_state
        # update travel times and distances
        if routing_engine is not None:
            _, tt, dis = routing_engine.return_travel_costs_1to1(sub_rq_obj.o_pos, sub_rq_obj.d_pos)
            sub_rq_obj.direct_route_travel_distance = dis
            sub_rq_obj.direct_route_travel_time = tt
        return sub_rq_obj

    def set_direct_route_travel_infos(self, routing_engine: 'NetworkBasic'):
        """ this function set the current direct route travel time and distance for the later output
        should be called in time, when the request enters the system
        :param routing_engine: network object
        """
        _, tt, dis = routing_engine.return_travel_costs_1to1(self.o_pos, self.d_pos)
        self.direct_route_travel_distance = dis
        self.direct_route_travel_time = tt

    def _add_record(self, record_dict):
        """This method enables the output of Traveler Model specific output

        :param record_dict: standard record output
        :return: extended record output
        """
        return record_dict

    def get_service_vehicle(self):
        """ returns the vehicle the traveller is served in
        :return: tuple (op_id, vid) if traveller is on board of a mod vehicle, None else
        """
        if self.service_vid is not None:
            return (self.service_opid, self.service_vid)
        else:
            return None

    @abstractmethod
    def choose_offer(self, scenario_parameters, simulation_time):
        """This method returns the operator id of the chosen mode.
        0..n: MoD fleet provider
        None: not decided yet
        <0: decline all MoD
        :param scenario_parameters: scenario parameter dictionary
        :param simulation_time: current simulation time
        :return: operator_id of chosen offer; or -1 if all MoD offers are declined; None if decision not defined yet
        """
        declines = [offer_id for offer_id, operator_offer in self.offer.items() if operator_offer.service_declined()]
        if len(declines) == scenario_parameters[G_NR_OPERATORS]:
            return -1
        return None

    def leaves_system(self, sim_time):
        """This method can be used to model customers waiting for offers and request retries etc.

        :param sim_time: current simulation time
        :return: True/False
        """
        if sim_time >= self.latest_decision_time:
            self.leave_system_time = sim_time
            return True
        else:
            return False

    def cancels_booking(self, sim_time):
        """This method can be used to model customer cancellations after they already accepted an offer once. Remember
        to adapt self.leave_system_time if users are allowed to cancel a booking.

        :param sim_time: current simulation time
        :return: True/False
        """
        return False
# -------------------------------------------------------------------------------------------------------------------- #

INPUT_PARAMETERS_BasicRequest = {
    "doc" : "This request only performs a mode choice based on if it recieved an offer or not. if an offer is recieved, it accepts the offer. if multiple offers are recieved an error is thrown",
    "inherit" : "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [], 
    "optional_modules": []
}

class BasicRequest(RequestBase):
    """This request only performs a mode choice based on if it recieved an offer or not.
    if an offer is recieved, it accepts the offer
    if multiple offers are recieved an error is thrown"""
    type = "BasicRequest"

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)

    def choose_offer(self, sc_parameters, simulation_time):
        test_all_decline = super().choose_offer(sc_parameters, simulation_time)
        if test_all_decline is not None and test_all_decline < 0:
            return -1
        if len(self.offer) == 0:
            return None
        opts = [offer_id for offer_id, operator_offer in self.offer.items() if
                operator_offer is not None and not operator_offer.service_declined()]
        LOG.debug(f"Basic request choose offer: {self.rid} : {offer_str(self.offer)} | {opts}")
        if len(opts) == 0:
            return None
        elif len(opts) == 1:
            self.fare = self.offer[opts[0]].get(G_OFFER_FARE, 0)
            return opts[0]
        else:
            LOG.error(f"not implemented {offer_str(self.offer)}")

# -------------------------------------------------------------------------------------------------------------------- #

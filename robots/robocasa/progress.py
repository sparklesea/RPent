# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Target50 task predicates used by the BRACE progress score.

Every RoboCasa act result and ``view_env_state`` carries ``task_progress``: the
bool, int and float locals of the task's ``_check_success``. :data:`REQ` lists,
per Target50 task, the parts of the success conjunction that this capture can
see, as ``(key, test)`` pairs: ``True``/``False`` is that bool value,
``(">=", x)``, ``("<=", x)`` and ``("==", x)`` compare a counter or level.
Predicates computed inline by ``_check_success`` are invisible, and the
gripper-far predicates are left out (they are the final retreat, not a
sub-goal). The eight Target50 tasks without an entry are scored by their true
flags and counters instead.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The visible required predicates of each Target50 task.
REQ: dict[str, list[tuple[str, Any]]] = {
    # atomic (most expose no locals: articulation state is read inside fixture calls)
    "PickPlaceCounterToCabinet": [("obj_inside_cab", True)],
    "PickPlaceCounterToStove": [("obj_in_container", True)],
    "PickPlaceDrawerToCounter": [("on_counter", True)],
    "PickPlaceSinkToCounter": [("obj_in_recep", True), ("recep_on_counter", True)],
    "PickPlaceToasterToCounter": [("obj_on_plate", True)],
    "NavigateKitchen": [("pos_check", True), ("ori_check", True)],
    "CoffeeSetupMug": [("contact_check", True)],
    "OpenDrawer": [("joint_p", (">=", 0.95))],
    "SlideDishwasherRack": [("_rack_ok", True)],
    "TurnOffStove": [("burner_on", False)],
    "TurnOnMicrowave": [("turned_on", True)],
    "TurnOnSinkFaucet": [("water_on", True)],
    # composite_seen
    "DeliverStraw": [("straw_in_glass_cup", True)],
    "GetToastedBread": [("toaster_on", True)],
    "KettleBoiling": [
        ("obj_on_stove", True),
        ("kettle_on_site", True),
        ("burner_on", True),
    ],
    "LoadDishwasher": [
        ("are_dishes_correctly_placed", True),
        ("is_dishwasher_closed", True),
    ],
    "PackIdenticalLunches": [
        ("tupper0_valid", True),
        ("tupper1_valid", True),
        ("no_duplicates", True),
    ],
    "PreSoakPan": [("water_on", True), ("pan_in_sink", True), ("sponge_in_sink", True)],
    "PrepareCoffee": [("contact_check", True), ("coffee_machine__turned_on", True)],
    "ScrubCuttingBoard": [
        ("board_contact_timer", (">=", 5)),
        ("sweep_range", (">=", 0.1)),
    ],
    "SearingMeat": [("pan_loc", True), ("meat_in_pan", True)],
    "SetUpCuttingStation": [("meat_on_board", True), ("knife_on_board", True)],
    "StackBowlsCabinet": [
        ("bowl1_in_cabinet", True),
        ("bowl2_in_cabinet", True),
        ("_stacked", True),
    ],
    "SteamInMicrowave": [
        ("vegetable_in_bowl", True),
        ("bowl_in_microwave", True),
        ("door_closed", True),
        ("button_pressed", True),
    ],
    "StirVegetables": [("success_time", (">=", 5))],
    "StoreLeftoversInBowl": [
        ("chicken_in_bowl", True),
        ("vegetable_in_bowl", True),
        ("bowl_in_fridge", True),
    ],
    "WashLettuce": [("washed_time", (">=", 25))],
    # composite_unseen
    "ArrangeBreadBasket": [("bread_in_basket", True), ("basket_on_counter", True)],
    "ArrangeTea": [
        ("obj1_container_contact", True),
        ("obj2_container_contact", True),
        ("cab_closed", True),
    ],
    "CategorizeCondiments": [
        ("obj1_in_cab", True),
        ("obj2_in_cab", True),
        ("bottles_close", True),
        ("shakers_close", True),
    ],
    "CuttingToolSelection": [("correct_tool_chosen", True)],
    "GarnishPancake": [
        ("strawberry_on_pancake", True),
        ("pancake_on_plate", True),
        ("plate_on_table", True),
    ],
    "GatherTableware": [("_gathered", True)],
    "HeatKebabSandwich": [("baguette_in_toaster", True), ("kebab_in_toaster", True)],
    "MakeIceLemonade": [("lemon_in_cup", True), ("ice_in_cup", True)],
    "PanTransfer": [
        ("vegetable_on_plate", True),
        ("pan_on_stove", True),
        ("_robot_touched_food", False),
    ],
    "PortionHotDogs": [
        ("buns_in_plate1", ("==", 1)),
        ("sausages_in_plate1", ("==", 1)),
        ("buns_in_plate2", ("==", 1)),
        ("sausages_in_plate2", ("==", 1)),
    ],
    "RecycleBottlesByType": [
        ("plastic_ok", True),
        ("glass_ok", True),
        ("on_table", True),
    ],
    "SeparateFreezerRack": [
        ("meat_in_tupperware", True),
        ("veg1_in_tupperware", True),
        ("veg2_in_tupperware", True),
        ("veg_tupperware_top_rack", True),
        ("meat_tupperware_second_rack", True),
    ],
    "WaffleReheat": [
        ("waffle_in_bowl", True),
        ("bowl_in_microwave", True),
        ("microwave_on", True),
    ],
    "WashFruitColander": [("fruit_in_colander", True)],
    "WeighIngredients": [
        ("packaged_food_on_digital_scale", True),
        ("obj_upright", True),
        ("cabinet_closed", True),
    ],
}

#: Target50 tasks without visible required predicates (scored by flags and counters).
UNLISTED = frozenset(
    {
        "CloseBlenderLid",
        "CloseFridge",
        "CloseToasterOvenDoor",
        "OpenCabinet",
        "OpenStandMixerHead",
        "TurnOnElectricKettle",
        "RinseSinkBasin",
        "BreadSelection",
    }
)


def derived_progress(task: str, progress: Any) -> dict[str, Any]:
    """``progress`` plus the computed keys some predicates need (not plain locals)."""
    if not isinstance(progress, Mapping):
        return {}
    out = dict(progress)
    if task == "StackBowlsCabinet":
        out["_stacked"] = bool(out.get("bowl2_in_bowl1") or out.get("bowl1_in_bowl2"))
    if task == "SlideDishwasherRack" and isinstance(
        out.get("current_pos"), (int, float)
    ):
        out["_rack_ok"] = (
            out["current_pos"] >= 0.95
            if out.get("should_pull", True)
            else out["current_pos"] <= 0.05
        )
    if (
        task == "GatherTableware"
        and isinstance(out.get("max_glass"), (int, float))
        and isinstance(out.get("max_bowl"), (int, float))
    ):
        out["_gathered"] = out["max_glass"] * 1.5 < out["max_bowl"]
    return out


def satisfied(test: Any, value: Any) -> bool | None:
    """Whether ``value`` passes ``test``; ``None`` when it cannot be judged."""
    if value is None:
        return None
    if test is True or test is False:
        return bool(value) is test if isinstance(value, (bool, int)) else None
    op, threshold = test
    if not isinstance(value, (int, float)):
        return None
    if op == ">=":
        return value >= threshold
    if op == "<=":
        return value <= threshold
    return value == threshold


def score(task: str, progress: Any) -> int:
    """Required predicates satisfied; for an unlisted task, true flags and counters >= 1."""
    req = REQ.get(task)
    values = derived_progress(task, progress)
    if req:
        return sum(1 for key, test in req if satisfied(test, values.get(key)))
    return sum(
        1
        for key, value in values.items()
        if "far" not in key
        and not key.startswith("_")
        and key != "success"
        and (
            value is True
            or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)
        )
    )

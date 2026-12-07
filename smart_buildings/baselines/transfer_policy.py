"""Fifteen submitted HVAC methods and two retained failed controls.

Normal Python classes/functions: no source-string registry, exec or runtime
notebook loading. Each _build_* function groups one method's helper classes and
constants in a lexical scope; it runs ONCE at import, not once per action.
Public *Policy classes select these implementations; TransferPolicy defaults to
JointEconomizerPolicy. See docs/methods.md and docs/references.md.
"""
from __future__ import annotations
from types import SimpleNamespace

DEFAULT_METHOD = "joint_economizer"

class _PolicyBase:
    """Local equivalent of the gateway base, not the control algorithm."""
    def __init__(self, building_meta_data, action_spec):
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec

METHODS = {'rule_v2': {'source': 'notebook5aa25c8e79.ipynb',
             'source_sha256': '5d4f0eeb8cc3796536f127e09457efd6f797116fccde9e9ccd4ea984e1df78ab',
             'kind': 'submitted',
             'export': 'SubmissionPolicy'},
 'adaptive_rls': {'source': 'notebook5fab9617e5.ipynb',
                  'source_sha256': '8e134c84a8cb11cb132af8ab790fa798e46c5af8569c15bdac73ffa7d66d2522',
                  'kind': 'submitted',
                  'export': 'SubmissionPolicy'},
 'dual_hysteresis': {'source': 'notebook60e7bb8a4c.ipynb',
                     'source_sha256': 'f2f99fec1d8b0ed53d8864612c385ff7f10f4beab0d54fb566004d52c3733abd',
                     'kind': 'submitted',
                     'export': 'SubmissionPolicy'},
 'thermal_interval_tuned': {'source': 'notebook691c4ac0e5 (1).ipynb',
                            'source_sha256': 'b59fb6486cbd159fcb2afa37d1219c35780f012b44386f03e0d17d850880c3d7',
                            'kind': 'submitted',
                            'export': 'SubmissionPolicy'},
 'state_cooling': {'source': 'notebook9605d8b284.ipynb',
                   'source_sha256': 'c2cf2d9dcdf9f7ec2d8c50ce8d8970803d413a93c014d85e162270464162d06a',
                   'kind': 'submitted',
                   'export': 'SubmissionPolicy'},
 'adaptive_mpc': {'source': 'smart-building-mpc.ipynb',
                  'source_sha256': '72651e6f0a53810a4469cb0b5b98defa3f71a668a525cc6013fecfb2337334a5',
                  'kind': 'submitted',
                  'export': 'SubmissionPolicy'},
 'thermal_interval': {'source': 'smart-building-mpc-v1r.ipynb',
                      'source_sha256': 'bdeaba3b3af7a567e44c5f9489c6201ceccc199df4f2623f8cab9f1dca58a469',
                      'kind': 'submitted',
                      'export': 'SubmissionPolicy'},
 'aware': {'source': 'smart-buildings-aware.ipynb',
           'source_sha256': '71608ef6263b049b500660a8dd9ba90f874d3418c746b2355d4bce0020c56d1d',
           'kind': 'submitted',
           'export': 'SubmissionPolicy'},
 'dual_risk': {'source': 'smart-buildings-dual-risk.ipynb',
               'source_sha256': '4c7ddfa35086841f6e4b50a634bc002d1d8891851f3f6ce2f66f43f660e26cc7',
               'kind': 'submitted',
               'export': 'SubmissionPolicy'},
 'joint_economizer': {'source': 'smart-buildings-flow-mix.ipynb',
                      'source_sha256': 'f9308aea39edfd32b8290501045192028e3bed3321f2975153ab52f13c18702b',
                      'kind': 'submitted',
                      'export': 'SubmissionPolicy'},
 'fine_sat_preheat': {'source': 'smart-buildings-v1r-plus.ipynb',
                      'source_sha256': '5e032f3b176cdbd0e283cfd6784479ba14053c21d269140f6e0d562d534b8692',
                      'kind': 'submitted',
                      'export': 'SubmissionPolicy'},
 'schedule_refined': {'source': 'smart-building-v1r-v7.ipynb',
                      'source_sha256': '66d3a7f8dd49c4a901a8dbb0d389671c90e37c6b3b75bfb02a7f8f04aa0094bb',
                      'kind': 'submitted',
                      'export': 'SubmissionPolicy'},
 'pressure_v4': {'source': 'smart-building-wind-pressure.ipynb',
                 'source_sha256': 'd3871cf65824a2a920d78b735bd9cd10b3ab6eb36438871b11b7938dd3cae2cb',
                 'kind': 'submitted',
                 'export': 'SubmissionPolicy'},
 'rule_v3': {'source': 'smart-building-yann.ipynb',
             'source_sha256': '0b394d9458ab5c33300a7a62c53ccc7873757b5f0efb862cdd112234aeec0a39',
             'kind': 'submitted',
             'export': 'SubmissionPolicy'},
 'hourly_heatlearn': {'source': 'smart-learning-heatlearn.ipynb',
                      'source_sha256': '65b62638e1d6fcd74bc9a0e45a32c0910198a14c104420061533c02667281fb8',
                      'kind': 'submitted',
                      'export': 'SubmissionPolicy'},
 'fail_startup_memory': {'source': 'results/paper_v1r/startup_memory_pilot/controller.py',
                         'source_sha256': '5a39e120f3994e1e8e558e47502f35f5514f9f192e560d671091f41a8c05c832',
                         'kind': 'failed',
                         'export': 'ThermalIntervalPolicy'},
 'fail_implicit_airside': {'source': 'results/paper_v1r/implicit_airside_pilot/controller.py',
                           'source_sha256': '44a09fb2b575847863f236fee6d5fa471f03ce4dfb130c7615a23901419630d4',
                           'kind': 'failed',
                           'export': 'ThermalIntervalPolicy'}}


# ===== rule_v2: direct implementation =====
def _build_rule_v2():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    from collections.abc import Mapping

    from typing import Any

    import numpy as np

    class TransferPolicy:
        """Beginner-friendly per-zone proportional HVAC controller.

        A 2 K excursion requests full airflow/reheat; fan pressure follows the
        largest zone request. These are initial tuning choices, not fitted values.
        """
        name = 'transfer'
        FULL_DEMAND_K = 2.0
        COOLING_SUPPLY_K = 290.0

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
            """Set up whatever your policy needs, once per building.

            Args:
                building_meta_data: Action indices, observation field names,
                    zone-to-AHU assignment, floor plan, comfort schedule and
                    normalisation constants for this building. Build any index
                    tables here, not in ``get_action`` -- this runs once, that runs
                    8640 times.
                action_spec: The hybrid action spec for this building.
            """
            self.metadata = building_meta_data
            self.action_spec = action_spec
            self.n_discrete = int(building_meta_data['n_discrete_action'])
            self.n_continuous = int(building_meta_data['n_continuous_action'])
            self.num_ahus = len(building_meta_data['temp_indices'])
            self.fields = {name: i for i, name in enumerate(building_meta_data['observation_field_names'])}
            self.obs_normalizers = building_meta_data['observation_normalization_metadata']
            self.action_normalizers = building_meta_data['action_normalization_metadata']
            self.controllers = []
            ahu_ids = sorted(building_meta_data['ahu_zone_assignments'], key=lambda name: int(name.rsplit('_', 1)[-1]))
            if len(ahu_ids) != self.num_ahus:
                raise ValueError('AHU assignments and action indices disagree')
            for i, ahu_id in enumerate(ahu_ids):
                zones = []
                for room in building_meta_data['ahu_zone_assignments'][ahu_id]:
                    vav_id = room.replace('room_', 'VAV_')
                    sensors = {}
                    for measurement in ('zone_air_temperature_sensor', 'zone_air_heating_temperature_setpoint_sensor', 'zone_air_cooling_temperature_setpoint_sensor'):
                        sensors[measurement] = self.fields[f'{vav_id}_{measurement}']
                    zones.append((sensors, building_meta_data['zone_action_indices'][vav_id]))
                self.controllers.append((i, ahu_id, zones))

        def _read(self, obs, sensors, measurement):
            """Undo only this measurement's normalization (unlisted fields are raw)."""
            value = float(obs[sensors[measurement]])
            norm = self.obs_normalizers.get(measurement)
            if norm is not None:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite observation: {measurement}')
            return value

        def _normalize(self, setpoint, native_value):
            """Map physical units to the action interval using supplied metadata."""
            norm = self.action_normalizers[setpoint]
            fraction = np.clip((native_value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value']), 0.0, 1.0)
            return float(norm['min_normalized_value'] + fraction * (norm['max_normalized_value'] - norm['min_normalized_value']))

        def _supply_air_target(self, cooling_need: float) -> float:
            """V2: let dampers/pressure regulate demand while cooling air stays fixed.

            This is a setpoint, not a guarantee of actual supply temperature: the
            AHU can only cool, and mixed air may already be colder than the target.
            """
            return self.COOLING_SUPPLY_K if cooling_need > 0.0 else 305.0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            """Return one action for the current observation.

            Args:
                obs: Flat observation vector for this building.

            Returns:
                ``{"continuous_action": float32 (3K+2+2V,),
                   "discrete_action": int32 (K+1,)}``
            """
            continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
            discrete = np.zeros(self.n_discrete, dtype=np.int32)
            largest_heating_need = 0.0
            for i, ahu_id, zones in self.controllers:
                heating_need = cooling_need = 0.0
                for sensors, actions in zones:
                    temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                    low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                    high = self._read(obs, sensors, 'zone_air_cooling_temperature_setpoint_sensor')
                    if high <= low:
                        raise ValueError('Zone comfort band must have low < high')
                    heat = max(low - temperature, 0.0)
                    cool = max(temperature - high, 0.0)
                    heating_need = max(heating_need, heat)
                    cooling_need = max(cooling_need, cool)
                    damper = min(max(heat, cool) / self.FULL_DEMAND_K, 1.0)
                    reheat = min(heat / self.FULL_DEMAND_K, 1.0)
                    continuous[actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
                    continuous[actions['reheat_valve_percentage_command']] = self._normalize('reheat_valve_percentage_command', reheat)
                demand = max(heating_need, cooling_need)
                effort = min(demand / self.FULL_DEMAND_K, 1.0)
                discrete[i] = int(demand > 0.0)
                supply_kelvin = self._supply_air_target(cooling_need)
                continuous[self.metadata['temp_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_temperature_setpoint', supply_kelvin)
                continuous[self.metadata['pressure_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_static_pressure_setpoint', 2000.0 * effort)
                continuous[self.metadata['recirculation_indices'][i]] = self._normalize(f'{ahu_id}_recirculation_percentage_command', 0.7)
                largest_heating_need = max(largest_heating_need, heating_need)
            water_effort = min(largest_heating_need / self.FULL_DEMAND_K, 1.0)
            continuous[self.metadata['water_indices'][0]] = self._normalize('supply_water_temperature_setpoint', 310.0 + 40.0 * water_effort)
            continuous[self.metadata['pressure_indices'][-1]] = self._normalize('differential_pressure_setpoint', 20.0 if largest_heating_need > 0 else 0.0)
            discrete[-1] = int(largest_heating_need > 0.0)
            return {'continuous_action': continuous, 'discrete_action': discrete}


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """Adapt the unchanged local V2 controller to the official policy base."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._controller = TransferPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            return self._controller.get_action(obs)

    return SubmissionPolicy

RuleV2PolicyImplementation = _build_rule_v2()


# ===== adaptive_rls: direct implementation =====
def _build_adaptive_rls():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import math

    import re

    import warnings

    from collections.abc import Mapping

    from typing import Any, Dict, List, Optional, Tuple

    import numpy as np

    try:
        from scipy import ndimage as _ndimage
    except Exception:
        _ndimage = None

    AIR_DENSITY = 1.2

    AIR_HEAT_CAPACITY = 1006.0

    RHO_AIR_CP = AIR_DENSITY * AIR_HEAT_CAPACITY

    WATER_DENSITY = 1000.0

    WATER_HEAT_CAPACITY = 4180.0

    RHO_WATER_CP = WATER_DENSITY * WATER_HEAT_CAPACITY

    KV_REHEAT = 0.108

    W_VALVE = RHO_WATER_CP * KV_REHEAT / 3600.0

    C_W_MAX = W_VALVE * math.sqrt(20.0)

    T_DISCHARGE_MAX = 308.15

    T_SUPPLY_MAX = 305.0

    T_WATER_MIN_FLOOR = 310.0

    P_STATIC_MIN = 200.0

    P_STATIC_MAX = 2000.0

    DP_PUMP_MIN = 1.0

    DP_PUMP_MAX = 20.0

    DAMPER_MIN = 0.1

    RECIRC_MAX = 0.7

    STEP_MINUTES = 5

    STEPS_PER_HOUR = 60 // STEP_MINUTES

    STEPS_PER_DAY = 24 * STEPS_PER_HOUR

    THETA_GLOBAL = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08], dtype=np.float64)

    P0_DIAG = np.array([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001], dtype=np.float64)

    THETA_BOUNDS_LO = np.array([0.0, 0.002, 0.0, 0.0], dtype=np.float64)

    THETA_BOUNDS_HI = np.array([0.05, 0.5, 0.8, 0.3], dtype=np.float64)

    _AHU_TSP_KEY_RE = re.compile('^(ahu_\\d+)_supply_air_temperature_setpoint$')

    _ROOM_NUM_RE = re.compile('^(?:room|VAV)_(\\d+)$')

    def _clip(x: float, lo: float, hi: float) -> float:
        return lo if x < lo else hi if x > hi else x

    def _normalize_action(native_val: float, norm_meta: Mapping[str, float]) -> float:
        """Linearly map native physical value to normalized range [min_norm, max_norm]."""
        lo_nat = float(norm_meta['min_native_value'])
        hi_nat = float(norm_meta['max_native_value'])
        lo_nrm = float(norm_meta['min_normalized_value'])
        hi_nrm = float(norm_meta['max_normalized_value'])
        if hi_nat <= lo_nat:
            raise ValueError(f'Invalid native range [{lo_nat}, {hi_nat}].')
        frac = (native_val - lo_nat) / (hi_nat - lo_nat)
        return _clip(lo_nrm + frac * (hi_nrm - lo_nrm), lo_nrm, hi_nrm)

    def _cyclic_to_unit_phase(sin_val: float, cos_val: float) -> float:
        """Convert (sin, cos) pair to phase in [0, 1)."""
        angle = math.atan2(sin_val, cos_val)
        if angle < 0.0:
            angle += 2.0 * math.pi
        return angle / (2.0 * math.pi)

    class AdaptiveRLSHVACPolicy:
        """AdaptiveRLSHVACPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        name = 'rls_thermal_interval'

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any=None, *, version: str='thermal_interval', frost_target_c: Optional[float]=None, use_floor_plan_prior: bool=True, freeze_rls: bool=False, reset_d_when_inactive: bool=False, schedule_refined_adaptive_heat_margin: bool=False) -> None:
            if version not in ('thermal_interval', 'schedule_refined', 'conservative'):
                raise ValueError(f"Unsupported version '{version}'. Use 'thermal_interval', 'schedule_refined', or 'conservative'.")
            self.meta = building_meta_data
            self.action_spec = action_spec
            self.version = version
            self.name = f'rls_{version}' + (f'_frost{int(frost_target_c)}' if frost_target_c is not None else '')
            self.enable_schedule_refined = version == 'schedule_refined'
            self.schedule_refined_adaptive_heat_margin = bool(schedule_refined_adaptive_heat_margin and self.enable_schedule_refined)
            self.frost_target_k = 273.15 + float(frost_target_c) if frost_target_c is not None else None
            self.use_floor_plan_prior = bool(use_floor_plan_prior)
            self.freeze_rls = bool(freeze_rls)
            self.reset_d_when_inactive = bool(reset_d_when_inactive)
            if version == 'conservative':
                self.margin_lo = 0.4
                self.margin_hi = 0.4
                self.horizon = 3
                self.tau_d = 9.0
                self.kappa = 0.7
                self.opt_start_lead = 3
                self.holiday_wait_h = 1.0
                self.nf_target_offset = 0.9
                self.nf_window_steps = 48
                self.nf_oa_margin = 4.0
            else:
                self.margin_lo = 0.283
                self.margin_hi = 0.26
                self.horizon = 2
                self.tau_d = 7.28
                self.kappa = 0.752
                self.opt_start_lead = 2
                self.holiday_wait_h = 0.979
                self.nf_target_offset = 0.777
                self.nf_window_steps = 44
                self.nf_oa_margin = 3.3
            self.rls_lambda = 0.9995
            self.slab_tau = 24.0
            self.n_discrete = int(self.meta['n_discrete_action'])
            self.n_continuous = int(self.meta['n_continuous_action'])
            self.t_lo, self.t_hi = (float(self.meta['comfort_temp_window'][0]), float(self.meta['comfort_temp_window'][1]))
            self.morning_start_hour = int(self.meta['morning_start_hour'])
            self.evening_start_hour = int(self.meta['evening_start_hour'])
            self.start_step = self.morning_start_hour * STEPS_PER_HOUR
            self.end_step = self.evening_start_hour * STEPS_PER_HOUR
            self.obs_names: List[str] = list(self.meta['observation_field_names'])
            self.obs_idx_map: Dict[str, int] = {name: i for i, name in enumerate(self.obs_names)}
            self.obs_norm: Mapping[str, Mapping[str, float]] = self.meta['observation_normalization_metadata']
            self.act_norm: Mapping[str, Mapping[str, float]] = self.meta['action_normalization_metadata']
            self.temp_indices: List[int] = [int(i) for i in self.meta['temp_indices']]
            self.pressure_indices: List[int] = [int(i) for i in self.meta['pressure_indices']]
            self.water_indices: List[int] = [int(i) for i in self.meta['water_indices']]
            self.recirculation_indices: List[int] = [int(i) for i in self.meta['recirculation_indices']]
            self.zone_action_indices: Mapping[str, Mapping[str, int]] = self.meta['zone_action_indices']
            self.ahu_zone_assignments: Mapping[str, List[str]] = self.meta['ahu_zone_assignments']
            self._build_verified_mappings()
            self._validate_mappings()
            self.room_cells, self.ext_cells, self.prior_status = self._parse_zone_map()
            self._ahu_z_arrs: List[np.ndarray] = [np.asarray(zlist, dtype=np.intp) for zlist in self.ahu_zones]
            self._thermal_interval_sp_grid = np.array([285.0, 287.0, 289.0, 291.0, 293.0], dtype=np.float64)
            self._schedule_refined_sp_grid = np.arange(285.0, 306.0, 1.0, dtype=np.float64)
            self.initialized = False
            self.step_count = 0
            self.theta = np.tile(THETA_GLOBAL, (self.n_zones, 1))
            self.P = np.tile(np.diag(P0_DIAG), (self.n_zones, 1, 1))
            self.m = np.zeros(self.n_zones, dtype=np.float64)
            self.d = np.zeros(self.n_zones, dtype=np.float64)
            self.prev_y: Optional[np.ndarray] = None
            self.prev_m: Optional[np.ndarray] = None
            self.T_o_km1: Optional[float] = None
            self.T_o_km2: Optional[float] = None
            self.c_flag_km1: Optional[float] = None
            self.c_flag_km2: Optional[float] = None
            self.cmd_C_km1: Optional[np.ndarray] = None
            self.cmd_Td_km1: Optional[np.ndarray] = None
            self.cmd_C_km2: Optional[np.ndarray] = None
            self.cmd_Td_km2: Optional[np.ndarray] = None
            self.prev_step_of_day: Optional[int] = None
            self.prev_dow: Optional[int] = None
            self.seen_occ_today: bool = False
            self.is_holiday_today: bool = False
            self.day_ended_today: bool = False
            self.occ_steps_cool_today: int = 0
            self.occ_steps_cool_prev: int = 0
            self.max_oa_today: float = -1000000000.0
            self.max_oa_prev: float = -1000000000.0
            self.had_occ_today: bool = False
            self._opt_cache_step: int = -999
            self._opt_heat_flags = np.zeros(self.n_zones, dtype=bool)
            self._opt_cool_flags = np.zeros(self.n_zones, dtype=bool)
            self.pump_off_steps: int = 0
            self.max_occ_seen: int = 0
            self.holiday_short_disabled: bool = False
            self.hourly_heat_margin = np.full(24, self.margin_lo, dtype=np.float64)
            self.prev_margin_lo: float = self.margin_lo
            self.prev_margin_hi: float = self.margin_hi
            self.diagnostics: Dict[str, Any] = {'version': self.version, 'n_zones': self.n_zones, 'n_ahus': self.n_ahus, 'ahu_ids': list(self.ahu_ids), 'n_discrete': self.n_discrete, 'n_continuous': self.n_continuous, 'prior_status': self.prior_status, 'comfort_temp_window_K': (self.t_lo, self.t_hi), 'schedule_hours': (self.morning_start_hour, self.evening_start_hour)}

        def _obs_norm_params(self, obs_field_name: str, device_prefix: str) -> Optional[Tuple[float, float]]:
            """Match StandardScoreObservationNormalizer lookup: exact field name after device prefix."""
            if not obs_field_name.startswith(device_prefix):
                return None
            bare_field = obs_field_name[len(device_prefix):]
            entry = self.obs_norm.get(bare_field)
            if entry is None:
                return None
            return (float(entry['sample_mean']), float(entry['sample_std']))

        def _build_verified_mappings(self) -> None:
            ahu_ids_from_act = [m.group(1) for k in self.act_norm.keys() if (m := _AHU_TSP_KEY_RE.match(k)) is not None]
            if len(ahu_ids_from_act) != len(self.temp_indices):
                raise ValueError(f'Mismatch between AHU temperature entries in action_normalization_metadata ({len(ahu_ids_from_act)}) and temp_indices ({len(self.temp_indices)}).')
            if set(ahu_ids_from_act) != set(self.ahu_zone_assignments.keys()):
                raise ValueError(f'AHU IDs in action_normalization_metadata {ahu_ids_from_act} do not match ahu_zone_assignments keys {list(self.ahu_zone_assignments.keys())}.')
            self.ahu_ids: List[str] = ahu_ids_from_act
            self.n_ahus: int = len(self.ahu_ids)
            self.ahu_disc_idx: List[int] = list(range(self.n_ahus))
            self.ahu_tsp_idx: List[int] = list(self.temp_indices)
            self.ahu_press_idx: List[int] = list(self.pressure_indices[:self.n_ahus])
            self.ahu_recirc_idx: List[int] = list(self.recirculation_indices)
            self.ahu_tsp_norm = [self.act_norm[f'{aid}_supply_air_temperature_setpoint'] for aid in self.ahu_ids]
            self.ahu_press_norm = [self.act_norm[f'{aid}_supply_air_static_pressure_setpoint'] for aid in self.ahu_ids]
            self.ahu_recirc_norm = [self.act_norm[f'{aid}_recirculation_percentage_command'] for aid in self.ahu_ids]
            if len(self.water_indices) != 1:
                raise ValueError(f'Expected exactly 1 entry in water_indices, got {self.water_indices}.')
            if len(self.pressure_indices) != self.n_ahus + 1:
                raise ValueError(f'Expected len(pressure_indices) == n_ahus + 1 ({self.n_ahus + 1}), got {len(self.pressure_indices)}.')
            self.boiler_tsp_idx: int = self.water_indices[0]
            self.pump_dp_idx: int = self.pressure_indices[-1]
            self.pump_disc_idx: int = self.n_discrete - 1
            self.boiler_tsp_norm = self.act_norm['supply_water_temperature_setpoint']
            self.pump_dp_norm = self.act_norm['differential_pressure_setpoint']
            self.damper_norm = self.act_norm['supply_air_damper_percentage_command']
            self.valve_norm = self.act_norm['reheat_valve_percentage_command']
            self.ahu_zones: List[List[int]] = []
            self.zone_room_ids: List[Optional[int]] = []
            self.zone_vav_names: List[str] = []
            self.zone_temp_obs_idx: List[int] = []
            self.zone_fmax_obs_idx: List[int] = []
            self.vav_damper_idx: List[int] = []
            self.vav_valve_idx: List[int] = []
            for aid in self.ahu_ids:
                zlist: List[int] = []
                for room_name in self.ahu_zone_assignments[aid]:
                    vav_id = room_name.replace('room_', 'VAV_')
                    temp_field = f'{vav_id}_zone_air_temperature_sensor'
                    fmax_field = f'{vav_id}_supply_air_flowrate_setpoint'
                    if temp_field not in self.obs_idx_map:
                        raise ValueError(f"Missing zone temperature observation '{temp_field}'.")
                    if fmax_field not in self.obs_idx_map:
                        raise ValueError(f"Missing zone airflow setpoint observation '{fmax_field}'.")
                    if vav_id not in self.zone_action_indices:
                        raise ValueError(f"Missing VAV '{vav_id}' in zone_action_indices.")
                    vav_acts = self.zone_action_indices[vav_id]
                    z_idx = len(self.zone_vav_names)
                    zlist.append(z_idx)
                    self.zone_vav_names.append(vav_id)
                    m_num = _ROOM_NUM_RE.match(room_name)
                    self.zone_room_ids.append(int(m_num.group(1)) if m_num else None)
                    self.zone_temp_obs_idx.append(self.obs_idx_map[temp_field])
                    self.zone_fmax_obs_idx.append(self.obs_idx_map[fmax_field])
                    self.vav_damper_idx.append(int(vav_acts['supply_air_damper_percentage_command']))
                    self.vav_valve_idx.append(int(vav_acts['reheat_valve_percentage_command']))
                self.ahu_zones.append(zlist)
            self.n_zones: int = len(self.zone_vav_names)
            if self.n_zones == 0:
                raise ValueError('No zones found in ahu_zone_assignments.')
            self.zone_temp_norm = self._obs_norm_params(f'{self.zone_vav_names[0]}_zone_air_temperature_sensor', f'{self.zone_vav_names[0]}_')
            self.zone_fmax_norm = self._obs_norm_params(f'{self.zone_vav_names[0]}_supply_air_flowrate_setpoint', f'{self.zone_vav_names[0]}_')
            self.ahu_oa_obs_idx: List[int] = []
            self.ahu_oa_norm: List[Optional[Tuple[float, float]]] = []
            for aid in self.ahu_ids:
                oa_field = f'ahs_{aid}_outside_air_temperature_sensor'
                if oa_field not in self.obs_idx_map:
                    raise ValueError(f"Missing AHU outside air sensor '{oa_field}'.")
                self.ahu_oa_obs_idx.append(self.obs_idx_map[oa_field])
                self.ahu_oa_norm.append(self._obs_norm_params(oa_field, 'ahs_'))
            hw_field = 'hws_supply_water_temperature_sensor'
            if hw_field not in self.obs_idx_map:
                raise ValueError(f"Missing hot-water sensor '{hw_field}'.")
            self.hw_temp_obs_idx: int = self.obs_idx_map[hw_field]
            self.hw_temp_norm = self._obs_norm_params(hw_field, 'hws_')
            self.occ_obs_idx: int = self.obs_idx_map['num_occupants']
            self.occ_norm = self._obs_norm_params('num_occupants', '')
            self.hod_sin_idx: int = self.obs_idx_map['hod_sin_000']
            self.hod_cos_idx: int = self.obs_idx_map['hod_cos_000']
            self.dow_sin_idx: int = self.obs_idx_map['dow_sin_000']
            self.dow_cos_idx: int = self.obs_idx_map['dow_cos_000']
            self._zone_temp_obs_arr = np.asarray(self.zone_temp_obs_idx, dtype=np.intp)
            self._zone_fmax_obs_arr = np.asarray(self.zone_fmax_obs_idx, dtype=np.intp)
            self._ahu_oa_obs_arr = np.asarray(self.ahu_oa_obs_idx, dtype=np.intp)

        def _validate_mappings(self) -> None:
            """Fail fast on any topology mismatch, missing VAV, or overlapping action slot."""
            if self.n_zones != len(self.zone_action_indices):
                raise ValueError(f'ahu_zone_assignments covers {self.n_zones} zones, but zone_action_indices has {len(self.zone_action_indices)} VAVs.')
            if self.n_discrete != self.n_ahus + 1:
                raise ValueError(f'Expected n_discrete_action == n_ahus + 1 ({self.n_ahus + 1}), got {self.n_discrete}.')
            if len(self.recirculation_indices) != self.n_ahus:
                raise ValueError(f'Expected {self.n_ahus} recirculation_indices, got {len(self.recirculation_indices)}.')
            if isinstance(self.action_spec, Mapping):
                if 'discrete_action' in self.action_spec:
                    exp_d = int(self.action_spec['discrete_action'].shape[0])
                    if exp_d != self.n_discrete:
                        raise ValueError(f'action_spec discrete shape {exp_d} != n_discrete_action {self.n_discrete}.')
                if 'continuous_action' in self.action_spec:
                    exp_c = int(self.action_spec['continuous_action'].shape[0])
                    if exp_c != self.n_continuous:
                        raise ValueError(f'action_spec continuous shape {exp_c} != n_continuous_action {self.n_continuous}.')
            all_cont = self.ahu_tsp_idx + self.ahu_press_idx + self.ahu_recirc_idx + [self.boiler_tsp_idx, self.pump_dp_idx] + self.vav_damper_idx + self.vav_valve_idx
            if len(all_cont) != self.n_continuous:
                raise ValueError(f'Mapped {len(all_cont)} continuous slots, but n_continuous_action is {self.n_continuous}.')
            if any((not 0 <= idx < self.n_continuous for idx in all_cont)):
                raise ValueError('Continuous action index out of range.')
            if len(set(all_cont)) != len(all_cont):
                raise ValueError('Duplicate continuous action indices detected.')

        def _parse_zone_map(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
            if not self.use_floor_plan_prior:
                return (None, None, 'disabled_by_flag')
            if _ndimage is None:
                warnings.warn('scipy.ndimage unavailable; falling back to global theta^g.', RuntimeWarning)
                return (None, None, 'fallback_no_scipy')
            zmap = self.meta.get('zone_map')
            if zmap is None:
                warnings.warn('zone_map is None; falling back to global theta^g.', RuntimeWarning)
                return (None, None, 'fallback_no_zone_map')
            arr = np.asarray(zmap)
            if arr.ndim != 2:
                warnings.warn(f'zone_map ndim={arr.ndim} (expected 2); falling back to global theta^g.', RuntimeWarning)
                return (None, None, 'fallback_non_2d_map')
            struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
            labeled, num_rooms = _ndimage.label(arr == 0, structure=struct4)
            if num_rooms <= 0:
                warnings.warn('zone_map has no interior cells (value 0); falling back to global theta^g.', RuntimeWarning)
                return (None, None, 'fallback_no_rooms')
            near_ext = _ndimage.binary_dilation(arr == 2, structure=struct4, iterations=2)
            n_cells = np.zeros(self.n_zones, dtype=np.float64)
            e_cells = np.zeros(self.n_zones, dtype=np.float64)
            for z, rid in enumerate(self.zone_room_ids):
                if rid is None or rid < 1 or rid > num_rooms:
                    warnings.warn(f'Zone {z} ({self.zone_vav_names[z]}) room_id={rid} outside [1, {num_rooms}]; floor-plan prior falling back to global theta^g for all zones.', RuntimeWarning)
                    return (None, None, f'fallback_invalid_room_id_{rid}')
                mask = labeled == rid
                n_cells[z] = float(np.sum(mask))
                e_cells[z] = float(np.sum(mask & near_ext))
            return (n_cells, e_cells, f'active ({int(np.sum(n_cells > 50))}/{self.n_zones} zones >50 cells)')

        def _initialize_models(self, y0: np.ndarray, T_o0: float) -> None:
            self.m = y0.copy()
            self.d = np.zeros(self.n_zones, dtype=np.float64)
            self.theta = np.tile(THETA_GLOBAL, (self.n_zones, 1))
            self.P = np.tile(np.diag(P0_DIAG), (self.n_zones, 1, 1))
            if self.room_cells is not None and self.ext_cells is not None:
                s = 1.0 - 0.65 * _clip((T_o0 - 278.0) / 15.0, 0.0, 1.0)
                large = self.room_cells > 50.0
                if np.any(large):
                    ni = self.room_cells[large]
                    ei = self.ext_cells[large]
                    self.theta[large, 0] = np.clip(1.1 * ei / ni, 0.0, 0.05)
                    self.theta[large, 1] = np.clip(s * 1000.0 / ni, 0.01, 0.5)
            self.initialized = True

        def _unpack_obs(self, obs: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, float, np.ndarray, int, int, int]:
            obs_f = np.asarray(obs, dtype=np.float64).ravel()
            y = obs_f[self._zone_temp_obs_arr].copy()
            if self.zone_temp_norm is not None:
                mean_t, std_t = self.zone_temp_norm
                y = y * std_t + mean_t
            F_max = obs_f[self._zone_fmax_obs_arr].copy()
            if self.zone_fmax_norm is not None:
                mean_f, std_f = self.zone_fmax_norm
                F_max = F_max * std_f + mean_f
            F_max = np.maximum(F_max, 0.0001)
            T_o_ahu = obs_f[self._ahu_oa_obs_arr].copy()
            for a, norm_p in enumerate(self.ahu_oa_norm):
                if norm_p is not None:
                    T_o_ahu[a] = T_o_ahu[a] * norm_p[1] + norm_p[0]
            T_o_mean = float(np.mean(T_o_ahu))
            T_w = float(obs_f[self.hw_temp_obs_idx])
            if self.hw_temp_norm is not None:
                T_w = T_w * self.hw_temp_norm[1] + self.hw_temp_norm[0]
            T_w = max(T_w, T_WATER_MIN_FLOOR)
            occ_val = float(obs_f[self.occ_obs_idx])
            if self.occ_norm is not None:
                occ_val = occ_val * self.occ_norm[1] + self.occ_norm[0]
            occ = max(0, int(round(occ_val)))
            hod_phase = _cyclic_to_unit_phase(float(obs_f[self.hod_sin_idx]), float(obs_f[self.hod_cos_idx]))
            step_of_day = int(round(hod_phase * STEPS_PER_DAY)) % STEPS_PER_DAY
            dow_phase = _cyclic_to_unit_phase(float(obs_f[self.dow_sin_idx]), float(obs_f[self.dow_cos_idx]))
            dow = int(round(dow_phase * 7.0)) % 7
            return (y, T_o_mean, T_o_ahu, T_w, F_max, occ, step_of_day, dow)

        def _steps_to_next_weekday_start(self, step_of_day: int, dow: int) -> int:
            if dow < 5 and step_of_day < self.start_step:
                return self.start_step - step_of_day
            days_ahead = 1
            while (dow + days_ahead) % 7 >= 5:
                days_ahead += 1
            return days_ahead * STEPS_PER_DAY + self.start_step - step_of_day

        def _update_daily_state(self, step_of_day: int, dow: int, occ: int, T_o: float) -> Tuple[bool, bool, bool, bool, int]:
            """Return (occupied, in_sched, in_evening_trim, is_cooling_day, S_k)."""
            new_day = self.prev_step_of_day is not None and (step_of_day < self.prev_step_of_day or dow != self.prev_dow)
            if new_day:
                if not self.enable_schedule_refined or self.had_occ_today:
                    self.occ_steps_cool_prev = self.occ_steps_cool_today
                self.max_oa_prev = self.max_oa_today
                self.occ_steps_cool_today = 0
                self.max_oa_today = -1000000000.0
                self.seen_occ_today = False
                self.is_holiday_today = False
                self.day_ended_today = False
                self.had_occ_today = False
            self.prev_step_of_day = step_of_day
            self.prev_dow = dow
            self.max_oa_today = max(self.max_oa_today, T_o)
            t_hours = step_of_day / float(STEPS_PER_HOUR)
            is_weekday = dow < 5
            S_k = self._steps_to_next_weekday_start(step_of_day, dow)
            if occ > 0:
                self.max_occ_seen = max(self.max_occ_seen, occ)
            eff_holiday_wait = self.holiday_wait_h
            if self.enable_schedule_refined and self.max_occ_seen >= 12 and (not self.holiday_short_disabled):
                k_req = math.ceil(math.log(0.0002) / (self.max_occ_seen * math.log(35.0 / 36.0)))
                eff_holiday_wait = min(self.holiday_wait_h, k_req / float(STEPS_PER_HOUR))
            if self.enable_schedule_refined and is_weekday and (occ > 0) and (not self.seen_occ_today) and (self.morning_start_hour + eff_holiday_wait < t_hours < 12.0):
                self.holiday_short_disabled = True
            if occ > 0:
                self.seen_occ_today = True
                self.had_occ_today = True
                self.is_holiday_today = False
            if is_weekday and (not self.seen_occ_today) and (self.morning_start_hour + eff_holiday_wait <= t_hours < 12.0) and (occ == 0):
                self.is_holiday_today = True
            if is_weekday and t_hours >= 13.0 and (occ == 0):
                self.day_ended_today = True
            in_evening_trim = is_weekday and (step_of_day == self.end_step - 1 or step_of_day == self.end_step)
            occ_effective = occ
            if self.enable_schedule_refined and is_weekday and (self.end_step <= step_of_day <= self.end_step + 6):
                occ_effective = 0
            in_sched = is_weekday and self.start_step <= step_of_day < self.end_step
            occupied = in_sched and (not self.is_holiday_today) and (not self.day_ended_today) or occ_effective > 0
            if in_evening_trim:
                occupied = False
            is_cooling_day = self.occ_steps_cool_prev >= 12 or self.max_oa_prev > 295.0 or self.max_oa_today > 295.0
            return (occupied, in_sched, in_evening_trim, is_cooling_day, S_k)

        def _build_phi(self, x: np.ndarray, m: np.ndarray, Q: np.ndarray, T_o: float, c_flag: float) -> np.ndarray:
            x_bar = float(np.mean(x))
            phi = np.empty((self.n_zones, 6), dtype=np.float64)
            phi[:, 0] = T_o - x
            phi[:, 1] = Q
            phi[:, 2] = m - x
            phi[:, 3] = x_bar - x
            phi[:, 4] = c_flag
            phi[:, 5] = 1.0
            return phi

        def _update_online_model(self, y: np.ndarray) -> None:
            if self.prev_y is None or self.cmd_C_km2 is None or self.cmd_Td_km2 is None:
                return
            if self.prev_m is None or self.T_o_km2 is None or self.c_flag_km2 is None:
                return
            dy = y - self.prev_y
            Q_km2 = self.cmd_C_km2 * (self.cmd_Td_km2 - self.prev_y) / 1000.0
            phi = self._build_phi(self.prev_y, self.prev_m, Q_km2, self.T_o_km2, self.c_flag_km2)
            valid = np.isfinite(dy) & (np.abs(dy) < 3.0) & np.all(np.isfinite(phi), axis=1)
            if not np.any(valid):
                return
            pred = np.einsum('ij,ij->i', self.theta, phi)
            res = dy - pred
            self.d[valid] += 1.0 / self.tau_d * np.clip(res[valid] - self.d[valid], -0.5, 0.5)
            if not self.freeze_rls:
                lam = self.rls_lambda
                P_v = self.P[valid]
                phi_v = phi[valid]
                Pphi = np.einsum('ijk,ik->ij', P_v, phi_v)
                denom = lam + np.einsum('ij,ij->i', phi_v, Pphi)
                good = denom > 1e-12
                if not np.any(good):
                    return
                idx_upd = np.flatnonzero(valid)[good]
                P_g = P_v[good]
                Pphi_g = Pphi[good]
                g = Pphi_g / denom[good, None]
                err = np.clip(res[idx_upd], -0.5, 0.5)
                self.theta[idx_upd] += g * err[:, None]
                P_new = (P_g - np.einsum('ij,ik->ijk', g, Pphi_g)) / lam
                tr = np.einsum('ijj->i', P_new)
                over = tr > 1.0
                if np.any(over):
                    P_new[over] /= tr[over, None, None]
                self.P[idx_upd] = P_new
                self.theta[idx_upd, :4] = np.clip(self.theta[idx_upd, :4], THETA_BOUNDS_LO, THETA_BOUNDS_HI)

        def _estimate_current_state(self, y: np.ndarray, d_active: np.ndarray) -> np.ndarray:
            if self.cmd_C_km1 is None or self.cmd_Td_km1 is None or self.T_o_km1 is None or (self.c_flag_km1 is None):
                return y.copy()
            Q_km1 = self.cmd_C_km1 * (self.cmd_Td_km1 - y) / 1000.0
            phi = self._build_phi(y, self.m, Q_km1, self.T_o_km1, self.c_flag_km1)
            dx = np.einsum('ij,ij->i', self.theta, phi)
            return y + dx + d_active

        def _rollout(self, x0: np.ndarray, m0: np.ndarray, Q_val: float, steps: int, T_o: float, c_flag: float, apply_from_step: int=0) -> np.ndarray:
            x = x0.copy()
            m = m0.copy()
            th0 = self.theta[:, 0]
            th1 = self.theta[:, 1]
            th2 = self.theta[:, 2]
            th3 = self.theta[:, 3]
            bias = self.theta[:, 4] * c_flag + self.theta[:, 5]
            inv_slab = 1.0 / self.slab_tau
            for step in range(steps):
                q = Q_val if step >= apply_from_step else 0.0
                x_bar = float(np.mean(x))
                dx = th0 * (T_o - x) + th1 * q + th2 * (m - x) + th3 * (x_bar - x) + bias
                x += dx
                m += (x - m) * inv_slab
            return x

        def _compute_zone_capacities(self, x_hat: np.ndarray, T_o_ahu: np.ndarray, T_w: float, C_full: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            Q_h = np.zeros(self.n_zones, dtype=np.float64)
            Q_c = np.zeros(self.n_zones, dtype=np.float64)
            for a, z_arr in enumerate(self._ahu_z_arrs):
                if z_arr.size == 0:
                    continue
                xz = x_hat[z_arr]
                cf = C_full[z_arr]
                T_ret = float(np.mean(xz))
                T_mix = RECIRC_MAX * T_ret + (1.0 - RECIRC_MAX) * float(T_o_ahu[a])
                T_s_heat = min(T_mix, T_SUPPLY_MAX)
                T_s_cool = min(285.0, T_mix)
                c_kink = C_W_MAX * max(T_w - T_s_heat, 0.0) / max(T_DISCHARGE_MAX - T_s_heat, 0.5)
                c_star = np.minimum(cf, c_kink)
                ratio = np.divide(C_W_MAX, c_star, out=np.ones_like(c_star), where=c_star > 1e-09)
                t_d = np.minimum(T_DISCHARGE_MAX, T_s_heat + np.minimum(1.0, ratio) * (T_w - T_s_heat))
                Q_h[z_arr] = np.where(c_star > 1e-09, c_star * np.maximum(t_d - xz, 0.0) / 1000.0, 0.0)
                Q_c[z_arr] = cf * np.maximum(xz - T_s_cool, 0.0) / 1000.0
            return (Q_h, Q_c)

        def _plan_heat_intervals(self, x_hat: np.ndarray, d_active: np.ndarray, T_o: float, c_flag: float, occupied: bool, S_k: int, Q_h: np.ndarray, Q_c: np.ndarray, step_of_day: int) -> Tuple[np.ndarray, np.ndarray]:
            m_lo = self.margin_lo
            m_hi = self.margin_hi
            if self.enable_schedule_refined:
                hr = step_of_day // STEPS_PER_HOUR
                if hr >= 9:
                    m_hi = 0.12
                if self.schedule_refined_adaptive_heat_margin:
                    if occupied:
                        min_slack = float(np.min(x_hat - self.t_lo))
                        self.hourly_heat_margin[hr] = _clip(self.hourly_heat_margin[hr] + 0.05 * (self.margin_lo - min_slack), 0.12, self.margin_lo)
                    m_lo = min(self.margin_lo, float(self.hourly_heat_margin[hr]))
                m_lo = max(m_lo, self.prev_margin_lo - 0.02)
                m_hi = max(m_hi, self.prev_margin_hi - 0.02)
                self.prev_margin_lo = m_lo
                self.prev_margin_hi = m_hi
            L = self.t_lo + m_lo
            U = self.t_hi - m_hi
            H = self.horizon
            x_free = self._rollout(x_hat, self.m, 0.0, H, T_o, c_flag)
            x_unit = self._rollout(x_hat, self.m, 1.0, H, T_o, c_flag)
            G = np.maximum(x_unit - x_free, 0.0001)
            x_tilde = x_free + H * d_active
            if occupied or 0 < S_k <= self.opt_start_lead:
                q_lo = (L - x_tilde) / G
                q_hi = (U - x_tilde) / G
            else:
                q_lo = np.full(self.n_zones, -np.inf, dtype=np.float64)
                q_hi = np.full(self.n_zones, np.inf, dtype=np.float64)
                if self.frost_target_k is not None:
                    q_lo = np.maximum(q_lo, (self.frost_target_k + 0.5 - x_tilde) / G)
                if self.enable_schedule_refined and 0 < S_k <= 36 and (T_o < 253.15):
                    q_lo = np.maximum(q_lo, (L - 8.5 - x_tilde) / G)
                if self.opt_start_lead < S_k < 432:
                    if self.step_count - self._opt_cache_step >= 3:
                        n_steps = min(S_k, 192)
                        x_n0 = self._rollout(x_hat, self.m, 0.0, n_steps, T_o, 0.0)
                        x_n1 = self._rollout(x_hat, self.m, 1.0, n_steps, T_o, 0.0, apply_from_step=self.opt_start_lead)
                        u = np.maximum(x_n1 - x_n0, 1e-06)
                        self._opt_heat_flags = x_n0 + self.kappa * u * Q_h < L
                        self._opt_cool_flags = x_n0 - self.kappa * u * Q_c > U
                        self._opt_cache_step = self.step_count
                    heat_cmd_scale = self.kappa if self.enable_schedule_refined else 1.0
                    q_lo = np.where(self._opt_heat_flags, np.maximum(q_lo, heat_cmd_scale * Q_h), q_lo)
                    cool_only = self._opt_cool_flags & ~self._opt_heat_flags
                    q_hi = np.where(cool_only, np.minimum(q_hi, -Q_c), q_hi)
            fin_lo = np.isfinite(q_lo)
            fin_hi = np.isfinite(q_hi)
            q_lo = np.where(fin_lo, np.clip(q_lo, -Q_c, Q_h), q_lo)
            q_hi = np.where(fin_hi, np.clip(q_hi, -Q_c, Q_h), q_hi)
            q_hi = np.maximum(q_hi, q_lo)
            self._current_L = L
            return (q_lo, q_hi)

        def _solve_ahu_vectorized(self, xz: np.ndarray, ql: np.ndarray, qh: np.ndarray, cf: np.ndarray, T_ret: float, T_o_a: float, T_w: float, T_sp_arr: np.ndarray, r_arr: np.ndarray, heating_only_cold_mix: bool=False, L_band: float=294.283) -> Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            T_mix = r_arr * T_ret + (1.0 - r_arr) * T_o_a
            T_s = np.minimum(T_mix, T_sp_arr)
            T_s_2d = T_s[:, None]
            c_kink = (C_W_MAX * np.maximum(T_w - T_s, 0.0) / np.maximum(T_DISCHARGE_MAX - T_s, 0.5))[:, None]
            xz_2d = xz[None, :]
            ql_2d = ql[None, :]
            qh_2d = qh[None, :]
            cf_2d = cf[None, :]
            cool_mask = (qh_2d < 0.0) & (xz_2d > T_s_2d + 0.2)
            heat_mask = ~cool_mask & (ql_2d > 0.0)
            denom_cool = np.where(cool_mask, xz_2d - T_s_2d, 1.0)
            cw_cool = np.minimum(cf_2d, -1000.0 * qh_2d / denom_cool)
            cw_heat = np.minimum(np.minimum(cf_2d, 1000.0 * ql_2d / np.maximum(T_DISCHARGE_MAX - xz_2d, 0.5)), c_kink)
            C_want = np.where(cool_mask, cw_cool, np.where(heat_mask, cw_heat, 0.0))
            max_ratio = np.max(C_want / np.maximum(cf_2d, 1e-06), axis=1)
            P = np.clip(P_STATIC_MAX * max_ratio ** 2, P_STATIC_MIN, P_STATIC_MAX)
            c_hat = cf_2d * np.sqrt(P / P_STATIC_MAX)[:, None]
            C_deliv = np.clip(C_want, DAMPER_MIN * c_hat, c_hat)
            dampers = np.clip(C_deliv / np.maximum(c_hat, 1e-09), DAMPER_MIN, 1.0)
            q_supply = C_deliv * (T_s_2d - xz_2d) / 1000.0
            need_reheat = q_supply < ql_2d
            t_req = np.where(need_reheat, np.minimum(xz_2d + 1000.0 * ql_2d / np.maximum(C_deliv, 1e-06), T_DISCHARGE_MAX), T_s_2d)
            if heating_only_cold_mix:
                cold_min = (dampers <= DAMPER_MIN + 0.001) & (T_s_2d < L_band + 0.5)
                t_req = np.where(cold_min, np.maximum(t_req, min(L_band + 0.5, T_DISCHARGE_MAX)), t_req)
                need_reheat = need_reheat | cold_min
            active_rh = need_reheat & (t_req > T_s_2d)
            eps = np.where(active_rh, np.clip((t_req - T_s_2d) / np.maximum(T_w - T_s_2d, 1e-06), 0.0, 1.0), 0.0)
            C_w = eps * C_deliv
            T_d = T_s_2d + eps * (T_w - T_s_2d)
            reheat_power = np.sum(C_deliv * np.maximum(T_d - T_s_2d, 0.0), axis=1)
            q_deliv = C_deliv * (T_d - xz_2d) / 1000.0
            overheat_pen = np.sum(np.where(np.isfinite(qh_2d), np.maximum(q_deliv - qh_2d, 0.0), 0.0), axis=1)
            V = np.sum(C_deliv, axis=1) / RHO_AIR_CP
            fan_power = V * P * (2.0 - r_arr) / 0.9
            chiller_power = RHO_AIR_CP * V * np.maximum(T_mix - T_s, 0.0) / 3.5
            J = 2.0 * (fan_power + chiller_power) + reheat_power + 1000000.0 * overheat_pen
            best = int(np.argmin(J))
            return (float(T_sp_arr[best]), float(r_arr[best]), float(P[best]), dampers[best], C_deliv[best], C_w[best], T_d[best])

        def get_action(self, obs: np.ndarray) -> Dict[str, np.ndarray]:
            y, T_o_mean, T_o_ahu, T_w, F_max, occ, step_of_day, dow = self._unpack_obs(obs)
            if not self.initialized:
                self._initialize_models(y, T_o_mean)
            self._update_online_model(y)
            if self.step_count > 0:
                fin_y = np.isfinite(y)
                self.m[fin_y] += (y[fin_y] - self.m[fin_y]) / self.slab_tau
            occupied, in_sched, in_evening_trim, is_cooling_day, S_k = self._update_daily_state(step_of_day, dow, occ, T_o_mean)
            c_flag = 1.0 if in_sched else 0.0
            d_is_active = occupied or 0 < S_k <= 24
            if d_is_active:
                d_active = self.d.copy()
            else:
                if self.reset_d_when_inactive:
                    self.d.fill(0.0)
                d_active = np.zeros(self.n_zones, dtype=np.float64)
            x_hat = self._estimate_current_state(y, d_active)
            C_full = RHO_AIR_CP * F_max
            Q_h, Q_c = self._compute_zone_capacities(x_hat, T_o_ahu, T_w, C_full)
            q_lo, q_hi = self._plan_heat_intervals(x_hat, d_active, T_o_mean, c_flag, occupied, S_k, Q_h, Q_c, step_of_day)
            ahu_on = np.zeros(self.n_ahus, dtype=np.int32)
            ahu_tsp = np.full(self.n_ahus, T_SUPPLY_MAX, dtype=np.float64)
            ahu_press = np.zeros(self.n_ahus, dtype=np.float64)
            ahu_recirc = np.zeros(self.n_ahus, dtype=np.float64)
            vav_dampers = np.zeros(self.n_zones, dtype=np.float64)
            vav_Cw = np.zeros(self.n_zones, dtype=np.float64)
            cmd_C = np.zeros(self.n_zones, dtype=np.float64)
            cmd_Td = x_hat.copy()
            any_cool_sp_below_304 = False
            L_band = getattr(self, '_current_L', self.t_lo + self.margin_lo)
            sp_grid_cool = self._schedule_refined_sp_grid if self.enable_schedule_refined else self._thermal_interval_sp_grid
            for a, z_arr in enumerate(self._ahu_z_arrs):
                if z_arr.size == 0:
                    continue
                T_o_a = float(T_o_ahu[a])
                xz = x_hat[z_arr]
                ql = q_lo[z_arr]
                qh = q_hi[z_arr]
                cf = C_full[z_arr]
                T_ret = float(np.mean(xz))
                needs_action = not in_evening_trim and bool(np.any((ql > 0.0) | (qh < 0.0)))
                if needs_action:
                    ahu_on[a] = 1
                    has_cooling = bool(np.any(qh < 0.0))
                    if not has_cooling:
                        cold_mix_fix = self.enable_schedule_refined and T_o_mean < 268.15
                        best_tsp, best_r, best_P, dmps, c_del, cw_loc, td_loc = self._solve_ahu_vectorized(xz, ql, qh, cf, T_ret, T_o_a, T_w, np.array([T_SUPPLY_MAX], dtype=np.float64), np.array([RECIRC_MAX], dtype=np.float64), heating_only_cold_mix=cold_mix_fix, L_band=L_band)
                    else:
                        if T_o_a < T_ret - 1.0:
                            r_arr = np.clip(1.0 - (T_ret - sp_grid_cool) / max(T_ret - T_o_a, 1e-06), 0.0, RECIRC_MAX)
                        else:
                            r_arr = np.full_like(sp_grid_cool, RECIRC_MAX)
                        best_tsp, best_r, best_P, dmps, c_del, cw_loc, td_loc = self._solve_ahu_vectorized(xz, ql, qh, cf, T_ret, T_o_a, T_w, sp_grid_cool, r_arr)
                    ahu_tsp[a] = best_tsp
                    ahu_recirc[a] = best_r
                    ahu_press[a] = best_P
                    vav_dampers[z_arr] = dmps
                    vav_Cw[z_arr] = cw_loc
                    cmd_C[z_arr] = c_del
                    cmd_Td[z_arr] = td_loc
                    if occupied and best_tsp < 304.0:
                        any_cool_sp_below_304 = True
                elif not in_evening_trim and (not occupied) and is_cooling_day and (0 < S_k <= self.nf_window_steps):
                    y_ahu = y[z_arr]
                    T_ret_obs = float(np.mean(y_ahu))
                    if T_o_a <= T_ret_obs - self.nf_oa_margin and float(np.max(y_ahu)) >= self.t_lo + self.nf_target_offset + 0.3 and (float(np.min(y_ahu)) >= self.t_lo + 0.6):
                        ahu_on[a] = 1
                        ahu_tsp[a] = T_SUPPLY_MAX
                        ahu_press[a] = P_STATIC_MIN
                        r_nf = _clip((289.0 - T_o_a) / max(T_ret_obs - T_o_a, 1e-06), 0.0, RECIRC_MAX) if T_o_a < 289.0 else 0.0
                        ahu_recirc[a] = r_nf
                        T_mix_nf = r_nf * T_ret_obs + (1.0 - r_nf) * T_o_a
                        sqrt_nf = math.sqrt(P_STATIC_MIN / P_STATIC_MAX)
                        dmps = np.where(y_ahu > self.t_lo + self.nf_target_offset + 0.2, 1.0, DAMPER_MIN)
                        vav_dampers[z_arr] = dmps
                        vav_Cw[z_arr] = 0.0
                        cmd_C[z_arr] = cf * dmps * sqrt_nf
                        cmd_Td[z_arr] = T_mix_nf
            if any_cool_sp_below_304:
                self.occ_steps_cool_today += 1
            max_Cw = float(np.max(vav_Cw)) if self.n_zones > 0 else 0.0
            if not in_evening_trim and max_Cw > 1e-09:
                pump_on = 1
                dp_pump = _clip((1.05 * max_Cw / W_VALVE) ** 2, DP_PUMP_MIN, DP_PUMP_MAX)
                vav_valves = np.clip(vav_Cw / (W_VALVE * math.sqrt(dp_pump)), 0.0, 1.0)
                self.pump_off_steps = 0
            else:
                pump_on = 0
                dp_pump = 0.0
                vav_valves = np.zeros(self.n_zones, dtype=np.float64)
                self.pump_off_steps += 1
            boiler_drop_low = self.enable_schedule_refined and pump_on == 0 and (self.pump_off_steps >= STEPS_PER_DAY) and (T_o_mean > 288.15)
            self.prev_y = y.copy()
            self.prev_m = self.m.copy()
            self.T_o_km2 = self.T_o_km1
            self.T_o_km1 = T_o_mean
            self.c_flag_km2 = self.c_flag_km1
            self.c_flag_km1 = c_flag
            self.cmd_C_km2 = self.cmd_C_km1
            self.cmd_Td_km2 = self.cmd_Td_km1
            self.cmd_C_km1 = cmd_C.copy()
            self.cmd_Td_km1 = cmd_Td.copy()
            self.step_count += 1
            discrete_action = np.zeros(self.n_discrete, dtype=np.int32)
            for a in range(self.n_ahus):
                discrete_action[self.ahu_disc_idx[a]] = ahu_on[a]
            discrete_action[self.pump_disc_idx] = pump_on
            cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
            for a in range(self.n_ahus):
                cont[self.ahu_tsp_idx[a]] = np.float32(_normalize_action(float(ahu_tsp[a]), self.ahu_tsp_norm[a]))
                cont[self.ahu_press_idx[a]] = np.float32(_normalize_action(float(ahu_press[a]), self.ahu_press_norm[a]))
                cont[self.ahu_recirc_idx[a]] = np.float32(_normalize_action(float(ahu_recirc[a]), self.ahu_recirc_norm[a]))
            if boiler_drop_low:
                cont[self.boiler_tsp_idx] = np.float32(_normalize_action(310.0, self.boiler_tsp_norm))
            else:
                cont[self.boiler_tsp_idx] = np.float32(self.boiler_tsp_norm['max_normalized_value'])
            cont[self.pump_dp_idx] = np.float32(_normalize_action(dp_pump, self.pump_dp_norm))
            for z in range(self.n_zones):
                cont[self.vav_damper_idx[z]] = np.float32(_normalize_action(float(vav_dampers[z]), self.damper_norm))
                cont[self.vav_valve_idx[z]] = np.float32(_normalize_action(float(vav_valves[z]), self.valve_norm))
            return {'discrete_action': discrete_action, 'continuous_action': cont}

    TransferPolicy = AdaptiveRLSHVACPolicy


    # Original control stage 2
    POLICY_VERSION = 'thermal_interval'

    FROST_TARGET_C = None

    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """Adapt AdaptiveRLSHVACPolicy to the official Kaggle evaluation Policy base."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._controller = AdaptiveRLSHVACPolicy(building_meta_data, action_spec, version=POLICY_VERSION, frost_target_c=FROST_TARGET_C)

        def get_action(self, obs):
            return self._controller.get_action(obs)

    return SubmissionPolicy

AdaptiveRlsPolicyImplementation = _build_adaptive_rls()


# ===== dual_hysteresis: direct implementation =====
def _build_dual_hysteresis():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action

    COOLING_MODE = 'state'

    _CoolingParent = ThermalIntervalPolicy

    class StateCoolingPolicy(_CoolingParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.cool_margin = None
            self.stable = None
            self.hysteresis_retained = 0
            self.errors = []
            self.pending_forecasts = []
            self.changed_zone_steps = 0
            self.first_intervention = None
            prepare, finish = (self.core.prepare, self.core.finish)

            def cooling_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                sensed = ctx['state']['temperature']
                if self.cool_margin is None:
                    self.cool_margin = np.full(len(sensed), HIGH_MARGIN)
                    self.stable = np.zeros(len(sensed), dtype=int)
                    self.cool_latched = np.zeros(len(sensed), dtype=bool)
                    self.heat_latched = np.zeros(len(sensed), dtype=bool)
                for due, prediction in self.pending_forecasts:
                    if due == self.decisions and occupied:
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if not (occupied and hour >= self.schedule.morning + 3 and (len(self.errors) >= 24)):
                    self.cool_latched[:] = False
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        entry = (self.stable >= 12) & (model.accepted_updates >= 200)
                        safe = (np.minimum(sensed, current) >= low + 0.02) & (np.maximum(sensed, current) <= high - 0.02)
                        self.cool_latched = (self.cool_latched | entry) & safe
                        ready = self.cool_latched
                        self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                        target[ready] = np.clip(risk[ready] + 0.04, 0.12, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

    class DualRiskPolicy(_DualParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.heat_margin = None
            self.heating_changes = 0
            self.first_heating_change = None
            prepare = self.core.prepare

            def dual_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                if self.heat_margin is None:
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                if not (occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 2 and (len(self.errors) >= 24)):
                    self.heat_latched[:] = False
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 2 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    entry = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    _, high = self.core.interface.meta['comfort_temp_window']
                    safe = (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.02) & (np.maximum(ctx['current'], ctx['state']['temperature']) <= high - 0.02)
                    self.heat_latched = (self.heat_latched | entry) & safe
                    ready = self.heat_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(2 * risk[ready] + 0.04, 0.1, 0.3)
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

DualHysteresisPolicyImplementation = _build_dual_hysteresis()


# ===== thermal_interval_tuned: direct implementation =====
def _build_thermal_interval_tuned():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

ThermalIntervalTunedPolicyImplementation = _build_thermal_interval_tuned()


# ===== state_cooling: direct implementation =====
def _build_state_cooling():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action

    COOLING_MODE = 'state'

    _CoolingParent = ThermalIntervalPolicy

    class StateCoolingPolicy(_CoolingParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.cool_margin = None
            self.stable = None
            self.errors = []
            self.pending_forecasts = []
            self.changed_zone_steps = 0
            self.first_intervention = None
            prepare, finish = (self.core.prepare, self.core.finish)

            def cooling_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                sensed = ctx['state']['temperature']
                if self.cool_margin is None:
                    self.cool_margin = np.full(len(sensed), HIGH_MARGIN)
                    self.stable = np.zeros(len(sensed), dtype=int)
                for due, prediction in self.pending_forecasts:
                    if due == self.decisions and occupied:
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        ready = (self.stable >= 12) & (model.accepted_updates >= 200)
                        target[ready] = np.clip(risk[ready] + 0.04, 0.12, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

StateCoolingPolicyImplementation = _build_state_cooling()


# ===== adaptive_mpc: direct implementation =====
def _build_adaptive_mpc():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    from collections.abc import Mapping

    from typing import Any

    import numpy as np

    class TransferPolicy:
        """Beginner-friendly per-zone proportional HVAC controller.

        A 2 K excursion requests full airflow/reheat; fan pressure follows the
        largest zone request. These are initial tuning choices, not fitted values.
        """
        name = 'transfer'
        FULL_DEMAND_K = 2.0
        COOLING_SUPPLY_K = 290.0

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
            """Set up whatever your policy needs, once per building.

            Args:
                building_meta_data: Action indices, observation field names,
                    zone-to-AHU assignment, floor plan, comfort schedule and
                    normalisation constants for this building. Build any index
                    tables here, not in ``get_action`` -- this runs once, that runs
                    8640 times.
                action_spec: The hybrid action spec for this building.
            """
            self.metadata = building_meta_data
            self.action_spec = action_spec
            self.n_discrete = int(building_meta_data['n_discrete_action'])
            self.n_continuous = int(building_meta_data['n_continuous_action'])
            self.num_ahus = len(building_meta_data['temp_indices'])
            self.fields = {name: i for i, name in enumerate(building_meta_data['observation_field_names'])}
            self.obs_normalizers = building_meta_data['observation_normalization_metadata']
            self.action_normalizers = building_meta_data['action_normalization_metadata']
            self.controllers = []
            ahu_ids = sorted(building_meta_data['ahu_zone_assignments'], key=lambda name: int(name.rsplit('_', 1)[-1]))
            if len(ahu_ids) != self.num_ahus:
                raise ValueError('AHU assignments and action indices disagree')
            for i, ahu_id in enumerate(ahu_ids):
                zones = []
                for room in building_meta_data['ahu_zone_assignments'][ahu_id]:
                    vav_id = room.replace('room_', 'VAV_')
                    sensors = {}
                    for measurement in ('zone_air_temperature_sensor', 'zone_air_heating_temperature_setpoint_sensor', 'zone_air_cooling_temperature_setpoint_sensor'):
                        sensors[measurement] = self.fields[f'{vav_id}_{measurement}']
                    zones.append((sensors, building_meta_data['zone_action_indices'][vav_id]))
                self.controllers.append((i, ahu_id, zones))

        def _read(self, obs, sensors, measurement):
            """Undo only this measurement's normalization (unlisted fields are raw)."""
            value = float(obs[sensors[measurement]])
            norm = self.obs_normalizers.get(measurement)
            if norm is not None:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite observation: {measurement}')
            return value

        def _normalize(self, setpoint, native_value):
            """Map physical units to the action interval using supplied metadata."""
            norm = self.action_normalizers[setpoint]
            fraction = np.clip((native_value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value']), 0.0, 1.0)
            return float(norm['min_normalized_value'] + fraction * (norm['max_normalized_value'] - norm['min_normalized_value']))

        def _supply_air_target(self, cooling_need: float) -> float:
            """V2: let dampers/pressure regulate demand while cooling air stays fixed.

            This is a setpoint, not a guarantee of actual supply temperature: the
            AHU can only cool, and mixed air may already be colder than the target.
            """
            return self.COOLING_SUPPLY_K if cooling_need > 0.0 else 305.0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            """Return one action for the current observation.

            Args:
                obs: Flat observation vector for this building.

            Returns:
                ``{"continuous_action": float32 (3K+2+2V,),
                   "discrete_action": int32 (K+1,)}``
            """
            continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
            discrete = np.zeros(self.n_discrete, dtype=np.int32)
            largest_heating_need = 0.0
            for i, ahu_id, zones in self.controllers:
                heating_need = cooling_need = 0.0
                for sensors, actions in zones:
                    temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                    low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                    high = self._read(obs, sensors, 'zone_air_cooling_temperature_setpoint_sensor')
                    if high <= low:
                        raise ValueError('Zone comfort band must have low < high')
                    heat = max(low - temperature, 0.0)
                    cool = max(temperature - high, 0.0)
                    heating_need = max(heating_need, heat)
                    cooling_need = max(cooling_need, cool)
                    damper = min(max(heat, cool) / self.FULL_DEMAND_K, 1.0)
                    reheat = min(heat / self.FULL_DEMAND_K, 1.0)
                    continuous[actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
                    continuous[actions['reheat_valve_percentage_command']] = self._normalize('reheat_valve_percentage_command', reheat)
                demand = max(heating_need, cooling_need)
                effort = min(demand / self.FULL_DEMAND_K, 1.0)
                discrete[i] = int(demand > 0.0)
                supply_kelvin = self._supply_air_target(cooling_need)
                continuous[self.metadata['temp_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_temperature_setpoint', supply_kelvin)
                continuous[self.metadata['pressure_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_static_pressure_setpoint', 2000.0 * effort)
                continuous[self.metadata['recirculation_indices'][i]] = self._normalize(f'{ahu_id}_recirculation_percentage_command', 0.7)
                largest_heating_need = max(largest_heating_need, heating_need)
            water_effort = min(largest_heating_need / self.FULL_DEMAND_K, 1.0)
            continuous[self.metadata['water_indices'][0]] = self._normalize('supply_water_temperature_setpoint', 310.0 + 40.0 * water_effort)
            continuous[self.metadata['pressure_indices'][-1]] = self._normalize('differential_pressure_setpoint', 20.0 if largest_heating_need > 0 else 0.0)
            discrete[-1] = int(largest_heating_need > 0.0)
            return {'continuous_action': continuous, 'discrete_action': discrete}

    class TransferPolicyV3(TransferPolicy):
        """Halve the physical damper request only in zones below their heat limit.

        The simulator still applies its ventilation floor. All other commands match
        V2 for the same observation; feedback can change them later in a rollout.
        """
        name = 'transfer_v3'
        HEATING_AIRFLOW_SCALE = 0.5

        def get_action(self, obs):
            action = super().get_action(obs)
            for _, _, zones in self.controllers:
                for sensors, actions in zones:
                    temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                    low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                    heat = max(low - temperature, 0.0)
                    if heat > 0.0:
                        damper = self.HEATING_AIRFLOW_SCALE * min(heat / self.FULL_DEMAND_K, 1.0)
                        action['continuous_action'][actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
            return action

    class TransferPolicyV4PressureOnly(TransferPolicyV3):
        """Ablation: V3 run decisions and V4 damper-based air pressure, no dwell."""
        name = 'transfer_v4_pressure'

        def get_action(self, obs):
            action = super().get_action(obs)
            norm = self.action_normalizers['supply_air_damper_percentage_command']
            for i, ahu_id, zones in self.controllers:
                max_damper = 0.0
                for _, indices in zones:
                    value = float(action['continuous_action'][indices['supply_air_damper_percentage_command']])
                    fraction = (value - norm['min_normalized_value']) / (norm['max_normalized_value'] - norm['min_normalized_value'])
                    physical = norm['min_native_value'] + fraction * (norm['max_native_value'] - norm['min_native_value'])
                    max_damper = max(max_damper, physical)
                pressure = max(200.0, 2000.0 * max_damper) if action['discrete_action'][i] else 0.0
                action['continuous_action'][self.metadata['pressure_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_static_pressure_setpoint', pressure)
            return action

    class TransferPolicyV5Tuned(TransferPolicyV4PressureOnly):
        """Unchanged V4 rules with three explicit, instance-local physical parameters."""
        name = 'transfer_v5_tuned'
        PARAMETER_LIMITS = {'HEATING_AIRFLOW_SCALE': (0.1, 1.0), 'FULL_DEMAND_K': (0.1, 10.0), 'COOLING_SUPPLY_K': (285.0, 295.0)}

        def __init__(self, building_meta_data, action_spec, parameters=None):
            parameters = {} if parameters is None else dict(parameters)
            unknown = set(parameters) - self.PARAMETER_LIMITS.keys()
            if unknown:
                raise ValueError(f'Unknown control parameters: {sorted(unknown)}')
            for name, value in parameters.items():
                low, high = self.PARAMETER_LIMITS[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or (not np.isfinite(value)) or (not low <= value <= high):
                    raise ValueError(f'{name} must be finite and inside [{low}, {high}]')
                setattr(self, name, float(value))
            super().__init__(building_meta_data, action_spec)

    class AdaptiveThermalModel:
        FEATURES = ('bias', 'outdoor_gap', 'slow_gap', 'building_gap', 'air_kw', 'reheat_proxy_kw', 'previous_delta')

        def __init__(self, metadata):
            self.meta = metadata
            self.names = metadata['observation_field_names']
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            self.zones = [room for ahu in self.ahus for room in metadata['ahu_zone_assignments'][ahu]]
            if len(set(self.zones)) != len(self.zones):
                raise ValueError('Prototype requires one AHU per zone')
            self.vavs = [room.replace('room_', 'VAV_') for room in self.zones]
            self.group = np.array([i for i, ahu in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][ahu]])
            self.n = len(self.zones)
            self.theta = np.zeros((self.n, len(self.FEATURES)))
            self.theta[:, 4:6] = 0.1
            self.cov = np.tile(np.eye(len(self.FEATURES)) * 10, (self.n, 1, 1))
            self.count = 0
            self.previous = self.slow = self.last_record = self.pending = None
            self.observed = False

        def _read(self, obs, device, measurement):
            name = f'{device}_{measurement}' if device else next((name for name in self.names if name.endswith('_' + measurement)))
            normalization_key = measurement
            if name not in self.indices:
                matches = [field for field in self.names if field.endswith('_' + name)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous public observation: {name}')
                normalization_key = name
                name = matches[0]
            value = float(obs[self.indices[name]])
            normalizer = self.meta['observation_normalization_metadata'].get(normalization_key)
            if normalizer:
                value = value * normalizer['sample_std'] + normalizer['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite observation: {name}')
            return value

        def _native(self, action, index, field):
            norm = self.meta['action_normalization_metadata'][field]
            v = float(action['continuous_action'][index])
            fraction = np.clip((v - norm['min_normalized_value']) / (norm['max_normalized_value'] - norm['min_normalized_value']), 0, 1)
            return norm['min_native_value'] + fraction * (norm['max_native_value'] - norm['min_native_value'])

        def _features(self, temp, record):
            flow = record['flow']
            supply = np.empty(self.n)
            for i in range(len(self.ahus)):
                members = self.group == i
                weights = flow[members]
                returned = np.average(temp[members], weights=weights) if weights.sum() > 0 else temp[members].mean()
                mixed = record['recirc'][i] * returned + (1 - record['recirc'][i]) * record['outside'][i]
                supply[members] = min(mixed, record['sat'][i])
            air = 1.2 * 1.006 * flow * (supply - temp)
            effectiveness = np.minimum(1, record['valve'] * np.sqrt(record['pump'] / 20) / np.maximum(flow, 0.05))
            lift = np.maximum(0, np.minimum(record['water'], 308.15) - supply)
            reheat = 1.2 * 1.006 * flow * effectiveness * lift
            x = np.column_stack([np.ones(self.n), (record['outside'][self.group] - temp) / 10, self.slow - temp, temp.mean() - temp, air, reheat, self.delta])
            return (x, {'flow_m3_s': flow.copy(), 'supply_k': supply, 'air_kw': air, 'reheat_proxy_kw': reheat})

        def _predict(self, temp, x):
            return temp + np.clip(np.einsum('ij,ij->i', self.theta, x), -8, 8)

        def observe(self, obs):
            if self.observed:
                raise RuntimeError('Commit one sent action before the next observation')
            obs = np.asarray(obs)
            if obs.shape != (len(self.names),):
                raise ValueError('Observation width mismatch')
            sensed = np.array([self._read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            if self.slow is None:
                self.slow = sensed.copy()
            self.delta = np.zeros(self.n) if self.previous is None else sensed - self.previous
            if self.pending is not None:
                x, base = self.pending
                error = sensed - base - np.einsum('ij,ij->i', self.theta, x)
                px = np.einsum('nij,nj->ni', self.cov, x)
                gain = px / (0.995 + np.einsum('ij,ij->i', x, px))[:, None]
                self.theta += gain * np.clip(error, -8, 8)[:, None]
                self.cov = (self.cov - np.einsum('ni,nj->nij', gain, px)) / 0.995
                self.cov = (self.cov + self.cov.transpose(0, 2, 1)) / 2
            self.obs = obs.copy()
            self.sensed = sensed
            if self.last_record is None:
                self.current = sensed.copy()
                self.pending = None
            else:
                x, _ = self._features(sensed, self.last_record)
                self.current = self._predict(sensed, x)
                self.pending = (x.copy(), sensed.copy())
            self.previous = sensed.copy()
            self.slow += (sensed - self.slow) / 36
            self.observed = True
            return self.current.copy()

        def _record(self, action):
            flow = np.empty(self.n)
            valve = np.empty(self.n)
            outside, sat, recirc = ([], [], [])
            for i, ahu in enumerate(self.ahus):
                outside.append(self._read(self.obs, ahu, 'outside_air_temperature_sensor'))
                sat.append(self._native(action, self.meta['temp_indices'][i], f'{ahu}_supply_air_temperature_setpoint'))
                recirc.append(np.clip(self._native(action, self.meta['recirculation_indices'][i], f'{ahu}_recirculation_percentage_command'), 0, 0.7))
                pressure = max(200, self._native(action, self.meta['pressure_indices'][i], f'{ahu}_supply_air_static_pressure_setpoint'))
                running = bool(action['discrete_action'][i])
                for j in np.flatnonzero(self.group == i):
                    indices = self.meta['zone_action_indices'][self.vavs[j]]
                    damper = self._native(action, indices['supply_air_damper_percentage_command'], 'supply_air_damper_percentage_command')
                    design_flow = self._read(self.obs, self.vavs[j], 'supply_air_flowrate_setpoint')
                    flow[j] = max(1e-05, max(0.1, damper) * design_flow * np.sqrt(pressure / 2000)) if running else 1e-05
                    valve[j] = self._native(action, indices['reheat_valve_percentage_command'], 'reheat_valve_percentage_command') if running else 0
            pump = max(0, self._native(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint')) if action['discrete_action'][-1] else 0
            return {'flow': flow, 'valve': valve, 'outside': np.array(outside), 'sat': np.array(sat), 'recirc': np.array(recirc), 'pump': pump, 'water': self._read(self.obs, None, 'supply_water_temperature_sensor')}

        def preview(self, action):
            if not self.observed:
                raise RuntimeError('Observe before preview')
            record = self._record(action)
            x, diagnostics = self._features(self.current, record)
            return (self._predict(self.current, x), diagnostics)

        def commit(self, action):
            if not self.observed:
                raise RuntimeError('Observe before commit')
            self.last_record = self._record(action)
            self.count += 1
            self.observed = False

    V5_PARAMETERS = {'HEATING_AIRFLOW_SCALE': 0.4, 'FULL_DEMAND_K': 2.75, 'COOLING_SUPPLY_K': 289.0}

    class GuardedThermalModel(AdaptiveThermalModel):

        def __init__(self, metadata):
            super().__init__(metadata)
            self.residual = np.ones(self.n)
            self.excitation = np.zeros((self.n, 2))
            self.input_mean = np.zeros((self.n, 2))
            self.updates = 0

        def _project(self):
            self.theta[:, 4] = np.clip(self.theta[:, 4], 0.002, 1.5)
            self.theta[:, 5] = np.clip(self.theta[:, 5], 0, 1.5)

        def _predict(self, temp, x):
            self._project()
            return super()._predict(temp, x)

        def observe(self, obs):
            if self.pending is not None:
                x, base = self.pending
                sensed = np.array([self._read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
                error = sensed - base - np.einsum('ij,ij->i', self.theta, x)
                self.residual = 0.95 * self.residual + 0.05 * np.minimum(np.abs(error), 8)
                difference = x[:, 4:6] - self.input_mean
                self.input_mean += 0.05 * difference
                self.excitation = 0.95 * (self.excitation + 0.05 * difference ** 2)
                self.updates += 1
            value = super().observe(obs)
            self._project()
            return value

        def reliable(self, members, heating):
            air = self.excitation[members, 0] > 0.0025
            heat = self.excitation[members, 1] > 0.0025
            return self.updates >= 48 and bool(np.all(self.residual[members] < 0.75)) and bool(np.all(air)) and (not heating or bool(np.all(heat)))

    class AdaptiveMPCPolicy:
        name = 'adaptive_mpc_step2b'
        DAMPERS = np.array([0.1, 0.25, 0.5, 0.75, 1.0])
        VALVES = np.array([0.0, 0.1, 0.3, 1.0])
        SATS = (285.0, 290.0, 305.0)
        PRESSURES = (600.0, 1500.0)
        ENERGY_WEIGHT = 0.002

        def __init__(self, metadata, action_spec):
            self.base = TransferPolicyV5Tuned(metadata, action_spec, V5_PARAMETERS)
            self.model = GuardedThermalModel(metadata)
            self.meta = metadata
            self.stats = {'decisions': 0, 'optimized_ahu_decisions': 0, 'fallback_ahu_decisions': 0, 'selected_off': 0}
            self.last_diagnostics = {}

        def _set(self, action, index, field, value):
            action['continuous_action'][index] = self.base._normalize(field, value)

        @staticmethod
        def _loss(temperature, low, high, energy):
            violation = np.maximum(low - temperature, 0) + np.maximum(temperature - high, 0)
            return violation ** 2 + AdaptiveMPCPolicy.ENERGY_WEIGHT * energy

        def _optimize_group(self, i, low, high, obs):
            m = self.model
            members = np.flatnonzero(m.group == i)
            temp = m.current[members]
            design = np.array([m._read(obs, m.vavs[j], 'supply_air_flowrate_setpoint') for j in members])
            outside = m._read(obs, m.ahus[i], 'outside_air_temperature_sensor')
            water = m._read(obs, None, 'supply_water_temperature_sensor')
            theta = m.theta[members]
            drift = theta[:, 0] + theta[:, 1] * (outside - temp) / 10 + theta[:, 2] * (m.slow[members] - temp) + theta[:, 3] * (m.current.mean() - temp) + theta[:, 6] * m.delta[members]
            off_prediction = temp + np.clip(drift, -8, 8)
            best = (float(self._loss(off_prediction, low, high, 0).sum()), False, 305.0, 0.0, np.zeros(len(members)), np.zeros(len(members)))
            damper, valve = np.meshgrid(self.DAMPERS, self.VALVES, indexing='ij')
            d, v = (damper.ravel(), valve.ravel())
            for sat in self.SATS:
                for pressure in self.PRESSURES:
                    flow = design[:, None] * d * np.sqrt(pressure / 2000)
                    returned = temp.mean()
                    chosen = None
                    for _ in range(2):
                        mixed = 0.7 * returned + 0.3 * outside
                        supply = min(mixed, sat)
                        air = 1.2 * 1.006 * flow * (supply - temp[:, None])
                        effect = np.minimum(1, v / np.maximum(flow, 0.05))
                        heat = 1.2 * 1.006 * flow * effect * max(0, min(water, 308.15) - supply)
                        prediction = temp[:, None] + np.clip(drift[:, None] + theta[:, 4, None] * air + theta[:, 5, None] * heat, -8, 8)
                        energy = flow * pressure / 650 + heat / 0.85 + 1.2 * 1.006 * flow * max(0, mixed - sat) / 3.5
                        cost = self._loss(prediction, low[:, None], high[:, None], energy)
                        chosen = np.argmin(cost, axis=1)
                        selected_flow = flow[np.arange(len(members)), chosen]
                        returned = np.average(temp, weights=selected_flow)
                    score = float(cost[np.arange(len(members)), chosen].sum())
                    if score < best[0]:
                        best = (score, True, sat, pressure, d[chosen], v[chosen])
            return (members, best)

        def get_action(self, obs):
            m = self.model
            m.observe(obs)
            action = self.base.get_action(obs)
            self.stats['decisions'] += 1
            optimized = False
            for i, ahu in enumerate(m.ahus):
                members = np.flatnonzero(m.group == i)
                low = np.array([m._read(obs, m.vavs[j], 'zone_air_heating_temperature_setpoint_sensor') for j in members])
                high = np.array([m._read(obs, m.vavs[j], 'zone_air_cooling_temperature_setpoint_sensor') for j in members])
                low, high = (low + 0.15, high - 0.15)
                heating = bool(np.any(m.current[members] < low))
                if not m.reliable(members, heating):
                    self.stats['fallback_ahu_decisions'] += 1
                    continue
                members, (_, running, sat, pressure, dampers, valves) = self._optimize_group(i, low, high, obs)
                self.stats['optimized_ahu_decisions'] += 1
                optimized = True
                self.stats['selected_off'] += int(not running)
                action['discrete_action'][i] = int(running)
                self._set(action, self.meta['temp_indices'][i], f'{ahu}_supply_air_temperature_setpoint', sat)
                self._set(action, self.meta['pressure_indices'][i], f'{ahu}_supply_air_static_pressure_setpoint', pressure)
                self._set(action, self.meta['recirculation_indices'][i], f'{ahu}_recirculation_percentage_command', 0.7)
                for j, damper, valve in zip(members, dampers, valves):
                    indices = self.meta['zone_action_indices'][m.vavs[j]]
                    self._set(action, indices['supply_air_damper_percentage_command'], 'supply_air_damper_percentage_command', damper)
                    self._set(action, indices['reheat_valve_percentage_command'], 'reheat_valve_percentage_command', valve)
            has_heat = any((action['discrete_action'][m.group[j]] and m._native(action, self.meta['zone_action_indices'][v]['reheat_valve_percentage_command'], 'reheat_valve_percentage_command') > 0 for j, v in enumerate(m.vavs)))
            if optimized:
                action['discrete_action'][-1] = int(has_heat)
                self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', 20 if has_heat else 0)
            if optimized and has_heat:
                target = m._native(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint')
                self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', max(330, target))
            prediction, detail = m.preview(action)
            self.last_diagnostics = {'max_residual_k': float(m.residual.max()), 'max_predicted_temperature_k': float(prediction.max()), 'max_estimated_flow_m3_s': float(detail['flow_m3_s'].max())}
            m.commit(action)
            return action


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """Adapt the unchanged local controller to the official policy base."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._controller = AdaptiveMPCPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            return self._controller.get_action(obs)

    return SubmissionPolicy

AdaptiveMpcPolicyImplementation = _build_adaptive_mpc()


# ===== thermal_interval: direct implementation =====
def _build_thermal_interval():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 7.28

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - 0.65 * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(1.1 * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + 0.283, model._vector(high) - 0.26)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + 0.979 <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + 0.752 * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - 0.752 * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= 44 and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - 3.3 or observed.max() < low + 1.08 or (observed.min() < low + 0.6):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + 0.98, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """Gateway contract guard around the unchanged frozen thermal_interval controller."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata. Inspect gateway normalization before submitting; do not silently guess its scale.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

ThermalIntervalPolicyImplementation = _build_thermal_interval()


# ===== aware: direct implementation =====
def _build_aware():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    OWN = {'sigma_margin': True}

    SIGMA_P = 0.8

    SIGMA_SMIN = 0.6

    SIGMA_SMAX = 1.6

    SIGMA_STEPS = 576

    SIGMA_WARMUP = 288

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)
            self.err_var = np.full(self.n, 0.05 ** 2)
            self.err_count = np.zeros(self.n)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if OWN['sigma_margin'] and active[i]:
                    innovation = np.clip(residual - self.disturbance[i], -0.5, 0.5)
                    self.err_count[i] += 1
                    self.err_var[i] += (innovation ** 2 - self.err_var[i]) / min(self.err_count[i], SIGMA_STEPS)
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def margin_scale(self):
            """Per-zone margin multiplier (mean ~1); None when the improvement is off."""
            if not OWN['sigma_margin']:
                return None
            weight = np.minimum(self.err_count / SIGMA_WARMUP, 1.0)
            sigma = np.sqrt(np.maximum(self.err_var, 1e-06))
            reference = np.exp(np.mean(np.log(sigma)))
            raw = np.clip((sigma / reference) ** SIGMA_P, SIGMA_SMIN, SIGMA_SMAX)
            raw = raw / raw.mean()
            return np.clip(1 + weight * (raw - 1), SIGMA_SMIN, SIGMA_SMAX)

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        scale = model.margin_scale()
        if scale is not None:
            scaled_low = low + (scale - 1) * LOW_MARGIN
            scaled_high = high - (scale - 1) * HIGH_MARGIN
            if np.all(scaled_low <= scaled_high):
                low, high = (scaled_low, scaled_high)
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            scale = self.core.adapter.model.margin_scale()
            if scale is not None:
                self.last_diagnostics.update(margin_scale_min=float(scale.min()), margin_scale_max=float(scale.max()))
            self.decisions += 1
            return action


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

AwarePolicyImplementation = _build_aware()


# ===== dual_risk: direct implementation =====
def _build_dual_risk():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action

    COOLING_MODE = 'state'

    _CoolingParent = ThermalIntervalPolicy

    class StateCoolingPolicy(_CoolingParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.cool_margin = None
            self.stable = None
            self.errors = []
            self.pending_forecasts = []
            self.changed_zone_steps = 0
            self.first_intervention = None
            prepare, finish = (self.core.prepare, self.core.finish)

            def cooling_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                sensed = ctx['state']['temperature']
                if self.cool_margin is None:
                    self.cool_margin = np.full(len(sensed), HIGH_MARGIN)
                    self.stable = np.zeros(len(sensed), dtype=int)
                for due, prediction in self.pending_forecasts:
                    if due == self.decisions and occupied:
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        ready = (self.stable >= 12) & (model.accepted_updates >= 200)
                        target[ready] = np.clip(risk[ready] + 0.04, 0.12, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

    class DualRiskPolicy(_DualParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.heat_margin = None
            self.heating_changes = 0
            self.first_heating_change = None
            prepare = self.core.prepare

            def dual_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                if self.heat_margin is None:
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 2 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    ready = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    target[ready] = np.clip(2 * risk[ready] + 0.04, 0.1, 0.3)
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

DualRiskPolicyImplementation = _build_dual_risk()


# ===== joint_economizer: direct implementation =====
def _build_joint_economizer():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc, return_k=None):
            mixed = recirc * (temp.mean() if return_k is None else return_k) + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = self.preheat_request[heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action

    COOLING_MODE = 'state'

    _CoolingParent = ThermalIntervalPolicy

    class StateCoolingPolicy(_CoolingParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.cool_margin = None
            self.stable = None
            self.hysteresis_retained = 0
            self.errors = []
            self.pending_forecasts = []
            self.changed_zone_steps = 0
            self.first_intervention = None
            prepare, finish = (self.core.prepare, self.core.finish)

            def cooling_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                sensed = ctx['state']['temperature']
                if self.cool_margin is None:
                    self.cool_margin = np.full(len(sensed), HIGH_MARGIN)
                    self.stable = np.zeros(len(sensed), dtype=int)
                    self.cool_latched = np.zeros(len(sensed), dtype=bool)
                    self.heat_latched = np.zeros(len(sensed), dtype=bool)
                for due, prediction in self.pending_forecasts:
                    if due == self.decisions and occupied:
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if not (occupied and hour >= self.schedule.morning + 3 and (len(self.errors) >= 24)):
                    self.cool_latched[:] = False
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        entry = (self.stable >= 12) & (model.accepted_updates >= 200)
                        safe = (np.minimum(sensed, current) >= low + 0.02) & (np.maximum(sensed, current) <= high - 0.02)
                        self.cool_latched = (self.cool_latched | entry) & safe
                        ready = self.cool_latched
                        self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                        target[ready] = np.clip(risk[ready] + 0.04, 0.08, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

    class DualRiskPolicy(_DualParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.heat_margin = None
            self.heating_changes = 0
            self.first_heating_change = None
            prepare = self.core.prepare

            def dual_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                if self.heat_margin is None:
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                    self.hourly_surplus = np.zeros((24, model.n))
                    self.hourly_samples = np.zeros((24, model.n), dtype=int)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                if not (occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24)):
                    self.heat_latched[:] = False
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    entry = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    _, high = self.core.interface.meta['comfort_temp_window']
                    safe = (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.02) & (np.maximum(ctx['current'], ctx['state']['temperature']) <= high - 0.02)
                    self.heat_latched = (self.heat_latched | entry) & safe
                    ready = self.heat_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(1.414 * risk[ready] + 0.04, 0.08, 0.3)
                    slot = int(hour) % 24
                    measured = ctx['state']['temperature'] - low
                    learn = ready & self.feedback_delivered & np.isfinite(measured)
                    first = learn & (self.hourly_samples[slot] == 0)
                    self.hourly_surplus[slot, first] = measured[first]
                    self.hourly_surplus[slot, learn] += 0.186 * (measured[learn] - self.hourly_surplus[slot, learn])
                    self.hourly_samples[slot, learn] += 1
                    eligible = ready & (self.hourly_samples[slot] >= 4) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.12)
                    correction = np.clip(self.hourly_surplus[slot] - 0.086, 0, 0.138)
                    before = target.copy()
                    target[eligible] = np.maximum(0.08, target[eligible] - correction[eligible])
                    self.feedback_zone_steps += int(np.count_nonzero(target < before - 1e-10))
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy

    _HourlyParent = ThermalIntervalPolicy

    class HourlyHeatPolicy(_HourlyParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.feedback_queue = []
            self.feedback_delivered = False
            self.feedback_zone_steps = 0
            finish = self.core.finish

            def record_final(ctx, plan):
                q = plan['capacity'] * (plan['discharge'] - ctx['current']) / 1000
                self.feedback_queue.append(q > 0.1)
                return finish(ctx, plan)
            self.core.finish = record_final

        def get_action(self, obs):
            self.feedback_delivered = self.feedback_queue.pop(0) if len(self.feedback_queue) >= 2 else False
            return super().get_action(obs)

    ThermalIntervalPolicy = HourlyHeatPolicy

    _AdaptivePreheatParent = ThermalIntervalPolicy

    class AdaptivePreheatPolicy(_AdaptivePreheatParent):

        def optimal_start(self, context, clock):
            heating, cooling = super().optimal_start(context, clock)
            capacity = context['heating_capacity_kw']
            self.preheat_request = KAPPA * capacity
            if heating.any():
                model = self.core.adapter.model
                n = min(clock['until_start'], 192)
                x, m = (context['current'], context['planning_mass'])
                outside = float(context['state']['outside'].mean())
                free, _ = model.rollout(x, m, outside, 0.0, False, n)
                unit, _ = model.rollout(x, m, outside, 1.0, False, n)
                gain = np.maximum(unit - free, 0.0001)
                low, _ = self.core.interface.meta['comfort_temp_window']
                required = (low + 0.05 - free) / gain
                self.preheat_request = np.clip(required, 0.4 * capacity, capacity)
                self.adaptive_preheat_zone_steps += int(heating.sum())
            return (heating, cooling)

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.adaptive_preheat_zone_steps = 0

    ThermalIntervalPolicy = AdaptivePreheatPolicy

    _FlowMixBase = AirWaterPlant

    class FlowMixPlant(_FlowMixBase):

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            baseline = _FlowMixBase._group(temp, full, outside, water, lo, hi, sat, recirc)
            returned = float(temp.mean())
            result = baseline
            for _ in range(8):
                share = 0.7
                if sat != 305 and outside < returned - 1:
                    share = float(np.clip(1 - (returned - sat) / (returned - outside), 0, 0.7))
                result = _FlowMixBase._group(temp, full, outside, water, lo, hi, sat, share, return_k=returned)
                flow = result['capacity']
                if flow.sum() <= 0:
                    return baseline
                actual_return = float(np.dot(flow, temp) / flow.sum())
                if abs(actual_return - returned) < 0.001:
                    return result
                returned = actual_return
            return baseline

    AirWaterPlant = FlowMixPlant

    _JointEconomizerParent = AirWaterPlant

    class JointEconomizerPlant(_JointEconomizerParent):

        @staticmethod
        def fixed_share(temp, full, outside, water, lo, hi, sat, share):
            returned = float(temp.mean())
            for _ in range(8):
                p = _FlowMixBase._group(temp, full, outside, water, lo, hi, sat, share, return_k=returned)
                actual = float(np.dot(p['capacity'], temp) / p['capacity'].sum())
                if abs(actual - returned) < 0.001:
                    return p
                returned = actual
            return None

        def map_intervals(self, temp, full, outside, water, lo, hi):
            plan = super().map_intervals(temp, full, outside, water, lo, hi)
            water = max(float(water), 310.0)
            for a, idx in enumerate(self.members):
                if not np.any(hi[idx] < 0):
                    continue
                before_under = np.maximum(lo[idx] - plan['heat_kw'][idx], 0)
                before_over = np.maximum(plan['heat_kw'][idx] - hi[idx], 0)
                best_cost = min(plan['candidate_costs'][a])
                chosen = None
                for sat in (285.0, 287.0, 289.0, 291.0, 293.0):
                    for share in (0.0, 0.35, 0.7):
                        p = self.fixed_share(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, share)
                        if p is None:
                            continue
                        if (np.maximum(lo[idx] - p['heat_kw'], 0) > before_under + 1e-08).any():
                            continue
                        if (np.maximum(p['heat_kw'] - hi[idx], 0) > before_over + 1e-08).any():
                            continue
                        if p['cost'] < best_cost - 1e-06:
                            chosen, best_cost = (p, p['cost'])
                if chosen is None:
                    continue
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
                plan['candidate_costs'][a].append(best_cost)
            wc = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * wc.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(wc > 0) else 0.0
            plan['valve'] = np.clip(wc / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(len(temp))
            return plan

    AirWaterPlant = JointEconomizerPlant


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

JointEconomizerPolicyImplementation = _build_joint_economizer()


# ===== fine_sat_preheat: direct implementation =====
def _build_fine_sat_preheat():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)


    # Original control stage 2
    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action


    # Original control stage 3
    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action


    # Original control stage 4
    USE_FINE_SEARCH = True

    SAT_STEP_K = 1.0

    TRY_MAX_RECIRC = True

    MIN_REL_GAIN = 0.0002

    USE_JIT_START = True

    JIT_SAFETY = 0.15

    JIT_GUARD_STEPS = 12

    JIT_MIN_KW = 0.05

    class FineSupplyPlant(AirWaterPlant):
        """Same analytic cost model, evaluated on a denser feasible action set."""

        def _pairs(self, returned, outdoor):
            pairs, sat = ([], 285.0)
            while sat <= 293.0 + 1e-09:
                recirc = 0.7
                if outdoor < returned - 1.0:
                    recirc = float(np.clip(1.0 - (returned - sat) / (returned - outdoor), 0.0, 0.7))
                pairs.append((float(sat), recirc))
                if TRY_MAX_RECIRC and recirc < 0.7 - 1e-09:
                    pairs.append((float(sat), 0.7))
                sat += SAT_STEP_K
            return pairs

        def map_intervals(self, temp, full, outside, water, lo, hi):
            plan = super().map_intervals(temp, full, outside, water, lo, hi)
            if not USE_FINE_SEARCH:
                return plan
            temp = np.asarray(temp, dtype=float)
            full = np.asarray(full, dtype=float)
            lo = np.asarray(lo, dtype=float)
            hi = np.asarray(hi, dtype=float)
            w = max(float(water), 310.0)
            changed = 0
            for a, idx in enumerate(self.members):
                if not plan['running'][a] or plan['sat'][a] >= 304.0:
                    continue
                t, f, l, h = (temp[idx], full[idx], lo[idx], hi[idx])
                outdoor = float(outside[a])
                returned = float(t.mean())
                base = self._group(t, f, outdoor, w, l, h, float(plan['sat'][a]), float(plan['recirc'][a]))
                best = base
                for sat, recirc in self._pairs(returned, outdoor):
                    cand = self._group(t, f, outdoor, w, l, h, sat, recirc)
                    if cand['cost'] < best['cost'] * (1.0 - MIN_REL_GAIN):
                        best = cand
                if best is not base:
                    for key in ('sat', 'recirc', 'pressure'):
                        plan[key][a] = best[key]
                    for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                        plan[key][idx] = best[key]
                    changed += 1
            if changed:
                wc = plan['water_capacity']
                plan['pump'] = float(np.clip((1.05 * wc.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(wc > 0) else 0.0
                plan['valve'] = np.clip(wc / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(len(temp))
            self.refined_steps = getattr(self, 'refined_steps', 0) + int(changed > 0)
            return plan

    class FineSupplyPreheatPolicy(ThermalIntervalPolicy):
        """thermal_interval + refined cooling-side search + sized preconditioning."""

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.core.plant = FineSupplyPlant(self.core.interface.members)
            self._jit_heat = self._jit_cool = None
            self.stats['jit_steps'] = 0

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if clock['occupied'] or not 2 < remaining < 432:
                self.start_heat = self.start_cool = None
                self._jit_heat = self._jit_cool = None
                return (heating, cooling)
            if self.decisions % 3 == 0 or self.start_heat is None:
                model = self.core.adapter.model
                outside = float(context['state']['outside'].mean())
                free = context['current'].copy()
                unit = context['current'].copy()
                fm = context['planning_mass'].copy()
                um = context['planning_mass'].copy()
                for step in range(min(remaining, 192)):
                    free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                    unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                gain = np.maximum(unit - free, 0.0)
                low, high = self.core.interface.meta['comfort_temp_window']
                cap_h = context['heating_capacity_kw']
                cap_c = context['cooling_capacity_kw']
                self.start_heat = free + 0.752 * gain * cap_h < low
                self.start_cool = (free - 0.752 * gain * cap_c > high) & ~self.start_heat
                g = np.maximum(gain, 1e-06)
                self._jit_heat = np.clip((low + 0.283 - free) / g, 0.0, cap_h)
                self._jit_cool = np.clip((free - high + 0.26) / g, 0.0, cap_c)
            heating, cooling = (self.start_heat, self.start_cool)
            if USE_JIT_START and remaining > JIT_GUARD_STEPS and (self._jit_heat is not None):
                cap_h = context['heating_capacity_kw']
                cap_c = context['cooling_capacity_kw']
                rate_h = np.minimum(cap_h, self._jit_heat * (1.0 + JIT_SAFETY))
                rate_c = np.minimum(cap_c, self._jit_cool * (1.0 + JIT_SAFETY))
                heating = heating & (rate_h > JIT_MIN_KW)
                cooling = cooling & (rate_c > JIT_MIN_KW)
                context['heating_capacity_kw'] = np.where(heating, rate_h, cap_h)
                context['cooling_capacity_kw'] = np.where(cooling, rate_c, cap_c)
                self.stats['jit_steps'] += int(np.any(heating | cooling))
            return (heating, cooling)


    # Original control stage 5
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """Gateway contract guard around thermal_interval + two documented additions."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = FineSupplyPreheatPolicy(building_meta_data, action_spec)
            self._calls = 0
            print('[policy] thermal_interval+ | fine_search =', USE_FINE_SEARCH, '| sat_step =', SAT_STEP_K, '| jit =', USE_JIT_START, flush=True)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            action = self._controller.get_action(obs)
            self._calls += 1
            if self._calls % 2880 == 0:
                print('[policy] steps =', self._calls, '| stats =', self._controller.stats, '| refined =', getattr(self._controller.core.plant, 'refined_steps', 0), flush=True)
            return action

    return SubmissionPolicy

FineSatPreheatPolicyImplementation = _build_fine_sat_preheat()


# ===== schedule_refined: direct implementation =====
def _build_schedule_refined():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import math

    import re

    from collections.abc import Mapping

    from typing import Any

    import numpy as np

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08], dtype=float)

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 7.28

    AIR_CAPACITY = 1.2 * 1006.0

    WATER_FACTOR = 1000.0 * 4180.0 * 0.108 / 3600.0

    C_W_MAX = WATER_FACTOR * math.sqrt(20.0)

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    KAPPA = 0.752

    _AHU_TSP_KEY_RE = re.compile('^(ahu_\\d+)_supply_air_temperature_setpoint$')

    PRESET_CONFIGS: dict[str, dict[str, bool]] = {'thermal_interval': {'fine_sat_grid': False, 'afternoon_cool_margin': False, 'ignore_evening_occ_lag': False, 'opt_start_kappa_heat': False, 'cooling_day_from_last_occ': False, 'short_holiday_wait': False, 'cold_mix_reheat_floor': False, 'extreme_cold_preheat_floor': False, 'boiler_idle_setback': False, 'adaptive_heat_margin': False}, 'schedule_refined': {'fine_sat_grid': True, 'afternoon_cool_margin': True, 'ignore_evening_occ_lag': True, 'opt_start_kappa_heat': True, 'cooling_day_from_last_occ': True, 'short_holiday_wait': True, 'cold_mix_reheat_floor': True, 'extreme_cold_preheat_floor': True, 'boiler_idle_setback': True, 'adaptive_heat_margin': False}}

    def build_config(preset: str='schedule_refined', **overrides: bool) -> dict[str, bool]:
        if preset not in PRESET_CONFIGS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(PRESET_CONFIGS)}.")
        cfg = dict(PRESET_CONFIGS[preset])
        unknown = set(overrides) - set(cfg)
        if unknown:
            raise ValueError(f'Unknown config flags: {sorted(unknown)}')
        for k, v in overrides.items():
            cfg[k] = bool(v)
        return cfg

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1.0 - 0.65 * np.clip((first_outside_k - 278.0) / 15.0, 0.0, 1.0)
        usable = n > 50
        theta[usable, 0] = np.clip(1.1 * e[usable] / n[usable], 0.0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000.0 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature grey-box model, vectorized RLS safeguards, and fast signed disturbance."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n, dtype=float)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0.0
            valid = np.isfinite(delta) & (np.abs(delta) < 3.0) & np.isfinite(phi).all(axis=1)
            idx = np.flatnonzero(valid)
            if idx.size == 0:
                return valid
            x = phi[idx]
            p = self.cov[idx]
            px = np.einsum('ijk,ik->ij', p, x)
            denom = FORGETTING + np.einsum('ij,ij->i', x, px)
            good = np.isfinite(denom) & (denom > 0.0)
            if not np.any(good):
                return valid
            idx_g = idx[good]
            x_g = x[good]
            p_g = p[good]
            px_g = px[good]
            denom_g = denom[good]
            residual = delta[idx_g] - np.einsum('ij,ij->i', self.theta[idx_g], x_g)
            act_g = active[idx_g]
            if np.any(act_g):
                idx_a = idx_g[act_g]
                self.disturbance[idx_a] += np.clip(residual[act_g] - self.disturbance[idx_a], -0.5, 0.5) / DISTURBANCE_STEPS
            gain = px_g / denom_g[:, None]
            self.theta[idx_g] += gain * np.clip(residual, -0.5, 0.5)[:, None]
            self.theta[idx_g, :4] = np.clip(self.theta[idx_g, :4], [0.0, 0.002, 0.0, 0.0], [0.05, 0.5, 0.8, 0.3])
            p_new = (p_g - np.einsum('ij,ik->ijk', gain, px_g)) / FORGETTING
            tr = np.einsum('ijj->i', p_new)
            over = tr > 1.0
            if np.any(over):
                p_new[over] /= tr[over, None, None]
            self.cov[idx_g] = p_new
            self.accepted_updates[idx_g] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0.0):
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0.0):
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            th0, th1, th2, th3 = (self.theta[:, 0], self.theta[:, 1], self.theta[:, 2], self.theta[:, 3])
            bias = self.theta[:, 4] * float(scheduled) + self.theta[:, 5] + self._vector(disturbance_k)
            q = self._vector(heat_kw)
            out = self._vector(outside_k)
            inv_slab = 1.0 / SLAB_STEPS
            for _ in range(steps):
                dx = th0 * (out - temp) + th1 * q + th2 * (mass - temp) + th3 * (temp.mean() - temp) + bias
                temp = temp + dx
                mass = mass + (temp - mass) * inv_slab
            return (temp, mass)

    class BuildingInterface:
        """Public metadata/observation/action translation with K>=10 safe AHU ordering."""

        def __init__(self, metadata: Mapping[str, Any]):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            act_norm = metadata['action_normalization_metadata']
            ahus_from_act = [m.group(1) for k in act_norm.keys() if (m := _AHU_TSP_KEY_RE.match(k)) is not None]
            assign_keys = set(metadata['ahu_zone_assignments'].keys())
            if len(ahus_from_act) == len(metadata['temp_indices']) and set(ahus_from_act) == assign_keys:
                self.ahus = ahus_from_act
            else:
                self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
                if len(self.ahus) != len(metadata['temp_indices']):
                    raise ValueError('AHU assignments and temp_indices disagree')
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]
            self._temp_obs_idx, self._temp_norm = self._resolve_vec(self.vavs, 'zone_air_temperature_sensor')
            self._flow_obs_idx, self._flow_norm = self._resolve_vec(self.vavs, 'supply_air_flowrate_setpoint')
            self._out_obs_idx, self._out_norm = self._resolve_vec(self.ahus, 'outside_air_temperature_sensor')
            self._water_obs_idx, self._water_norm = self._resolve_one(None, 'supply_water_temperature_sensor')

        def _resolve_one(self, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            norm_pair = (float(norm['sample_mean']), float(norm['sample_std'])) if norm else None
            return (self.indices[key], norm_pair)

        def _resolve_vec(self, devices, measurement):
            idxs, norms = ([], [])
            for dev in devices:
                i, npair = self._resolve_one(dev, measurement)
                idxs.append(i)
                norms.append(npair)
            return (np.asarray(idxs, dtype=np.intp), norms)

        def snapshot(self, obs):
            obs_arr = np.asarray(obs, dtype=float)
            if obs_arr.shape != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = obs_arr[self._temp_obs_idx].copy()
            for j, npair in enumerate(self._temp_norm):
                if npair is not None:
                    temps[j] = temps[j] * npair[1] + npair[0]
            outside = obs_arr[self._out_obs_idx].copy()
            for j, npair in enumerate(self._out_norm):
                if npair is not None:
                    outside[j] = outside[j] * npair[1] + npair[0]
            flow = obs_arr[self._flow_obs_idx].copy()
            for j, npair in enumerate(self._flow_norm):
                if npair is not None:
                    flow[j] = flow[j] * npair[1] + npair[0]
            full = AIR_CAPACITY * flow
            water = float(obs_arr[self._water_obs_idx])
            if self._water_norm is not None:
                water = water * self._water_norm[1] + self._water_norm[0]
            if not (np.isfinite(temps).all() and np.isfinite(outside).all() and np.isfinite(full).all() and np.isfinite(water)):
                raise ValueError('Non-finite public observation')
            if np.any(full <= 0.0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': water}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'Command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0.0, 1.0) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1.0, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0.0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            boiler_temp = float(plan.get('boiler_temp', 350.0))
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', boiler_temp)
            return action

    class DelayedStateAdapter:
        """Keep delayed identification (k-2) and present-state planning (k-1) on separate clocks."""

        def __init__(self, model: ZoneThermalModel):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0.0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000.0
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0.0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model: ZoneThermalModel, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True, margin_lo=0.283, margin_hi=0.26):
        """Eq. 5 / B.15: H-step admissible heat interval [q_lo, q_hi]."""
        low_band = model._vector(low) + float(margin_lo)
        high_band = model._vector(high) - float(margin_hi)
        if np.any(low_band > high_band):
            raise ValueError('Comfort band narrower than interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0.0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1.0, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low_band - center) / gain, -cooling, heating)
        hi = np.clip((high_band - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """Vectorized analytic thermal_interval/schedule_refined airflow, reheat, pump, and SAT selection."""
        SATS_THERMAL_INTERVAL = np.array([285.0, 287.0, 289.0, 291.0, 293.0], dtype=float)
        SATS_SCHEDULE_REFINED = np.arange(285.0, 306.0, 1.0, dtype=float)
        SATS_HEAT = np.array([305.0], dtype=float)

        def __init__(self, members, *, fine_sat_grid: bool=False, cold_mix_reheat_floor: bool=False):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))
            self.fine_sat_grid = bool(fine_sat_grid)
            self.cold_mix_reheat_floor = bool(cold_mix_reheat_floor)

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], C_W_MAX * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1.0, C_W_MAX / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0.0) / 1000.0
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0.0) / 1000.0
            return (heating, cooling)

        @staticmethod
        def _solve_group_batch(temp, full, outside, water, lo, hi, sats: np.ndarray, recircs: np.ndarray, *, cold_mix_floor_k: float | None=None):
            returned = float(temp.mean())
            mixed = recircs * returned + (1.0 - recircs) * outside
            supply = np.minimum(mixed, sats)
            supply_2d = supply[:, None]
            kink = (C_W_MAX * np.maximum(water - supply, 0.0) / np.maximum(MAX_DISCHARGE_K - supply, 0.5))[:, None]
            temp_2d = temp[None, :]
            full_2d = full[None, :]
            lo_2d = lo[None, :]
            hi_2d = hi[None, :]
            cooling = (hi_2d < 0.0) & (temp_2d > supply_2d + 0.2)
            heating = ~cooling & (lo_2d > 0.0)
            denom_cool = np.where(cooling, temp_2d - supply_2d, 1.0)
            des_cool = np.minimum(full_2d, -1000.0 * hi_2d / denom_cool)
            des_heat = np.minimum(np.minimum(full_2d, 1000.0 * lo_2d / np.maximum(MAX_DISCHARGE_K - temp_2d, 0.5)), kink)
            desired = np.where(cooling, des_cool, np.where(heating, des_heat, 0.0))
            pressure = np.clip(2000.0 * np.max(desired / full_2d, axis=1) ** 2, 200.0, 2000.0)
            available = full_2d * np.sqrt(pressure / 2000.0)[:, None]
            delivered_c = np.clip(desired, 0.1 * available, available)
            damper = delivered_c / available
            needs_reheat = delivered_c * (supply_2d - temp_2d) / 1000.0 < lo_2d
            required = np.minimum(temp_2d + 1000.0 * lo_2d / delivered_c, MAX_DISCHARGE_K)
            if cold_mix_floor_k is not None:
                floor_target = min(cold_mix_floor_k, MAX_DISCHARGE_K)
                cold_min = (damper <= 0.1 + 0.001) & (supply_2d < floor_target)
                if np.any(cold_min):
                    finite_hi = np.isfinite(hi_2d)
                    safe_hi = np.where(finite_hi, hi_2d, 0.0)
                    max_safe_td = np.where(finite_hi, np.minimum(temp_2d + 1000.0 * safe_hi / delivered_c, MAX_DISCHARGE_K), MAX_DISCHARGE_K)
                    safe_floor = np.minimum(floor_target, max_safe_td)
                    apply_floor = cold_min & (safe_floor > required) & (safe_floor > supply_2d)
                    required = np.where(apply_floor, safe_floor, required)
                    needs_reheat = needs_reheat | apply_floor
            effectiveness = np.where(needs_reheat, np.clip((required - supply_2d) / (water - supply_2d), 0.0, 1.0), 0.0)
            water_c = effectiveness * delivered_c
            discharge = supply_2d + effectiveness * (water - supply_2d)
            heat = delivered_c * (discharge - temp_2d) / 1000.0
            volume = np.sum(delivered_c, axis=1) / AIR_CAPACITY
            cost = 2.0 * (volume * pressure * (2.0 - recircs) / 0.9 + AIR_CAPACITY * volume * np.maximum(mixed - supply, 0.0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply_2d, 0.0), axis=1) + 1000000.0 * np.sum(np.maximum(heat - hi_2d, 0.0), axis=1)
            best = int(np.argmin(cost))
            return {'costs': cost.tolist(), 'sat': float(sats[best]), 'recirc': float(recircs[best]), 'pressure': float(pressure[best]), 'capacity': delivered_c[best], 'discharge': discharge[best], 'water_capacity': water_c[best], 'damper': damper[best], 'heat_kw': heat[best]}

        def map_intervals(self, temp, full, outside, water, lo, hi, *, L_band: float=294.283):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0.0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            outside_mean = float(np.mean(outside))
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            cool_sats = self.SATS_SCHEDULE_REFINED if self.fine_sat_grid else self.SATS_THERMAL_INTERVAL
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0.0) | (hi[idx] < 0.0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = float(temp[idx].mean())
                has_cooling = bool(np.any(hi[idx] < 0.0))
                sats = cool_sats if has_cooling else self.SATS_HEAT
                out_a = float(outside[a])
                if has_cooling and out_a < returned - 1.0:
                    recircs = np.where(sats != 305.0, np.clip(1.0 - (returned - sats) / (returned - out_a), 0.0, 0.7), 0.7)
                else:
                    recircs = np.full_like(sats, 0.7)
                cold_floor = L_band + 0.5 if self.cold_mix_reheat_floor and (not has_cooling) and (outside_mean < 268.15) else None
                chosen = self._solve_group_batch(temp[idx], full[idx], out_a, water, lo[idx], hi[idx], sats, recircs, cold_mix_floor_k=cold_floor)
                plan['candidate_costs'].append(chosen['costs'])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1.0, 20.0)) if np.any(water_c > 0.0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * math.sqrt(plan['pump'])), 0.0, 1.0) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam between interface, lag adapter, interval planner, and plant."""

        def __init__(self, metadata: Mapping[str, Any], cfg: Mapping[str, bool]):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members, fine_sat_grid=cfg['fine_sat_grid'], cold_mix_reheat_floor=cfg['cold_mix_reheat_floor'])
            self.adapter: DelayedStateAdapter | None = None

        def prepare(self, obs, *, scheduled, occupied, disturbance_active, margin_lo=0.283, margin_hi=0.26):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled, margin_lo=margin_lo, margin_hi=margin_hi)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    class OccupancySchedule:
        """Calendar, holiday, early departure, evening trim, and cooling-day tracking."""

        def __init__(self, metadata: Mapping[str, Any], cfg: Mapping[str, bool]):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.cfg = cfg
            self._hod_sin = self.index['hod_sin_000']
            self._hod_cos = self.index['hod_cos_000']
            self._dow_sin = self.index['dow_sin_000']
            self._dow_cos = self.index['dow_cos_000']
            self._occ_idx = self.index['num_occupants']
            self.day = None
            self.holiday = False
            self.departed = False
            self.hot_today = False
            self.cooling_yesterday = False
            self.cooling_steps = 0
            self.seen_occ_today = False
            self.had_occ_today = False
            self.max_occ_seen = 0.0
            self.holiday_short_disabled = False
            self.cooling_last_occ_day = False
            self.hot_yesterday = False

        def read(self, obs):
            hod_ang = math.atan2(float(obs[self._hod_sin]), float(obs[self._hod_cos])) % (2.0 * math.pi)
            dow_ang = math.atan2(float(obs[self._dow_sin]), float(obs[self._dow_cos])) % (2.0 * math.pi)
            hour = round(hod_ang * 24.0 / (2.0 * math.pi) * 12.0) % 288 / 12.0
            day = round(dow_ang * 7.0 / (2.0 * math.pi)) % 7
            if day != self.day:
                if self.cfg['cooling_day_from_last_occ']:
                    if self.had_occ_today:
                        self.cooling_last_occ_day = self.cooling_steps >= 12
                    self.hot_yesterday = self.hot_today
                    self.cooling_yesterday = self.hot_yesterday or self.cooling_last_occ_day
                else:
                    self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.seen_occ_today = self.had_occ_today = False
                self.day = day
            count = float(obs[self._occ_idx]) * (self.occupancy_norm + 1.0) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            raw_present = count > 0.001
            if raw_present:
                self.max_occ_seen = max(self.max_occ_seen, count)
            eff_wait = 0.979
            if self.cfg['short_holiday_wait'] and self.max_occ_seen >= 12.0 and (not self.holiday_short_disabled):
                k_req = math.ceil(math.log(0.0002) / (self.max_occ_seen * math.log(35.0 / 36.0)))
                eff_wait = min(0.979, k_req / 12.0)
            if self.cfg['short_holiday_wait'] and day < 5 and raw_present and (not self.seen_occ_today) and (self.morning + eff_wait < hour < 12.0):
                self.holiday_short_disabled = True
                self.holiday = False
            if raw_present:
                self.seen_occ_today = True
                self.had_occ_today = True
                if self.cfg['short_holiday_wait']:
                    self.holiday = False
            present = raw_present
            if self.cfg['ignore_evening_occ_lag'] and day < 5 and (self.evening <= hour <= self.evening + 0.5 + 1e-06):
                present = False
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                holiday_guard = not self.seen_occ_today if self.cfg['short_holiday_wait'] else True
                if holiday_guard and self.morning + eff_wait <= hour < 12.0:
                    self.holiday = True
                if 13.0 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24.0 + self.morning - hour) * 12.0 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24.0 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12.0) in (round(self.evening * 12.0) - 1, round(self.evening * 12.0))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295.0)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304.0)):
                self.cooling_steps += 1

    class ScheduleRefinedPolicy:
        """ScheduleRefinedPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        name = 'rls_schedule_refined_upgraded'

        def __init__(self, metadata: Mapping[str, Any], action_spec: Any=None, *, preset: str='schedule_refined', config_overrides: Mapping[str, bool] | None=None):
            self.preset = preset
            self.cfg = build_config(preset, **dict(config_overrides) if config_overrides else {})
            self.name = f'rls_{preset}'
            self.core = ThermalControlCore(metadata, self.cfg)
            self.schedule = OccupancySchedule(metadata, self.cfg)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.pump_off_steps = 0
            self.prev_margin_lo = 0.283
            self.prev_margin_hi = 0.26
            self.hourly_heat_margin = np.full(24, 0.283, dtype=float)
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0, 'boiler_setback_steps': 0}
            self.last_diagnostics: dict[str, Any] = {}

        def _active_margins(self, hour: float) -> tuple[float, float]:
            hr = int(hour) % 24
            target_lo = float(self.hourly_heat_margin[hr]) if self.cfg['adaptive_heat_margin'] else 0.283
            target_hi = 0.12 if self.cfg['afternoon_cool_margin'] and hour >= 9.0 else 0.26
            if self.cfg['afternoon_cool_margin'] or self.cfg['adaptive_heat_margin']:
                m_lo = max(target_lo, self.prev_margin_lo - 0.02)
                m_hi = max(target_hi, self.prev_margin_hi - 0.02)
            else:
                m_lo, m_hi = (0.283, 0.26)
            self.prev_margin_lo = m_lo
            self.prev_margin_hi = m_hi
            return (m_lo, m_hi)

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    n_steps = min(remaining, 192)
                    outside = float(context['state']['outside'].mean())
                    free, _ = model.rollout(context['current'], context['planning_mass'], outside, 0.0, False, n_steps)
                    u_t, u_m = model.rollout(context['current'], context['planning_mass'], outside, 0.0, False, 2)
                    unit, _ = model.rollout(u_t, u_m, outside, 1.0, False, max(n_steps - 2, 0))
                    gain = np.maximum(unit - free, 0.0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            margin_lo, margin_hi = self._active_margins(clock['hour'])
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'], margin_lo=margin_lo, margin_hi=margin_hi)
            state = context['state']
            current = context['current']
            outside_mean = float(state['outside'].mean())
            low, high = self.core.interface.meta['comfort_temp_window']
            L_band = float(low) + margin_lo
            if self.cfg['adaptive_heat_margin'] and clock['occupied']:
                hr = int(clock['hour']) % 24
                min_slack = float(np.min(current - float(low)))
                self.hourly_heat_margin[hr] = float(np.clip(self.hourly_heat_margin[hr] + 0.05 * (0.283 - min_slack), 0.12, 0.283))
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], outside_mean, low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'], margin_lo=margin_lo, margin_hi=margin_hi)
            else:
                if self.cfg['extreme_cold_preheat_floor'] and (not clock['occupied']) and (0 < clock['until_start'] <= 36) and (outside_mean < 253.15):
                    model = self.core.adapter.model
                    free, _ = model.rollout(current, context['planning_mass'], outside_mean, 0.0, clock['scheduled'], HORIZON)
                    unit, _ = model.rollout(current, context['planning_mass'], outside_mean, 1.0, clock['scheduled'], HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    center = free + HORIZON * model.disturbance
                    floor_lo = np.clip((L_band - 8.5 - center) / gain, -context['cooling_capacity_kw'], context['heating_capacity_kw'])
                    context['lo_kw'] = np.maximum(context['lo_kw'], floor_lo)
                heat_scale = KAPPA if self.cfg['opt_start_kappa_heat'] else 1.0
                context['lo_kw'][heating] = np.maximum(context['lo_kw'][heating], heat_scale * context['heating_capacity_kw'][heating])
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
                context['hi_kw'] = np.maximum(context['hi_kw'], context['lo_kw'])
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'], L_band=L_band)
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295.0)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= 44 and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - 3.3 or observed.max() < low + 1.08 or (observed.min() < low + 0.6):
                        continue
                    recirc = float(np.clip((289.0 - outdoor) / (returned - outdoor), 0.0, 0.7)) if outdoor < 289.0 else 0.0
                    damper = np.where(observed > low + 0.98, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * math.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1.0 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000.0
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0.0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0.0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            if plan['pump'] > 0.0:
                self.pump_off_steps = 0
            else:
                self.pump_off_steps += 1
            boiler_setback = self.cfg['boiler_idle_setback'] and plan['pump'] <= 0.0 and (self.pump_off_steps >= 288) and (outside_mean > 288.15)
            plan['boiler_temp'] = 310.0 if boiler_setback else 350.0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.stats['boiler_setback_steps'] += int(boiler_setback)
            self.last_diagnostics = {**clock, 'margin_lo': margin_lo, 'margin_hi': margin_hi, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum()), 'boiler_temp': plan['boiler_temp']}
            self.decisions += 1
            return action

    TransferPolicy = ScheduleRefinedPolicy


    # Original control stage 2
    POLICY_PRESET = 'schedule_refined'

    CONFIG_OVERRIDES = {}

    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """Gateway contract guard around the upgraded thermal_interval/schedule_refined controller."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ScheduleRefinedPolicy(building_meta_data, action_spec, preset=POLICY_PRESET, config_overrides=CONFIG_OVERRIDES)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

ScheduleRefinedPolicyImplementation = _build_schedule_refined()


# ===== pressure_v4: direct implementation =====
def _build_pressure_v4():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    from collections.abc import Mapping

    from typing import Any

    import numpy as np

    class TransferPolicy:
        """Beginner-friendly per-zone proportional HVAC controller.

        A 2 K excursion requests full airflow/reheat; fan pressure follows the
        largest zone request. These are initial tuning choices, not fitted values.
        """
        name = 'transfer'
        FULL_DEMAND_K = 2.0
        COOLING_SUPPLY_K = 290.0

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
            """Set up whatever your policy needs, once per building.

            Args:
                building_meta_data: Action indices, observation field names,
                    zone-to-AHU assignment, floor plan, comfort schedule and
                    normalisation constants for this building. Build any index
                    tables here, not in ``get_action`` -- this runs once, that runs
                    8640 times.
                action_spec: The hybrid action spec for this building.
            """
            self.metadata = building_meta_data
            self.action_spec = action_spec
            self.n_discrete = int(building_meta_data['n_discrete_action'])
            self.n_continuous = int(building_meta_data['n_continuous_action'])
            self.num_ahus = len(building_meta_data['temp_indices'])
            self.fields = {name: i for i, name in enumerate(building_meta_data['observation_field_names'])}
            self.obs_normalizers = building_meta_data['observation_normalization_metadata']
            self.action_normalizers = building_meta_data['action_normalization_metadata']
            self.controllers = []
            ahu_ids = sorted(building_meta_data['ahu_zone_assignments'], key=lambda name: int(name.rsplit('_', 1)[-1]))
            if len(ahu_ids) != self.num_ahus:
                raise ValueError('AHU assignments and action indices disagree')
            for i, ahu_id in enumerate(ahu_ids):
                zones = []
                for room in building_meta_data['ahu_zone_assignments'][ahu_id]:
                    vav_id = room.replace('room_', 'VAV_')
                    sensors = {}
                    for measurement in ('zone_air_temperature_sensor', 'zone_air_heating_temperature_setpoint_sensor', 'zone_air_cooling_temperature_setpoint_sensor'):
                        sensors[measurement] = self.fields[f'{vav_id}_{measurement}']
                    zones.append((sensors, building_meta_data['zone_action_indices'][vav_id]))
                self.controllers.append((i, ahu_id, zones))

        def _read(self, obs, sensors, measurement):
            """Undo only this measurement's normalization (unlisted fields are raw)."""
            value = float(obs[sensors[measurement]])
            norm = self.obs_normalizers.get(measurement)
            if norm is not None:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite observation: {measurement}')
            return value

        def _normalize(self, setpoint, native_value):
            """Map physical units to the action interval using supplied metadata."""
            norm = self.action_normalizers[setpoint]
            fraction = np.clip((native_value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value']), 0.0, 1.0)
            return float(norm['min_normalized_value'] + fraction * (norm['max_normalized_value'] - norm['min_normalized_value']))

        def _supply_air_target(self, cooling_need: float) -> float:
            """V2: let dampers/pressure regulate demand while cooling air stays fixed.

            This is a setpoint, not a guarantee of actual supply temperature: the
            AHU can only cool, and mixed air may already be colder than the target.
            """
            return self.COOLING_SUPPLY_K if cooling_need > 0.0 else 305.0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            """Return one action for the current observation.

            Args:
                obs: Flat observation vector for this building.

            Returns:
                ``{"continuous_action": float32 (3K+2+2V,),
                   "discrete_action": int32 (K+1,)}``
            """
            continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
            discrete = np.zeros(self.n_discrete, dtype=np.int32)
            largest_heating_need = 0.0
            for i, ahu_id, zones in self.controllers:
                heating_need = cooling_need = 0.0
                for sensors, actions in zones:
                    temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                    low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                    high = self._read(obs, sensors, 'zone_air_cooling_temperature_setpoint_sensor')
                    if high <= low:
                        raise ValueError('Zone comfort band must have low < high')
                    heat = max(low - temperature, 0.0)
                    cool = max(temperature - high, 0.0)
                    heating_need = max(heating_need, heat)
                    cooling_need = max(cooling_need, cool)
                    damper = min(max(heat, cool) / self.FULL_DEMAND_K, 1.0)
                    reheat = min(heat / self.FULL_DEMAND_K, 1.0)
                    continuous[actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
                    continuous[actions['reheat_valve_percentage_command']] = self._normalize('reheat_valve_percentage_command', reheat)
                demand = max(heating_need, cooling_need)
                effort = min(demand / self.FULL_DEMAND_K, 1.0)
                discrete[i] = int(demand > 0.0)
                supply_kelvin = self._supply_air_target(cooling_need)
                continuous[self.metadata['temp_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_temperature_setpoint', supply_kelvin)
                continuous[self.metadata['pressure_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_static_pressure_setpoint', 2000.0 * effort)
                continuous[self.metadata['recirculation_indices'][i]] = self._normalize(f'{ahu_id}_recirculation_percentage_command', 0.7)
                largest_heating_need = max(largest_heating_need, heating_need)
            water_effort = min(largest_heating_need / self.FULL_DEMAND_K, 1.0)
            continuous[self.metadata['water_indices'][0]] = self._normalize('supply_water_temperature_setpoint', 310.0 + 40.0 * water_effort)
            continuous[self.metadata['pressure_indices'][-1]] = self._normalize('differential_pressure_setpoint', 20.0 if largest_heating_need > 0 else 0.0)
            discrete[-1] = int(largest_heating_need > 0.0)
            return {'continuous_action': continuous, 'discrete_action': discrete}

    class TransferPolicyV3(TransferPolicy):
        """Halve the physical damper request only in zones below their heat limit.

        The simulator still applies its ventilation floor. All other commands match
        V2 for the same observation; feedback can change them later in a rollout.
        """
        name = 'transfer_v3'
        HEATING_AIRFLOW_SCALE = 0.5

        def get_action(self, obs):
            action = super().get_action(obs)
            for _, _, zones in self.controllers:
                for sensors, actions in zones:
                    temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                    low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                    heat = max(low - temperature, 0.0)
                    if heat > 0.0:
                        damper = self.HEATING_AIRFLOW_SCALE * min(heat / self.FULL_DEMAND_K, 1.0)
                        action['continuous_action'][actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
            return action

    class TransferPolicyV4PressureOnly(TransferPolicyV3):
        """Ablation: V3 run decisions and V4 damper-based air pressure, no dwell."""
        name = 'transfer_v4_pressure'

        def get_action(self, obs):
            action = super().get_action(obs)
            norm = self.action_normalizers['supply_air_damper_percentage_command']
            for i, ahu_id, zones in self.controllers:
                max_damper = 0.0
                for _, indices in zones:
                    value = float(action['continuous_action'][indices['supply_air_damper_percentage_command']])
                    fraction = (value - norm['min_normalized_value']) / (norm['max_normalized_value'] - norm['min_normalized_value'])
                    physical = norm['min_native_value'] + fraction * (norm['max_native_value'] - norm['min_native_value'])
                    max_damper = max(max_damper, physical)
                pressure = max(200.0, 2000.0 * max_damper) if action['discrete_action'][i] else 0.0
                action['continuous_action'][self.metadata['pressure_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_static_pressure_setpoint', pressure)
            return action


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """Adapt the unchanged local controller to the official policy base."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._controller = TransferPolicyV4PressureOnly(building_meta_data, action_spec)

        def get_action(self, obs):
            return self._controller.get_action(obs)

    return SubmissionPolicy

PressureV4PolicyImplementation = _build_pressure_v4()


# ===== rule_v3: direct implementation =====
def _build_rule_v3():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    from collections.abc import Mapping

    from typing import Any

    import numpy as np

    class TransferPolicy:
        """Beginner-friendly per-zone proportional HVAC controller.

        A 2 K excursion requests full airflow/reheat; fan pressure follows the
        largest zone request. These are initial tuning choices, not fitted values.
        """
        name = 'transfer'
        FULL_DEMAND_K = 2.0
        COOLING_SUPPLY_K = 290.0

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
            """Set up whatever your policy needs, once per building.

            Args:
                building_meta_data: Action indices, observation field names,
                    zone-to-AHU assignment, floor plan, comfort schedule and
                    normalisation constants for this building. Build any index
                    tables here, not in ``get_action`` -- this runs once, that runs
                    8640 times.
                action_spec: The hybrid action spec for this building.
            """
            self.metadata = building_meta_data
            self.action_spec = action_spec
            self.n_discrete = int(building_meta_data['n_discrete_action'])
            self.n_continuous = int(building_meta_data['n_continuous_action'])
            self.num_ahus = len(building_meta_data['temp_indices'])
            self.fields = {name: i for i, name in enumerate(building_meta_data['observation_field_names'])}
            self.obs_normalizers = building_meta_data['observation_normalization_metadata']
            self.action_normalizers = building_meta_data['action_normalization_metadata']
            self.controllers = []
            ahu_ids = sorted(building_meta_data['ahu_zone_assignments'], key=lambda name: int(name.rsplit('_', 1)[-1]))
            if len(ahu_ids) != self.num_ahus:
                raise ValueError('AHU assignments and action indices disagree')
            for i, ahu_id in enumerate(ahu_ids):
                zones = []
                for room in building_meta_data['ahu_zone_assignments'][ahu_id]:
                    vav_id = room.replace('room_', 'VAV_')
                    sensors = {}
                    for measurement in ('zone_air_temperature_sensor', 'zone_air_heating_temperature_setpoint_sensor', 'zone_air_cooling_temperature_setpoint_sensor'):
                        sensors[measurement] = self.fields[f'{vav_id}_{measurement}']
                    zones.append((sensors, building_meta_data['zone_action_indices'][vav_id]))
                self.controllers.append((i, ahu_id, zones))

        def _read(self, obs, sensors, measurement):
            """Undo only this measurement's normalization (unlisted fields are raw)."""
            value = float(obs[sensors[measurement]])
            norm = self.obs_normalizers.get(measurement)
            if norm is not None:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite observation: {measurement}')
            return value

        def _normalize(self, setpoint, native_value):
            """Map physical units to the action interval using supplied metadata."""
            norm = self.action_normalizers[setpoint]
            fraction = np.clip((native_value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value']), 0.0, 1.0)
            return float(norm['min_normalized_value'] + fraction * (norm['max_normalized_value'] - norm['min_normalized_value']))

        def _supply_air_target(self, cooling_need: float) -> float:
            """V2: let dampers/pressure regulate demand while cooling air stays fixed.

            This is a setpoint, not a guarantee of actual supply temperature: the
            AHU can only cool, and mixed air may already be colder than the target.
            """
            return self.COOLING_SUPPLY_K if cooling_need > 0.0 else 305.0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            """Return one action for the current observation.

            Args:
                obs: Flat observation vector for this building.

            Returns:
                ``{"continuous_action": float32 (3K+2+2V,),
                   "discrete_action": int32 (K+1,)}``
            """
            continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
            discrete = np.zeros(self.n_discrete, dtype=np.int32)
            largest_heating_need = 0.0
            for i, ahu_id, zones in self.controllers:
                heating_need = cooling_need = 0.0
                for sensors, actions in zones:
                    temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                    low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                    high = self._read(obs, sensors, 'zone_air_cooling_temperature_setpoint_sensor')
                    if high <= low:
                        raise ValueError('Zone comfort band must have low < high')
                    heat = max(low - temperature, 0.0)
                    cool = max(temperature - high, 0.0)
                    heating_need = max(heating_need, heat)
                    cooling_need = max(cooling_need, cool)
                    damper = min(max(heat, cool) / self.FULL_DEMAND_K, 1.0)
                    reheat = min(heat / self.FULL_DEMAND_K, 1.0)
                    continuous[actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
                    continuous[actions['reheat_valve_percentage_command']] = self._normalize('reheat_valve_percentage_command', reheat)
                demand = max(heating_need, cooling_need)
                effort = min(demand / self.FULL_DEMAND_K, 1.0)
                discrete[i] = int(demand > 0.0)
                supply_kelvin = self._supply_air_target(cooling_need)
                continuous[self.metadata['temp_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_temperature_setpoint', supply_kelvin)
                continuous[self.metadata['pressure_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_static_pressure_setpoint', 2000.0 * effort)
                continuous[self.metadata['recirculation_indices'][i]] = self._normalize(f'{ahu_id}_recirculation_percentage_command', 0.7)
                largest_heating_need = max(largest_heating_need, heating_need)
            water_effort = min(largest_heating_need / self.FULL_DEMAND_K, 1.0)
            continuous[self.metadata['water_indices'][0]] = self._normalize('supply_water_temperature_setpoint', 310.0 + 40.0 * water_effort)
            continuous[self.metadata['pressure_indices'][-1]] = self._normalize('differential_pressure_setpoint', 20.0 if largest_heating_need > 0 else 0.0)
            discrete[-1] = int(largest_heating_need > 0.0)
            return {'continuous_action': continuous, 'discrete_action': discrete}

    class TransferPolicyV3(TransferPolicy):
        """Halve the physical damper request only in zones below their heat limit.

        The simulator still applies its ventilation floor. All other commands match
        V2 for the same observation; feedback can change them later in a rollout.
        """
        name = 'transfer_v3'
        HEATING_AIRFLOW_SCALE = 0.5

        def get_action(self, obs):
            action = super().get_action(obs)
            for _, _, zones in self.controllers:
                for sensors, actions in zones:
                    temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                    low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                    heat = max(low - temperature, 0.0)
                    if heat > 0.0:
                        damper = self.HEATING_AIRFLOW_SCALE * min(heat / self.FULL_DEMAND_K, 1.0)
                        action['continuous_action'][actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
            return action


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """Adapt the unchanged local controller to the official policy base."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._controller = TransferPolicyV3(building_meta_data, action_spec)

        def get_action(self, obs):
            return self._controller.get_action(obs)

    return SubmissionPolicy

RuleV3PolicyImplementation = _build_rule_v3()


# ===== hourly_heatlearn: direct implementation =====
def _build_hourly_heatlearn():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action

    COOLING_MODE = 'state'

    _CoolingParent = ThermalIntervalPolicy

    class StateCoolingPolicy(_CoolingParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.cool_margin = None
            self.stable = None
            self.hysteresis_retained = 0
            self.errors = []
            self.pending_forecasts = []
            self.changed_zone_steps = 0
            self.first_intervention = None
            prepare, finish = (self.core.prepare, self.core.finish)

            def cooling_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                sensed = ctx['state']['temperature']
                if self.cool_margin is None:
                    self.cool_margin = np.full(len(sensed), HIGH_MARGIN)
                    self.stable = np.zeros(len(sensed), dtype=int)
                    self.cool_latched = np.zeros(len(sensed), dtype=bool)
                    self.heat_latched = np.zeros(len(sensed), dtype=bool)
                for due, prediction in self.pending_forecasts:
                    if due == self.decisions and occupied:
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if not (occupied and hour >= self.schedule.morning + 3 and (len(self.errors) >= 24)):
                    self.cool_latched[:] = False
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        entry = (self.stable >= 12) & (model.accepted_updates >= 200)
                        safe = (np.minimum(sensed, current) >= low + 0.02) & (np.maximum(sensed, current) <= high - 0.02)
                        self.cool_latched = (self.cool_latched | entry) & safe
                        ready = self.cool_latched
                        self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                        target[ready] = np.clip(risk[ready] + 0.04, 0.08, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

    class DualRiskPolicy(_DualParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.heat_margin = None
            self.heating_changes = 0
            self.first_heating_change = None
            prepare = self.core.prepare

            def dual_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                if self.heat_margin is None:
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                    self.hourly_surplus = np.zeros((24, model.n))
                    self.hourly_samples = np.zeros((24, model.n), dtype=int)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                if not (occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24)):
                    self.heat_latched[:] = False
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    entry = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    _, high = self.core.interface.meta['comfort_temp_window']
                    safe = (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.02) & (np.maximum(ctx['current'], ctx['state']['temperature']) <= high - 0.02)
                    self.heat_latched = (self.heat_latched | entry) & safe
                    ready = self.heat_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(2 * risk[ready] + 0.04, 0.08, 0.3)
                    slot = int(hour) % 24
                    measured = ctx['state']['temperature'] - low
                    learn = ready & self.feedback_delivered & np.isfinite(measured)
                    first = learn & (self.hourly_samples[slot] == 0)
                    self.hourly_surplus[slot, first] = measured[first]
                    self.hourly_surplus[slot, learn] += 0.2 * (measured[learn] - self.hourly_surplus[slot, learn])
                    self.hourly_samples[slot, learn] += 1
                    eligible = ready & (self.hourly_samples[slot] >= 6) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.12)
                    correction = np.clip(self.hourly_surplus[slot] - 0.12, 0, 0.1)
                    before = target.copy()
                    target[eligible] = np.maximum(0.08, target[eligible] - correction[eligible])
                    self.feedback_zone_steps += int(np.count_nonzero(target < before - 1e-10))
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy

    _HourlyParent = ThermalIntervalPolicy

    class HourlyHeatPolicy(_HourlyParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.feedback_queue = []
            self.feedback_delivered = False
            self.feedback_zone_steps = 0
            finish = self.core.finish

            def record_final(ctx, plan):
                q = plan['capacity'] * (plan['discharge'] - ctx['current']) / 1000
                self.feedback_queue.append(q > 0.1)
                return finish(ctx, plan)
            self.core.finish = record_final

        def get_action(self, obs):
            self.feedback_delivered = self.feedback_queue.pop(0) if len(self.feedback_queue) >= 2 else False
            return super().get_action(obs)

    ThermalIntervalPolicy = HourlyHeatPolicy


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

HourlyHeatlearnPolicyImplementation = _build_hourly_heatlearn()


# ===== fail_startup_memory: direct implementation =====
def _build_fail_startup_memory():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low + self.start_reserve
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = self.preheat_request[heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action

    COOLING_MODE = 'state'

    _CoolingParent = ThermalIntervalPolicy

    class StateCoolingPolicy(_CoolingParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.cool_margin = None
            self.stable = None
            self.hysteresis_retained = 0
            self.errors = []
            self.pending_forecasts = []
            self.changed_zone_steps = 0
            self.first_intervention = None
            prepare, finish = (self.core.prepare, self.core.finish)

            def cooling_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                sensed = ctx['state']['temperature']
                if self.cool_margin is None:
                    self.cool_margin = np.full(len(sensed), HIGH_MARGIN)
                    self.stable = np.zeros(len(sensed), dtype=int)
                    self.cool_latched = np.zeros(len(sensed), dtype=bool)
                    self.heat_latched = np.zeros(len(sensed), dtype=bool)
                for due, prediction in self.pending_forecasts:
                    if due == self.decisions and occupied:
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if not (occupied and hour >= self.schedule.morning + 3 and (len(self.errors) >= 24)):
                    self.cool_latched[:] = False
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        entry = (self.stable >= 12) & (model.accepted_updates >= 200)
                        safe = (np.minimum(sensed, current) >= low + 0.02) & (np.maximum(sensed, current) <= high - 0.02)
                        self.cool_latched = (self.cool_latched | entry) & safe
                        ready = self.cool_latched
                        self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                        target[ready] = np.clip(risk[ready] + 0.04, 0.08, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

    class DualRiskPolicy(_DualParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.heat_margin = None
            self.heating_changes = 0
            self.first_heating_change = None
            prepare = self.core.prepare

            def dual_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                if self.heat_margin is None:
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                    self.hourly_surplus = np.zeros((24, model.n))
                    self.hourly_samples = np.zeros((24, model.n), dtype=int)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                if not (occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24)):
                    self.heat_latched[:] = False
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    entry = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    _, high = self.core.interface.meta['comfort_temp_window']
                    safe = (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.02) & (np.maximum(ctx['current'], ctx['state']['temperature']) <= high - 0.02)
                    self.heat_latched = (self.heat_latched | entry) & safe
                    ready = self.heat_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(1.414 * risk[ready] + 0.04, 0.08, 0.3)
                    slot = int(hour) % 24
                    measured = ctx['state']['temperature'] - low
                    learn = ready & self.feedback_delivered & np.isfinite(measured)
                    first = learn & (self.hourly_samples[slot] == 0)
                    self.hourly_surplus[slot, first] = measured[first]
                    self.hourly_surplus[slot, learn] += 0.186 * (measured[learn] - self.hourly_surplus[slot, learn])
                    self.hourly_samples[slot, learn] += 1
                    eligible = ready & (self.hourly_samples[slot] >= 4) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.12)
                    correction = np.clip(self.hourly_surplus[slot] - 0.086, 0, 0.138)
                    before = target.copy()
                    target[eligible] = np.maximum(0.08, target[eligible] - correction[eligible])
                    self.feedback_zone_steps += int(np.count_nonzero(target < before - 1e-10))
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy

    _HourlyParent = ThermalIntervalPolicy

    class HourlyHeatPolicy(_HourlyParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.feedback_queue = []
            self.feedback_delivered = False
            self.feedback_zone_steps = 0
            finish = self.core.finish

            def record_final(ctx, plan):
                q = plan['capacity'] * (plan['discharge'] - ctx['current']) / 1000
                self.feedback_queue.append(q > 0.1)
                return finish(ctx, plan)
            self.core.finish = record_final

        def get_action(self, obs):
            self.feedback_delivered = self.feedback_queue.pop(0) if len(self.feedback_queue) >= 2 else False
            return super().get_action(obs)

    ThermalIntervalPolicy = HourlyHeatPolicy

    _AdaptivePreheatParent = ThermalIntervalPolicy

    class AdaptivePreheatPolicy(_AdaptivePreheatParent):

        def optimal_start(self, context, clock):
            heating, cooling = super().optimal_start(context, clock)
            capacity = context['heating_capacity_kw']
            self.preheat_request = KAPPA * capacity
            if heating.any():
                model = self.core.adapter.model
                n = min(clock['until_start'], 192)
                x, m = (context['current'], context['planning_mass'])
                outside = float(context['state']['outside'].mean())
                free, _ = model.rollout(x, m, outside, 0.0, False, n)
                unit, _ = model.rollout(x, m, outside, 1.0, False, n)
                gain = np.maximum(unit - free, 0.0001)
                low, _ = self.core.interface.meta['comfort_temp_window']
                required = (low + 0.05 + self.start_reserve - free) / gain
                self.preheat_request = np.clip(required, 0.4 * capacity, capacity)
                self.adaptive_preheat_zone_steps += int(heating.sum())
            return (heating, cooling)

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.adaptive_preheat_zone_steps = 0

    ThermalIntervalPolicy = AdaptivePreheatPolicy

    _StartupParent = ThermalIntervalPolicy

    class StartupMemoryPolicy(_StartupParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.start_history = []
            self.start_pending = None
            self.start_day = None
            self.start_recorded = False
            self.start_reserve = np.zeros(len(self.core.interface.vavs))
            self.reserve_zone_steps = 0

        def get_action(self, obs):
            schedule = self.schedule
            angle = np.arctan2(obs[schedule.index['hod_sin_000']], obs[schedule.index['hod_cos_000']]) % (2 * np.pi)
            hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
            day_angle = np.arctan2(obs[schedule.index['dow_sin_000']], obs[schedule.index['dow_cos_000']]) % (2 * np.pi)
            day = round(float(day_angle * 7 / (2 * np.pi))) % 7
            if day != self.start_day:
                self.start_pending = None
                self.start_recorded = False
                self.start_day = day
            if day < 5 and schedule.morning <= hour < schedule.morning + 1:
                low, _ = self.core.interface.meta['comfort_temp_window']
                if self.start_pending is None:
                    self.start_pending = self.core.interface.snapshot(obs)['temperature'] - low
                count = float(obs[schedule.index['num_occupants']]) * (schedule.occupancy_norm + 1) + schedule.occupancy_norm
                if count > 0.001 and (not self.start_recorded):
                    self.start_history.append(self.start_pending.copy())
                    self.start_history = self.start_history[-2:]
                    self.start_recorded = True
                    self.start_reserve[:] = 0
                    if len(self.start_history) == 2:
                        previous = np.asarray(self.start_history)
                        repeated = (previous < -0.05).all(axis=0)
                        self.start_reserve[repeated] = np.clip(-previous.mean(axis=0)[repeated], 0, 0.2)
            return super().get_action(obs)

    ThermalIntervalPolicy = StartupMemoryPolicy

    return ThermalIntervalPolicy

FailStartupMemoryPolicyImplementation = _build_fail_startup_memory()


# ===== fail_implicit_airside: direct implementation =====
def _build_fail_implicit_airside():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        ids = list(vav_ids)
        theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
        info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
        if not np.isfinite(first_outside_k):
            raise ValueError('Initial outside temperature must be finite')
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            info['reason'] = 'missing_or_non_2d_zone_map'
            return (theta, info)
        grid = np.asarray(zone_map)
        if not np.isin(grid, [0, 1, 2]).all():
            info['reason'] = 'invalid_zone_map_values'
            return (theta, info)
        try:
            from scipy import ndimage
        except ImportError:
            info['reason'] = 'scipy_unavailable'
            return (theta, info)
        structure = ndimage.generate_binary_structure(2, 1)
        labels, count = ndimage.label(grid == 0, structure=structure)
        numbers = []
        for name in ids:
            prefix, sep, number = name.rpartition('_')
            if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
                info['reason'] = 'unmatched_room_number'
                return (theta, info)
            numbers.append(int(number))
        exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
        n, e = (sizes[numbers], exposed[numbers])
        scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
        usable = n > 50
        theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
        theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
        info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
        return (theta, info)

    class ZoneThermalModel:
        """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
        FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

        def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
            self.vavs = tuple(vav_ids)
            self.n = len(self.vavs)
            if self.n == 0 or len(set(self.vavs)) != self.n:
                raise ValueError('Require nonempty unique zone identifiers')
            initial = self._vector(initial_temperature_k)
            if not np.isfinite(initial).all():
                raise ValueError('Initial zone temperatures must be finite')
            self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
            self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
            self.mass = initial.copy()
            self.disturbance = np.zeros(self.n)
            self.accepted_updates = np.zeros(self.n, dtype=int)

        def _vector(self, value):
            return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

        def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
            temp = self._vector(temperature_k)
            mass = self.mass if mass_k is None else self._vector(mass_k)
            return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

        def fit_transition(self, features, measured_delta_k, disturbance_active):
            """Consume an already time-aligned transition, never a future label.

            Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
            The activation mask is supplied by the future schedule layer.
            """
            phi = np.asarray(features, dtype=float)
            if phi.shape != (self.n, 6):
                raise ValueError('Expected features with shape (zones, 6)')
            delta = self._vector(measured_delta_k)
            active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
            self.disturbance[~active] = 0
            valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
            for i in np.flatnonzero(valid):
                x, p = (phi[i], self.cov[i])
                residual = delta[i] - self.theta[i] @ x
                px = p @ x
                denominator = FORGETTING + x @ px
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                if active[i]:
                    self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
                gain = px / denominator
                self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
                self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
                self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
                trace = np.trace(self.cov[i])
                if trace > 1:
                    self.cov[i] /= trace
                self.accepted_updates[i] += 1
            return valid

        def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
            """One numerical model step; does not mutate learning or mass."""
            temp = self._vector(temperature_k)
            phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
            return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

        def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
            """Frozen-coefficient forecast; the caller decides where bias is added."""
            if not isinstance(steps, int) or steps < 0:
                raise ValueError('Forecast steps must be a nonnegative integer')
            temp, mass = (self._vector(temperature_k), self._vector(mass_k))
            for _ in range(steps):
                temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
                mass += (temp - mass) / SLAB_STEPS
            return (temp, mass)

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
        """Public metadata/observation/action translation; no simulator access."""

        def __init__(self, metadata):
            self.meta = metadata
            self.names = tuple(metadata['observation_field_names'])
            self.indices = {name: i for i, name in enumerate(self.names)}
            self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
            rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
            if not rooms or len(set(rooms)) != len(rooms):
                raise ValueError('Require nonempty, disjoint AHU zone assignments')
            self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
            self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
            self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

        def read(self, obs, device, measurement):
            key = f'{device}_{measurement}' if device else None
            normalization_key = measurement
            if key not in self.indices:
                suffix = '_' + key if key else '_' + measurement
                matches = [name for name in self.names if name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
                if device:
                    normalization_key = key
                key = matches[0]
            value = float(obs[self.indices[key]])
            norm = self.meta['observation_normalization_metadata'].get(normalization_key)
            if norm:
                value = value * norm['sample_std'] + norm['sample_mean']
            if not np.isfinite(value):
                raise ValueError(f'Non-finite public input: {key}')
            return value

        def snapshot(self, obs):
            if np.shape(obs) != (len(self.names),):
                raise ValueError('Observation width differs from metadata')
            temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
            full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
            if np.any(full <= 0):
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
            action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

        def encode(self, plan):
            action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
            for i, ahu in enumerate(self.ahus):
                action['discrete_action'][i] = int(plan['running'][i])
                for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                    self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
            for j, vav in enumerate(self.vavs):
                indices = self.meta['zone_action_indices'][vav]
                for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                    self._set(action, indices[field], field, plan[key][j])
            action['discrete_action'][-1] = int(plan['pump'] > 0)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
            return action

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, model):
            self.model = model
            self.previous_sensor = self.last_command = self.pending = None
            self.ready_to_commit = False
            self.decisions = 0
            self.last_fit_command_step = None

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly one issued command per observation')
            m = self.model
            sensed = m._vector(sensed)
            if not np.isfinite(sensed).all():
                raise ValueError('Zone sensor must be finite')
            if self.pending is not None:
                phi, base, command_step = self.pending
                m.fit_transition(phi, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                command = self.last_command
                heat = command['capacity'] * (command['discharge'] - sensed) / 1000
                phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
                self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), command['step'])
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

        def commit(self, capacity, discharge, outside, scheduled):
            if not self.ready_to_commit:
                raise RuntimeError('Observe before committing a command')
            m = self.model
            c, td = (m._vector(capacity), m._vector(discharge))
            if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
                raise ValueError('Non-finite or negative command capacity')
            if not np.isfinite(outside):
                raise ValueError('Non-finite outside temperature')
            self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
            self.decisions += 1
            self.ready_to_commit = False

    def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
        if not occupied:
            return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
        free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
        unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
        gain = np.maximum(unit - free, 0.0001)
        center = free + HORIZON * model.disturbance
        heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
        lo = np.clip((low - center) / gain, -cooling, heating)
        hi = np.clip((high - center) / gain, -cooling, heating)
        return (lo, np.maximum(hi, lo))

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, members):
            self.members = tuple((np.asarray(i, dtype=int) for i in members))

        def capacities(self, temp, full, outside, water):
            water = max(float(water), 310.0)
            heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
            maximum_water = WATER_FACTOR * np.sqrt(20)
            for a, idx in enumerate(self.members):
                mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
                supply = min(mixed, 305.0)
                optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
                discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
                heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
                cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
            return (heating, cooling)

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc, return_k=None):
            mixed = recirc * (temp.mean() if return_k is None else return_k) + (1 - recirc) * outside
            supply = min(mixed, sat)
            kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
            cooling = (hi < 0) & (temp > supply + 0.2)
            desired = np.zeros(len(temp))
            desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
            heating = ~cooling & (lo > 0)
            desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
            pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
            available = full * np.sqrt(pressure / 2000)
            delivered_c = np.clip(desired, 0.1 * available, available)
            needs_reheat = delivered_c * (supply - temp) / 1000 < lo
            required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
            effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
            water_c = effectiveness * delivered_c
            discharge = supply + effectiveness * (water - supply)
            heat = delivered_c * (discharge - temp) / 1000
            volume = delivered_c.sum() / AIR_CAPACITY
            cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
            return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

        def map_intervals(self, temp, full, outside, water, lo, hi):
            temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
            if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
                raise ValueError('Expected matching per-zone vectors')
            if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
                raise ValueError('Require finite temperature and positive design capacity')
            if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
                raise ValueError('Invalid heat interval')
            water = max(float(water), 310.0)
            n, k = (len(temp), len(self.members))
            plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
            for a, idx in enumerate(self.members):
                if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                    plan['candidate_costs'].append([])
                    continue
                plan['running'][a] = True
                returned = temp[idx].mean()
                sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
                candidates = []
                for sat in sats:
                    recirc = 0.7
                    if sat != 305 and outside[a] < returned - 1:
                        recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                    candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
                chosen = min(candidates, key=lambda item: item['cost'])
                plan['candidate_costs'].append([item['cost'] for item in candidates])
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
            water_c = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
            plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
            return plan

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
            self.adapter = None

        def step(self, obs, *, scheduled, occupied, disturbance_active):
            context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            state = context['state']
            plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            return (self.finish(context, plan), {**context, 'plan': plan})

        def prepare(self, obs, *, scheduled, occupied, disturbance_active):
            interface = self.interface
            state = interface.snapshot(obs)
            outside = float(state['outside'].mean())
            if self.adapter is None:
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

        def __init__(self, metadata):
            self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
            self.morning = float(metadata['morning_start_hour'])
            self.evening = float(metadata['evening_start_hour'])
            self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
            self.day = None
            self.holiday = self.departed = False
            self.hot_today = self.cooling_yesterday = False
            self.cooling_steps = 0

        def read(self, obs):

            def phase(prefix, period):
                angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
                return float(angle * period / (2 * np.pi))
            hour = round(phase('hod', 24) * 12) % 288 / 12
            day = round(phase('dow', 7)) % 7
            if day != self.day:
                self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
                self.hot_today, self.cooling_steps = (False, 0)
                self.holiday = self.departed = False
                self.day = day
            count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
            if not np.isfinite(count):
                raise ValueError('Non-finite occupant count')
            present = count > 0.001
            scheduled = day < 5 and self.morning <= hour < self.evening
            if day < 5 and (not present):
                if self.morning + HOLIDAY_WAIT <= hour < 12:
                    self.holiday = True
                if 13 <= hour < self.evening:
                    self.departed = True
            occupied = present or (scheduled and (not self.holiday) and (not self.departed))
            starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
            until = int(round(min(starts)))
            trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
            return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

        def record(self, outside, plan, occupied):
            self.hot_today |= bool(np.max(outside) > 295)
            if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
                self.cooling_steps += 1

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
            self.decisions = 0
            self.start_heat = self.start_cool = None
            self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
            self.last_diagnostics = {}

        def optimal_start(self, context, clock):
            n = len(context['current'])
            heating = np.zeros(n, bool)
            cooling = np.zeros(n, bool)
            remaining = clock['until_start']
            if not clock['occupied'] and 2 < remaining < 432:
                if self.decisions % 3 == 0 or self.start_heat is None:
                    model = self.core.adapter.model
                    temp = context['current'].copy()
                    mass = context['planning_mass'].copy()
                    free, unit = (temp.copy(), temp.copy())
                    fm, um = (mass.copy(), mass.copy())
                    outside = float(context['state']['outside'].mean())
                    for step in range(min(remaining, 192)):
                        free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                        unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                    gain = np.maximum(unit - free, 0)
                    low, high = self.core.interface.meta['comfort_temp_window']
                    self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                    self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
                heating, cooling = (self.start_heat, self.start_cool)
            else:
                self.start_heat = self.start_cool = None
            return (heating, cooling)

        def get_action(self, obs):
            clock = self.schedule.read(obs)
            context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
            state = context['state']
            current = context['current']
            low, high = self.core.interface.meta['comfort_temp_window']
            heating, cooling = self.optimal_start(context, clock)
            if not clock['occupied'] and clock['until_start'] <= 2:
                context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
            else:
                context['lo_kw'][heating] = self.preheat_request[heating]
                context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
            plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
            self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
            flushes = 0
            if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
                for a, idx in enumerate(self.core.interface.members):
                    observed = state['temperature'][idx]
                    returned, outdoor = (observed.mean(), state['outside'][a])
                    if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                        continue
                    recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                    damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                    plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                    plan['damper'][idx] = damper
                    plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                    plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                    plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                    flushes += 1
            if clock['trim']:
                plan['running'][:] = False
                plan['pressure'][:] = 0
                for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                    plan[key][:] = 0
                plan['discharge'][:] = current
                plan['pump'] = 0.0
                flushes = 0
            self.schedule.record(state['outside'], plan, clock['occupied'])
            action = self.core.finish(context, plan)
            self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
            self.stats['flush_ahu_steps'] += flushes
            self.stats['evening_trim_steps'] += int(clock['trim'])
            self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
            self.decisions += 1
            return action

    COOLING_MODE = 'state'

    _CoolingParent = ThermalIntervalPolicy

    class StateCoolingPolicy(_CoolingParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.cool_margin = None
            self.stable = None
            self.hysteresis_retained = 0
            self.errors = []
            self.pending_forecasts = []
            self.changed_zone_steps = 0
            self.first_intervention = None
            prepare, finish = (self.core.prepare, self.core.finish)

            def cooling_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                sensed = ctx['state']['temperature']
                if self.cool_margin is None:
                    self.cool_margin = np.full(len(sensed), HIGH_MARGIN)
                    self.stable = np.zeros(len(sensed), dtype=int)
                    self.cool_latched = np.zeros(len(sensed), dtype=bool)
                    self.heat_latched = np.zeros(len(sensed), dtype=bool)
                for due, prediction in self.pending_forecasts:
                    if due == self.decisions and occupied:
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if not (occupied and hour >= self.schedule.morning + 3 and (len(self.errors) >= 24)):
                    self.cool_latched[:] = False
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        entry = (self.stable >= 12) & (model.accepted_updates >= 200)
                        safe = (np.minimum(sensed, current) >= low + 0.02) & (np.maximum(sensed, current) <= high - 0.02)
                        self.cool_latched = (self.cool_latched | entry) & safe
                        ready = self.cool_latched
                        self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                        target[ready] = np.clip(risk[ready] + 0.04, 0.08, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

    class DualRiskPolicy(_DualParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.heat_margin = None
            self.heating_changes = 0
            self.first_heating_change = None
            prepare = self.core.prepare

            def dual_prepare(obs, *, scheduled, occupied, disturbance_active):
                ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
                model = self.core.adapter.model
                if self.heat_margin is None:
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                    self.hourly_surplus = np.zeros((24, model.n))
                    self.hourly_samples = np.zeros((24, model.n), dtype=int)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                if not (occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24)):
                    self.heat_latched[:] = False
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    entry = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    _, high = self.core.interface.meta['comfort_temp_window']
                    safe = (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.02) & (np.maximum(ctx['current'], ctx['state']['temperature']) <= high - 0.02)
                    self.heat_latched = (self.heat_latched | entry) & safe
                    ready = self.heat_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(1.414 * risk[ready] + 0.04, 0.08, 0.3)
                    slot = int(hour) % 24
                    measured = ctx['state']['temperature'] - low
                    learn = ready & self.feedback_delivered & np.isfinite(measured)
                    first = learn & (self.hourly_samples[slot] == 0)
                    self.hourly_surplus[slot, first] = measured[first]
                    self.hourly_surplus[slot, learn] += 0.186 * (measured[learn] - self.hourly_surplus[slot, learn])
                    self.hourly_samples[slot, learn] += 1
                    eligible = ready & (self.hourly_samples[slot] >= 4) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.12)
                    correction = np.clip(self.hourly_surplus[slot] - 0.086, 0, 0.138)
                    before = target.copy()
                    target[eligible] = np.maximum(0.08, target[eligible] - correction[eligible])
                    self.feedback_zone_steps += int(np.count_nonzero(target < before - 1e-10))
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy

    _HourlyParent = ThermalIntervalPolicy

    class HourlyHeatPolicy(_HourlyParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.feedback_queue = []
            self.feedback_delivered = False
            self.feedback_zone_steps = 0
            finish = self.core.finish

            def record_final(ctx, plan):
                q = plan['capacity'] * (plan['discharge'] - ctx['current']) / 1000
                self.feedback_queue.append(q > 0.1)
                return finish(ctx, plan)
            self.core.finish = record_final

        def get_action(self, obs):
            self.feedback_delivered = self.feedback_queue.pop(0) if len(self.feedback_queue) >= 2 else False
            return super().get_action(obs)

    ThermalIntervalPolicy = HourlyHeatPolicy

    _AdaptivePreheatParent = ThermalIntervalPolicy

    class AdaptivePreheatPolicy(_AdaptivePreheatParent):

        def optimal_start(self, context, clock):
            heating, cooling = super().optimal_start(context, clock)
            capacity = context['heating_capacity_kw']
            self.preheat_request = KAPPA * capacity
            if heating.any():
                model = self.core.adapter.model
                n = min(clock['until_start'], 192)
                x, m = (context['current'], context['planning_mass'])
                outside = float(context['state']['outside'].mean())
                free, _ = model.rollout(x, m, outside, 0.0, False, n)
                unit, _ = model.rollout(x, m, outside, 1.0, False, n)
                gain = np.maximum(unit - free, 0.0001)
                low, _ = self.core.interface.meta['comfort_temp_window']
                required = (low + 0.05 - free) / gain
                self.preheat_request = np.clip(required, 0.4 * capacity, capacity)
                self.adaptive_preheat_zone_steps += int(heating.sum())
            return (heating, cooling)

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.adaptive_preheat_zone_steps = 0

    ThermalIntervalPolicy = AdaptivePreheatPolicy

    _FlowMixBase = AirWaterPlant

    class FlowMixPlant(_FlowMixBase):

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            baseline = _FlowMixBase._group(temp, full, outside, water, lo, hi, sat, recirc)
            returned = float(temp.mean())
            result = baseline
            for _ in range(8):
                share = 0.7
                if sat != 305 and outside < returned - 1:
                    share = float(np.clip(1 - (returned - sat) / (returned - outside), 0, 0.7))
                result = _FlowMixBase._group(temp, full, outside, water, lo, hi, sat, share, return_k=returned)
                flow = result['capacity']
                if flow.sum() <= 0:
                    return baseline
                actual_return = float(np.dot(flow, temp) / flow.sum())
                if abs(actual_return - returned) < 0.001:
                    return result
                returned = actual_return
            return baseline

    AirWaterPlant = FlowMixPlant

    class ImplicitAirsideAdapter(DelayedStateAdapter):

        def observe(self, sensed, disturbance_active):
            if self.ready_to_commit:
                raise RuntimeError('Commit exactly once')
            m = self.model
            sensed = m._vector(sensed)
            if self.pending is not None:
                phi, base, command_step, capacity = self.pending
                fitted = phi.copy()
                fitted[:, 1] -= capacity * (sensed - base) / 1000
                m.fit_transition(fitted, sensed - base, disturbance_active)
                self.last_fit_command_step = command_step
            m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
            if self.previous_sensor is not None:
                m.mass += (sensed - m.mass) / SLAB_STEPS
            if self.last_command is None:
                self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
            else:
                cmd = self.last_command
                heat = cmd['capacity'] * (cmd['discharge'] - sensed) / 1000
                phi = m.features(sensed, cmd['outside'], heat, cmd['scheduled'], m.mass)
                delta = (np.einsum('ij,ij->i', m.theta, phi) + m.disturbance) / (1 + m.theta[:, 1] * cmd['capacity'] / 1000)
                self.current = sensed + delta
                self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
                self.pending = (phi.copy(), sensed.copy(), cmd['step'], cmd['capacity'].copy())
            self.previous_sensor = sensed.copy()
            self.ready_to_commit = True
            return (self.current.copy(), self.planning_mass.copy())

    DelayedStateAdapter = ImplicitAirsideAdapter

    _ImplicitPlantParent = AirWaterPlant

    class ImplicitAirsidePlant(_ImplicitPlantParent):

        def map_intervals(self, temp, full, outside, water, lo, hi):
            plan = super().map_intervals(temp, full, outside, water, lo, hi)
            ctx = getattr(self, 'implicit_context', None)
            if ctx is None or not np.any(np.isfinite(lo) | np.isfinite(hi)):
                return plan
            model, mass, scheduled = ctx
            for _ in range(2):
                c, td = (plan['capacity'], plan['discharge'])
                q = c * (td - temp) / 1000
                phi = model.features(temp, float(outside.mean()), q, scheduled, mass)
                delta = (np.einsum('ij,ij->i', model.theta, phi) + model.disturbance) / (1 + model.theta[:, 1] * c / 1000)
                if not np.isfinite(delta).all() or np.max(abs(delta)) > 0.5:
                    return super().map_intervals(temp, full, outside, water, lo, hi)
                shift = c * delta / 1000
                plan = super().map_intervals(temp, full, outside, water, lo + shift, hi + shift)
            return plan

    AirWaterPlant = ImplicitAirsidePlant

    _ImplicitCoreParent = ThermalControlCore

    class ImplicitAirsideCore(_ImplicitCoreParent):

        def prepare(self, *args, **kwargs):
            ctx = super().prepare(*args, **kwargs)
            self.plant.implicit_context = (self.adapter.model, ctx['planning_mass'], ctx['scheduled'])
            return ctx

    ThermalControlCore = ImplicitAirsideCore

    return ThermalIntervalPolicy

FailImplicitAirsidePolicyImplementation = _build_fail_implicit_airside()


class TransferPolicy:
    """Starter-kit entrypoint. Select one method; never combines all methods."""
    METHOD = DEFAULT_METHOD
    name = "transfer"

    def __init__(self, building_meta_data, action_spec=None, *, method=None):
        self.method = self.METHOD if method is None else method
        if self.method not in _IMPLEMENTATIONS:
            raise ValueError(f"Unknown method {self.method!r}; choose one of {tuple(METHODS)}")
        self._controller = _IMPLEMENTATIONS[self.method](building_meta_data, action_spec)

    def get_action(self, obs):
        return self._controller.get_action(obs)

def method_info(method):
    """Return a copy of source identity; never load a source file."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {tuple(METHODS)}")
    return dict(METHODS[method])

def _controller_class(method):
    method_info(method)
    return _IMPLEMENTATIONS[method]


class RuleV2Policy(TransferPolicy):
    """Select the rule_v2 controller."""
    METHOD = 'rule_v2'
    name = 'rule_v2'


class AdaptiveRlsPolicy(TransferPolicy):
    """Select the adaptive_rls controller."""
    METHOD = 'adaptive_rls'
    name = 'adaptive_rls'


class DualHysteresisPolicy(TransferPolicy):
    """Select the dual_hysteresis controller."""
    METHOD = 'dual_hysteresis'
    name = 'dual_hysteresis'


class ThermalIntervalTunedPolicy(TransferPolicy):
    """Select the thermal_interval_tuned controller."""
    METHOD = 'thermal_interval_tuned'
    name = 'thermal_interval_tuned'


class StateCoolingPolicy(TransferPolicy):
    """Select the state_cooling controller."""
    METHOD = 'state_cooling'
    name = 'state_cooling'


class AdaptiveMpcPolicy(TransferPolicy):
    """Select the adaptive_mpc controller."""
    METHOD = 'adaptive_mpc'
    name = 'adaptive_mpc'


class ThermalIntervalPolicy(TransferPolicy):
    """Select the thermal_interval controller."""
    METHOD = 'thermal_interval'
    name = 'thermal_interval'


class AwarePolicy(TransferPolicy):
    """Select the aware controller."""
    METHOD = 'aware'
    name = 'aware'


class DualRiskPolicy(TransferPolicy):
    """Select the dual_risk controller."""
    METHOD = 'dual_risk'
    name = 'dual_risk'


class JointEconomizerPolicy(TransferPolicy):
    """Select the joint_economizer controller."""
    METHOD = 'joint_economizer'
    name = 'joint_economizer'


class FineSatPreheatPolicy(TransferPolicy):
    """Select the fine_sat_preheat controller."""
    METHOD = 'fine_sat_preheat'
    name = 'fine_sat_preheat'


class ScheduleRefinedPolicy(TransferPolicy):
    """Select the schedule_refined controller."""
    METHOD = 'schedule_refined'
    name = 'schedule_refined'


class PressureV4Policy(TransferPolicy):
    """Select the pressure_v4 controller."""
    METHOD = 'pressure_v4'
    name = 'pressure_v4'


class RuleV3Policy(TransferPolicy):
    """Select the rule_v3 controller."""
    METHOD = 'rule_v3'
    name = 'rule_v3'


class HourlyHeatlearnPolicy(TransferPolicy):
    """Select the hourly_heatlearn controller."""
    METHOD = 'hourly_heatlearn'
    name = 'hourly_heatlearn'


class FailStartupMemoryPolicy(TransferPolicy):
    """Select the fail_startup_memory controller."""
    METHOD = 'fail_startup_memory'
    name = 'fail_startup_memory'


class FailImplicitAirsidePolicy(TransferPolicy):
    """Select the fail_implicit_airside controller."""
    METHOD = 'fail_implicit_airside'
    name = 'fail_implicit_airside'


_IMPLEMENTATIONS = {
    'rule_v2': RuleV2PolicyImplementation,
    'adaptive_rls': AdaptiveRlsPolicyImplementation,
    'dual_hysteresis': DualHysteresisPolicyImplementation,
    'thermal_interval_tuned': ThermalIntervalTunedPolicyImplementation,
    'state_cooling': StateCoolingPolicyImplementation,
    'adaptive_mpc': AdaptiveMpcPolicyImplementation,
    'thermal_interval': ThermalIntervalPolicyImplementation,
    'aware': AwarePolicyImplementation,
    'dual_risk': DualRiskPolicyImplementation,
    'joint_economizer': JointEconomizerPolicyImplementation,
    'fine_sat_preheat': FineSatPreheatPolicyImplementation,
    'schedule_refined': ScheduleRefinedPolicyImplementation,
    'pressure_v4': PressureV4PolicyImplementation,
    'rule_v3': RuleV3PolicyImplementation,
    'hourly_heatlearn': HourlyHeatlearnPolicyImplementation,
    'fail_startup_memory': FailStartupMemoryPolicyImplementation,
    'fail_implicit_airside': FailImplicitAirsidePolicyImplementation,
}

METHOD_POLICIES = {
    'rule_v2': RuleV2Policy,
    'adaptive_rls': AdaptiveRlsPolicy,
    'dual_hysteresis': DualHysteresisPolicy,
    'thermal_interval_tuned': ThermalIntervalTunedPolicy,
    'state_cooling': StateCoolingPolicy,
    'adaptive_mpc': AdaptiveMpcPolicy,
    'thermal_interval': ThermalIntervalPolicy,
    'aware': AwarePolicy,
    'dual_risk': DualRiskPolicy,
    'joint_economizer': JointEconomizerPolicy,
    'fine_sat_preheat': FineSatPreheatPolicy,
    'schedule_refined': ScheduleRefinedPolicy,
    'pressure_v4': PressureV4Policy,
    'rule_v3': RuleV3Policy,
    'hourly_heatlearn': HourlyHeatlearnPolicy,
    'fail_startup_memory': FailStartupMemoryPolicy,
    'fail_implicit_airside': FailImplicitAirsidePolicy,
}

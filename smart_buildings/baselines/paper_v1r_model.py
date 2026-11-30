"""v1r model equations reconstructed from arXiv:2611.33656v1, Sec.4/A/B.

Foundation only: not an action policy. Callers must align delayed labels with
commands k-2; this numerical core does not guess observation timing or schedule.
No simulator imports, paths, building IDs, saved fits, or old MPC fallback are used.
"""

import numpy as np


GLOBAL_PRIOR = np.array([.018, .115, .31, .05, .3, .08])
INITIAL_COVARIANCE = np.diag([1e-5, 1e-3, 1e-3, 1e-3, 1e-2, 1e-3])
FORGETTING = .9995
SLAB_STEPS = 24
DISTURBANCE_STEPS = 7.28


def floorplan_prior(vav_ids, zone_map, first_outside_k):
    """Paper Sec.4.2/B.12/B.13: four-connected rooms, two-step exterior reach.

    Return explicit diagnostics for global fallbacks. Invalid VAV numbering
    falls back for ALL rooms, as Appendix A specifies, rather than guessing.
    """
    ids = list(vav_ids)
    theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
    info = {"mode": "global", "reason": None, "room_cells": [], "exterior_cells": []}
    if not np.isfinite(first_outside_k):
        raise ValueError("Initial outside temperature must be finite")
    if zone_map is None or np.asarray(zone_map).ndim != 2:
        info["reason"] = "missing_or_non_2d_zone_map"
        return theta, info
    grid = np.asarray(zone_map)
    if not np.isin(grid, [0, 1, 2]).all():
        info["reason"] = "invalid_zone_map_values"
        return theta, info
    try:
        from scipy import ndimage
    except ImportError:
        info["reason"] = "scipy_unavailable"
        return theta, info
    structure = ndimage.generate_binary_structure(2, 1)
    labels, count = ndimage.label(grid == 0, structure=structure)
    numbers = []
    for name in ids:
        prefix, sep, number = name.rpartition("_")
        if prefix not in ("VAV", "room") or not sep or not number.isdigit() or not 1 <= int(number) <= count:
            info["reason"] = "unmatched_room_number"
            return theta, info
        numbers.append(int(number))
    exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
    n, e = sizes[numbers], exposed[numbers]
    scale = 1 - .65 * np.clip((first_outside_k - 278) / 15, 0, 1)
    usable = n > 50
    theta[usable, 0] = np.clip(1.1 * e[usable] / n[usable], 0, .05)
    theta[usable, 1] = np.clip(scale * 1000 / n[usable], .01, .5)
    info.update(mode="floorplan", room_cells=n.tolist(), exterior_cells=e.tolist(),
                small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
    return theta, info


class PaperV1RThermalModel:
    """Six-feature model, RLS safeguards and fast signed disturbance estimate."""

    FEATURES = ("outdoor_gap_k", "delivered_heat_kw", "slab_gap_k",
                "building_mean_gap_k", "scheduled_occupied", "constant")

    def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
        self.vavs = tuple(vav_ids)
        self.n = len(self.vavs)
        if self.n == 0 or len(set(self.vavs)) != self.n:
            raise ValueError("Require nonempty unique zone identifiers")
        initial = self._vector(initial_temperature_k)
        if not np.isfinite(initial).all():
            raise ValueError("Initial zone temperatures must be finite")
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
        return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw),
                                mass - temp, temp.mean() - temp,
                                self._vector(scheduled), np.ones(self.n)))

    def fit_transition(self, features, measured_delta_k, disturbance_active):
        """Consume an already time-aligned transition, never a future label.

        Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
        The activation mask is supplied by the future schedule layer.
        """
        phi = np.asarray(features, dtype=float)
        if phi.shape != (self.n, 6):
            raise ValueError("Expected features with shape (zones, 6)")
        delta = self._vector(measured_delta_k)
        active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
        self.disturbance[~active] = 0
        valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
        for i in np.flatnonzero(valid):
            x, p = phi[i], self.cov[i]
            residual = delta[i] - self.theta[i] @ x
            px = p @ x
            denominator = FORGETTING + x @ px
            if not np.isfinite(denominator) or denominator <= 0:
                continue
            if active[i]:
                self.disturbance[i] += np.clip(residual - self.disturbance[i], -.5, .5) / DISTURBANCE_STEPS
            gain = px / denominator
            self.theta[i] += gain * np.clip(residual, -.5, .5)
            self.theta[i, :4] = np.clip(self.theta[i, :4], [0, .002, 0, 0], [.05, .5, .8, .3])
            self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
            trace = np.trace(self.cov[i])
            if trace > 1:
                self.cov[i] /= trace
            self.accepted_updates[i] += 1
        return valid

    def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None,
                disturbance_k=0):
        """One numerical model step; does not mutate learning or mass."""
        temp = self._vector(temperature_k)
        phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
        return temp + np.einsum("ij,ij->i", self.theta, phi) + self._vector(disturbance_k)

    def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps,
                disturbance_k=0):
        """Frozen-coefficient forecast; the caller decides where bias is added."""
        if not isinstance(steps, int) or steps < 0:
            raise ValueError("Forecast steps must be a nonnegative integer")
        temp, mass = self._vector(temperature_k), self._vector(mass_k)
        for _ in range(steps):
            temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
            mass += (temp - mass) / SLAB_STEPS
        return temp, mass

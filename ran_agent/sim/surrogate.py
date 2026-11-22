"""Fast development surrogate, NOT Giulia or a calibrated challenge model.

19 hex sites, 20 MHz bandwidth, 3.5 GHz UMa-like pathloss, fixed 6 dB
shadowing, sector patterns, full-buffer interference and equal PRB sharing.
Faults affect physics after commanded settings; trials never mutate nominal state.
"""
import copy
import numpy as np
from .base import SimulatorBackend


class SurrogateBackend(SimulatorBackend):
    def __init__(self, scenario: dict):
        super().__init__(scenario)
        rng = np.random.default_rng(scenario.get("seed", 0))
        sites = [(q, r) for q in range(-2, 3) for r in range(-2, 3) if max(abs(q), abs(r), abs(q+r)) <= 2]
        sites.sort(key=lambda p: (max(abs(p[0]), abs(p[1]), abs(sum(p))), p))
        self._cells = []
        for i, (q, r) in enumerate(sites):
            for sector, bearing in enumerate((30, 150, 270)):
                self._cells.append(dict(name=f"cell_{3*i+sector}", site=i, x_m=500*(q+r/2), y_m=500*np.sqrt(3)*r/2,
                                        bearing_deg=bearing, tx_power_dBm=43., tilt_deg=6.,
                                        status="carrier_shutdown" if i in scenario.get("candidate_sites", []) else "active"))
        xy = np.array([[c["x_m"], c["y_m"]] for c in self._cells])
        origins = np.repeat(xy, 10, axis=0)
        radius = 260*np.sqrt(rng.random(len(origins)))
        angle = rng.uniform(0, 2*np.pi, len(origins))
        ue = origins + np.column_stack((radius*np.cos(angle), radius*np.sin(angle)))
        delta = ue[:, None, :] - xy[None, :, :]
        self.distance = np.maximum(np.linalg.norm(delta, axis=2), 10)
        self.azimuth = np.degrees(np.arctan2(delta[:, :, 0], delta[:, :, 1]))
        self.elevation = np.degrees(np.arctan2(23.5, self.distance))
        self.loss = 28 + 22*np.log10(np.sqrt(self.distance**2+23.5**2)) + 20*np.log10(3.5) + rng.normal(0, 6, self.distance.shape)

    def cells(self):
        return copy.deepcopy(self._cells)

    def simulate(self, changes):
        self.validate_changes(changes)
        cells = self.cells()
        for c in cells:
            c.update(changes.get(c["name"], {}))
        for fault in self.scenario.get("faults", []):
            c = next(c for c in cells if c["name"] == fault["cell"])
            if fault["type"] == "outage":
                c["status"] = "carrier_shutdown"
            elif fault["type"] == "power_drop":
                c["tx_power_dBm"] -= fault.get("value", 15)
            elif fault["type"] == "tilt_misconfig":
                c["tilt_deg"] += fault.get("value", 15)
            else:
                raise ValueError("Unknown fault type")
        active = np.array([c["status"] == "active" for c in cells])
        ptx = np.array([c["tx_power_dBm"] for c in cells])
        bearing = np.array([c["bearing_deg"] for c in cells])
        tilt = np.array([c["tilt_deg"] for c in cells])
        horizontal = ((self.azimuth-bearing+180) % 360)-180
        attenuation = np.minimum(30, 12*(horizontal/65)**2 + 12*((self.elevation-tilt)/10)**2)
        signal = 10**((ptx+17-attenuation-self.loss)/10)*active
        serving = signal.argmax(axis=1)
        strongest = signal[np.arange(len(signal)), serving]
        sinr = strongest/(signal.sum(axis=1)-strongest+10**(-94/10))
        db = 10*np.log10(np.maximum(sinr, 1e-12))
        counts = np.bincount(serving, minlength=57) if active.any() else np.zeros(57, dtype=int)
        rates = 20*np.minimum(np.log2(1+sinr), 7.4)/np.maximum(counts[serving], 1)
        power = float(np.sum(np.where(active, .13+4.7*10**((ptx-30)/10)/1000, .015)))
        report = {}
        for i, c in enumerate(cells):
            mask = serving == i
            report[c["name"]] = dict(status=c["status"], ues=int(counts[i]), throughput_Mbps=float(rates[mask].sum()),
                                      prb_usage=float(min(counts[i]/20, 1)), mean_sinr_dB=float(db[mask].mean()) if mask.any() and active[i] else -120.)
        return {"network": dict(mean_ue_throughput_Mbps=float(rates.mean()), p5_ue_throughput_Mbps=float(np.percentile(rates, 5)),
                                coverage_ratio=float(np.mean(db >= -6)), mean_sinr_dB=float(db.mean()), total_power_kW=power,
                                energy_efficiency_Mbps_per_kW=float(rates.sum()/power), num_ues=len(rates)), "cells": report}

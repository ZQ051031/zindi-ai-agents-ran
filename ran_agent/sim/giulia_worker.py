"""Run one Giulia (OpenGiuliaSLS) snapshot and print a KPI report as JSON.

Runs inside the Giulia Python environment (Python 3.11 + Sionna 2), one process per
simulation, because Giulia must own the main thread and keeps global state.

    echo '{"model": "3GPPTR38_901_5G", "seed": 0, "changes": {"cell_0": {"status": "carrier_shutdown"}}}' \
        | GIULIA_ROOT=third_party/OpenGiuliaSLS SHADOWING_FILES=third_party/shadowing python giulia_worker.py
"""
import contextlib
import json
import os
import sys
import time

# Giulia's tilt column is relative to the panel: 90 deg points perpendicular to the array.
TILT_OFFSET_DEG = 90.0
COVERAGE_SINR_DB = -6.0


def _apply(dedalo, cell, params):
    if "status" in params:
        dedalo.set_giulia_network_df_ep(cell, "radio_unit_initial_status", params["status"])
    if "tx_power_dBm" in params:
        dedalo.set_giulia_network_df_ep(cell, "BS_tx_power_max_dBm", float(params["tx_power_dBm"]))
    if "tilt_deg" in params:
        dedalo.set_giulia_network_df_ep(cell, "antenna_config_ver_beta_elec_downtilt_deg",
                                        TILT_OFFSET_DEG + float(params["tilt_deg"]))


def _config(df):
    out = []
    for _, r in df.iterrows():
        out.append({
            "name": r["name"], "site": int(r["site_ID"]),
            "x_m": round(float(r["position_x_m"]), 2), "y_m": round(float(r["position_y_m"]), 2),
            "bearing_deg": float(r["antenna_config_hor_alpha_mec_bearing_deg"]) % 360,
            "tx_power_dBm": float(r["BS_tx_power_max_dBm"]),
            "tilt_deg": float(r["antenna_config_ver_beta_elec_downtilt_deg"]) - TILT_OFFSET_DEG,
            "status": str(r["radio_unit_initial_status"]),
        })
    return out


def run(req):
    import numpy as np
    root = os.environ["GIULIA_ROOT"]
    sys.path.insert(0, root)
    os.chdir(root)
    import matplotlib
    matplotlib.use("Agg")
    from giulia.logger import set_log_level, parse_log_level
    set_log_level(parse_log_level(int(os.environ.get("GIULIA_LOG_LEVEL", 4))))
    from examples.giulia_EV import get_giulia_class
    from dedalo.dedalo import Dedalo

    t0 = time.perf_counter()
    model = req.get("model", "3GPPTR38_901_5G")
    seed = int(req.get("seed", 0))
    faults = req.get("faults", [])
    candidate_sites = set(req.get("candidate_sites", []))
    changes = req.get("changes", {})

    class TaskDedalo(Dedalo):
        def process_static(self, episode_index=0, **kw):
            df = self.giulia_obj.network_deployment_obj.df_ep
            for name, site in zip(df["name"], df["site_ID"]):
                if int(site) in candidate_sites:
                    _apply(self, name, {"status": "carrier_shutdown"})
            nominal = _config(df)
            for cell, params in changes.items():
                _apply(self, cell, params)
            # Faults are applied after commands so the agent cannot override them.
            for f in faults:
                row = df[df["name"] == f["cell"]].iloc[0]
                if f["type"] == "outage":
                    _apply(self, f["cell"], {"status": "carrier_shutdown"})
                elif f["type"] == "power_drop":
                    _apply(self, f["cell"], {"tx_power_dBm": float(row["BS_tx_power_max_dBm"]) - float(f["value"])})
                elif f["type"] == "tilt_misconfig":
                    tilt = float(row["antenna_config_ver_beta_elec_downtilt_deg"]) - TILT_OFFSET_DEG
                    _apply(self, f["cell"], {"tilt_deg": tilt + float(f["value"])})
                else:
                    raise ValueError(f"unknown fault type {f['type']}")
            self.nominal_config = nominal

        def process_realTime(self, step_index=0, **kw):
            pass

    with contextlib.redirect_stdout(sys.stderr):
        Giulia = get_giulia_class("GiuliaStd")
        g = Giulia("GiuliaStd", model, None, "uniform", None, "downlink", None, 0, False, 1, False, False)
        d = TaskDedalo(g)
        if req.get("describe_only"):
            return {"cells": _config(g.network_deployment_obj.df_ep)}
        d.process_static(0)
        g.configure(seed, int(2e6))
        g.run_simulation(0, int(1e6))

    p = g.performance_obj
    df = g.network_deployment_obj.df_ep
    names = list(df["name"])
    ue_thr = np.asarray(p.r_e_ue_throughput_based_on_eff_CSI_RS_SINR_per_PRB_Mbps)[-1]
    ue_sinr = np.asarray(p.r_e_effective_CSI_RS_sinr_ue_to_cell_dB)[-1]
    serving = np.asarray(p.r_e_best_serving_cell_ID_per_ue_based_on_SSB)[-1]
    ues_per_cell = np.asarray(p.r_e_ues_per_cell_based_on_SSB)[-1]
    cell_thr = np.asarray(p.r_e_cell_throughput_Mbps)[-1]
    prb = np.asarray(p.r_e_PRB_usage_per_cell)[-1]
    status = np.asarray(p.r_e_cell_radio_unit_statuses)[-1]
    power = float(np.asarray(p.r_e_total_network_power_consumption_kW)[-1])
    ue_thr = np.nan_to_num(ue_thr, nan=0.0)
    ue_sinr_c = np.nan_to_num(ue_sinr, nan=-50.0)
    mean_thr = float(ue_thr.mean())
    cells = {}
    ids = df["ID"].to_numpy(dtype=int)
    for i, name in enumerate(names):
        mask = serving == ids[i]
        cells[name] = {
            "status": str(status[i]),
            "ues": int(ues_per_cell[i]),
            "throughput_Mbps": round(float(np.nan_to_num(cell_thr[i])), 3),
            "prb_usage": round(float(np.nan_to_num(prb[i])), 4),
            "mean_sinr_dB": round(float(ue_sinr_c[mask].mean()), 3) if mask.any() else None,
        }
    return {
        "network": {
            "mean_ue_throughput_Mbps": round(mean_thr, 3),
            "p5_ue_throughput_Mbps": round(float(np.percentile(ue_thr, 5)), 3),
            "coverage_ratio": round(float((ue_sinr_c >= COVERAGE_SINR_DB).mean()), 4),
            "mean_sinr_dB": round(float(ue_sinr_c.mean()), 3),
            "total_power_kW": round(power, 4),
            "energy_efficiency_Mbps_per_kW": round(float(ue_thr.sum()) / power, 3) if power > 0 else None,
            "num_ues": int(ue_thr.size),
        },
        "cells": cells,
        "config": d.nominal_config,
        "meta": {"simulator": "giulia", "model": model, "seed": seed,
                 "wall_time_s": round(time.perf_counter() - t0, 2)},
    }


if __name__ == "__main__":
    request = json.loads(sys.stdin.read() or "{}")
    print(json.dumps(run(request)))

"""Attribute the WEST 57410 air-core probe residual from its time history.

The landed comparison scores one sample, 32.000663 s, where the air-core model
misfits the 55 poloidal probes by 13.26 mT, and by 9.06 mT after one common
discharge-wide gain and offset.  One sample cannot separate the four candidate
causes: an integrator offset is a constant, integrator drift is a ramp in
time, a missing conductor carries the coil currents' own pattern, and eddy
currents follow their time derivatives.  The archived pulse carries 15 424
magnetics samples and its own ``pf_active`` record, so each term can be tested
against the time structure it must produce.

The four terms, as the node brief names them: ``offset`` is a constant per
probe; ``drift`` is time since the first coil-current sample, per probe;
``structure`` is the coil currents, grouped by identical waveform and fitted
per probe at one coefficient each; ``eddy`` is the smoothed time derivative of
those grouped currents.  The raw derivative is dominated by the ~1 kHz
switching ripple, so the derivative and the quiet-sample search both read a
Savitzky-Golay fit (101 samples, about 0.10 s, quadratic).

Two designs are reported, because the four-term fit alone is degenerate.
``free`` fits every term together; over the ramp each current is close to a
straight line in time, so the drift column is nearly a combination of the
current columns and the condition number says so.  ``anchored`` measures the
offset and drift in the pre-pulse window, where no coil carries a recorded
current, and holds them fixed while the structure and eddy terms are fitted to
the pulse.  ``anchored`` is the design that attributes the residual, because
its offset and drift come from data the coils cannot describe.

A term's share is the fraction of the window's residual variance it removes in
a stated sequence, not a p-value.  Coefficient uncertainties are
``sigma^2 (X'X)^-1`` and grow where the design is degenerate, which is itself
the result for ``free``.

No solver, coil geometry, machine description or curated datum is changed: the
model is rebuilt from the same census, current and probe records the landed
comparison used, and the only corrections reported are calibrated from the
pre-pulse window or from time structure the coils cannot produce.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

assert jax.config.jax_enable_x64

from scripts.west_measurement_validation import inputs, measure  # noqa: E402

SAVGOL_WINDOW = 101
SAVGOL_POLYORDER = 2
QUIET_FRACTION = 0.01
LANDED_TIME = 32.000663


def group_columns(names, currents, atol=1e-6):
    """Group coils whose archived current waveform is identical."""
    members = []
    for index in range(len(names)):
        for group in members:
            if np.allclose(currents[index], currents[group[0]], rtol=0, atol=atol):
                group.append(index)
                break
        else:
            members.append([index])
    return [
        dict(
            label=names[group[0]]
            if len(group) == 1
            else "+".join(names[item] for item in group),
            members=group,
        )
        for group in members
    ]


def unit_response(points, angles):
    """Return each coil's modelled probe field per ampere, in T/A."""
    cosine, sine = np.cos(angles), np.sin(angles)
    census = inputs.coil_census()
    response = np.zeros((len(census), len(points)))
    for row, coil in enumerate(census):
        currents = {item["name"]: 0.0 for item in census}
        currents[coil["name"]] = 1.0
        radius, height, amps, _ = inputs.filaments_from(currents)
        field = inputs.evaluate(points, (radius, height, amps))
        response[row] = field[:, 0] * cosine + field[:, 1] * sine
    return response


def regularise(times, values):
    """Resample a jittered record onto the uniform grid its nominal step implies."""
    delta = float(np.median(np.diff(times)))
    count = int(round((times[-1] - times[0]) / delta)) + 1
    grid = times[0] + delta * np.arange(count)
    resampled = np.array([np.interp(grid, times, row) for row in values])
    return grid, resampled, delta


def smooth(times, values):
    """Return the uniform grid, smoothed current and its derivative."""
    grid, resampled, delta = regularise(times, values)
    fitted = savgol_filter(
        resampled, SAVGOL_WINDOW, SAVGOL_POLYORDER, axis=-1, mode="interp"
    )
    derivative = savgol_filter(
        resampled,
        SAVGOL_WINDOW,
        SAVGOL_POLYORDER,
        deriv=1,
        delta=delta,
        axis=-1,
        mode="interp",
    )
    return grid, fitted, derivative


def interpolate(times, source_times, values):
    """Interpolate onto the pulse samples, holding zero before the record."""
    return np.array([np.interp(times, source_times, row, left=0.0) for row in values])


def history():
    """Return the measured and modelled probe fields over the archived pulse."""
    probe = inputs.probe_history()
    current = inputs.current_history()
    census = [item["name"] for item in inputs.coil_census()]
    if current["names"] != census:
        raise ValueError("the archived pf_active names differ from the coil census")
    groups = group_columns(current["names"], current["currents"])
    grouped = np.array(
        [current["currents"][group["members"]].mean(axis=0) for group in groups]
    )
    grid, fitted, derivative = smooth(current["times"], grouped)
    currents = interpolate(probe["times"], grid, fitted)
    derivatives = interpolate(probe["times"], grid, derivative)
    response = unit_response(probe["points"], probe["angles"])
    group_response = np.array(
        [response[group["members"]].sum(axis=0) for group in groups]
    )
    air = group_response.T @ currents
    coverage = (probe["times"] >= current["times"][0]) & (
        probe["times"] <= current["times"][-1]
    )
    names = [
        item["name"] for item in inputs.diagnostics()["probes"] if not item["toroidal"]
    ]
    return dict(
        times=probe["times"],
        plasma_current=probe["plasma_current"],
        measured=probe["measured"],
        air=air,
        points=probe["points"],
        angles=probe["angles"],
        groups=groups,
        currents=currents,
        derivatives=derivatives,
        coverage=coverage,
        pf_start=float(current["times"][0]),
        pf_end=float(current["times"][-1]),
        probe_names=names,
    )


def window(record):
    """Return the pre-magnetisation analysis mask, ramp through the landed sample."""
    return record["coverage"] & (record["times"] <= LANDED_TIME + 1e-6)


def prepulse(record):
    """Fit each probe's offset and drift where no coil carries current."""
    mask = record["times"] < record["pf_start"]
    tau = record["times"][mask] - record["pf_start"]
    if tau.size < 100:
        raise ValueError("the pre-pulse window is too short to bound drift")
    design = np.column_stack([np.ones(tau.size), tau])
    measured = record["measured"][:, mask].T
    coefficients = np.linalg.lstsq(design, measured, rcond=None)[0]
    residual = measured - design @ coefficients
    variance = np.sum(residual**2, axis=0) / (tau.size - design.shape[1])
    covariance = np.linalg.pinv(design.T @ design)
    sigma = np.sqrt(np.maximum(variance[:, None] * np.diag(covariance)[None, :], 0.0))
    return dict(
        offset=coefficients[0],
        drift=coefficients[1],
        sigma=sigma,
        rms_mT=1e3 * np.array(np.sqrt(np.mean(residual**2, axis=0))),
        samples=int(mask.sum()),
        interval=[float(record["times"][mask][0]), float(record["times"][mask][-1])],
    )


def least_squares(design, target):
    """Return the least-squares coefficients and residual sum of squares."""
    coefficient, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficient
    return coefficient, float(residual @ residual)


def blocks(tau, currents, derivatives):
    """Return the four terms as design blocks over the fitted samples."""
    return {
        "offset, drift": np.column_stack([np.ones(tau.size), tau]),
        "structure": currents.T,
        "eddy": derivatives.T,
    }


def sequence(tau, currents, derivatives, target, order):
    """Return a cumulative variance decomposition and the depth of degeneracy."""
    table = blocks(tau, currents, derivatives)
    used = []
    previous = float(target @ target)
    shares = {}
    for name in order:
        used.append(table[name])
        _, rss = least_squares(np.column_stack(used), target)
        shares[name] = previous - rss
        previous = rss
    design = np.column_stack([table[name] for name in order])
    coefficient, rss = least_squares(design, target)
    dof = max(target.size - design.shape[1], 1)
    covariance = (rss / dof) * np.linalg.pinv(design.T @ design)
    total = float(target @ target)
    return dict(
        order=list(order),
        shares={name: value / total for name, value in shares.items()},
        rms_mT=float(np.sqrt(rss / target.size)),
        coefficient=coefficient,
        sigma=np.sqrt(np.maximum(np.diag(covariance), 0.0)),
        condition=float(np.linalg.cond(design)),
    )


def anchored(tau, currents, derivatives, target, offset, drift):
    """Return the structure and eddy shares after the pre-pulse correction."""
    corrected = target - offset - drift * tau
    total = float(target @ target)
    rss_anchor = float(corrected @ corrected)
    _, rss_structure = least_squares(currents.T, corrected)
    _, rss_eddy = least_squares(np.column_stack([currents.T, derivatives.T]), corrected)
    structure = (rss_anchor - rss_structure) / total
    eddy = (rss_structure - rss_eddy) / total
    return dict(
        shares=dict(structure=structure, eddy=eddy),
        rms_after_anchor_mT=float(np.sqrt(rss_anchor / target.size)),
        rms_after_structure_mT=float(np.sqrt(rss_structure / target.size)),
        rms_after_eddy_mT=float(np.sqrt(rss_eddy / target.size)),
        structure_share=structure,
        unexplained=rss_eddy / total,
    )


def per_probe(record, pre):
    """Fit both designs for every probe over the pre-magnetisation window."""
    mask = window(record)
    tau = record["times"][mask] - record["pf_start"]
    currents = record["currents"][:, mask]
    derivatives = record["derivatives"][:, mask]
    residual = 1e3 * (record["measured"][:, mask] - record["air"][:, mask])
    rows = []
    for index, name in enumerate(record["probe_names"]):
        target = residual[index]
        free = sequence(
            tau,
            currents,
            derivatives,
            target,
            ("offset, drift", "structure", "eddy"),
        )
        reverse = sequence(
            tau,
            currents,
            derivatives,
            target,
            ("structure", "eddy", "offset, drift"),
        )
        rows.append(
            dict(
                probe=name,
                rms_mT=float(np.sqrt(np.mean(target**2))),
                free=free,
                reverse=reverse,
                anchored=anchored(
                    tau,
                    currents,
                    derivatives,
                    target,
                    pre["offset"][index],
                    pre["drift"][index],
                ),
                pre_offset_mT=float(1e3 * pre["offset"][index]),
                pre_drift_mT_per_s=float(1e3 * pre["drift"][index]),
                pre_offset_sigma_mT=float(1e3 * pre["sigma"][index, 0]),
                pre_drift_sigma_mT_per_s=float(1e3 * pre["sigma"][index, 1]),
            )
        )
    return rows


def summarise(rows, key):
    """Return across-probe statistics of one design's block shares."""
    structure = np.array([row[key]["shares"]["structure"] for row in rows])
    eddy = np.array([row[key]["shares"]["eddy"] for row in rows])
    return dict(
        structure_mean=float(structure.mean()),
        structure_median=float(np.median(structure)),
        eddy_mean=float(eddy.mean()),
        eddy_median=float(np.median(eddy)),
        probes_structure_majority=int(np.sum(structure > 0.5)),
        probes_eddy_majority=int(np.sum(eddy > 0.5)),
    )


def quiet(record):
    """Return the intervals where every coil's smoothed dI/dt is near zero."""
    mask = window(record)
    times = record["times"][mask]
    derivatives = record["derivatives"][:, mask]
    currents = record["currents"][:, mask]
    speed = np.abs(derivatives).max(axis=0)
    peak = float(speed.max())
    selected = speed <= QUIET_FRACTION * peak
    edges = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    intervals = [
        [float(times[first]), float(times[last - 1])]
        for first, last in zip(edges[0::2], edges[1::2])
    ]
    positions = np.flatnonzero(selected)
    if positions.size == 0:
        raise ValueError("no sample has every coil's dI/dt near zero")
    excitation = np.abs(currents[:, positions]).max(axis=0)
    local = int(np.argmax(excitation))
    global_positions = np.flatnonzero(mask)
    pick = int(global_positions[positions[local]])
    return dict(
        peak_didt_A_per_s=peak,
        threshold_A_per_s=float(QUIET_FRACTION * peak),
        intervals=intervals,
        samples=int(positions.size),
        pick=dict(
            index=pick,
            position=int(positions[local]),
            time=float(record["times"][pick]),
            max_abs_current_A=float(excitation[local]),
            plasma_current_A=float(
                np.interp(
                    record["times"][pick],
                    record["times"],
                    record["plasma_current"],
                )
            ),
        ),
    )


def rmse(model, measured):
    """Return the root-mean-square difference, in the caller's units."""
    difference = np.asarray(measured) - np.asarray(model)
    return float(np.sqrt(np.mean(difference**2)))


def affine(model, measured):
    """Return the least-squares offset and gain of ``model`` onto ``measured``."""
    design = np.column_stack([np.ones(len(measured)), model])
    offset, gain = np.linalg.lstsq(design, measured, rcond=None)[0][:2]
    return float(offset), float(gain)


def score_sample(record, index, pre):
    """Score the air arm at one sample with the landed calibration rule."""
    measured = 1e3 * record["measured"][:, index]
    air = 1e3 * record["air"][:, index]
    offset, gain = affine(air, measured)
    drift = 1e3 * pre["drift"] * (record["times"][index] - record["pf_start"])
    difference = air + 1e3 * pre["offset"] + drift
    return dict(
        time=float(record["times"][index]),
        raw_mT=rmse(air, measured),
        common_mT=rmse(offset + gain * air, measured),
        pre_pulse_corrected_mT=rmse(difference, measured),
        common_offset_mT=offset,
        common_gain=gain,
        measured_rms_mT=float(np.sqrt(np.mean(measured**2))),
    )


def coil_currents_at(record, index):
    """Return one current per census coil at one archived sample, in A."""
    names = [item["name"] for item in inputs.coil_census()]
    values = {}
    frg = enumerate(record["groups"])
    for row, group in frg:
        for member in group["members"]:
            values[names[member]] = float(record["currents"][row, index])
    return values


def iron_arm(record, index, options):
    """Solve the iron problem at one archived sample and score every arm."""
    diagnostics = inputs.diagnostics()
    points = measure.probe_points(diagnostics)
    loops = np.array(
        [[loop["radius"], loop["height"]] for loop in diagnostics["loops"]]
    )
    filaments = inputs.filaments_from(coil_currents_at(record, index))
    outline, machine_row = measure.iron_outline()
    region, field, permeability, limb = measure.iron_problem(outline)
    solution, iron_row = measure.solve(
        options.mesh,
        region,
        field,
        permeability,
        outline.fill,
        outline.cross_field,
        options.tolerance,
        options.max_iterations,
        filaments=filaments,
    )
    prediction = measure.iron_predictions(
        diagnostics,
        points,
        loops,
        solution,
        limb,
        outline,
        options.brick,
        options.order,
    )
    air = measure.project(inputs.evaluate(points, filaments), diagnostics)
    arms = {
        "air": air,
        "iron": air + prediction["iron_probe"],
        "limbs": air
        + prediction["iron_probe"]
        - prediction["limb_probe"]
        + prediction["discrete_probe"],
    }
    measured = record["measured"][:, index]
    offset, gain = affine(arms["air"], measured)
    scores = {}
    for name, value in arms.items():
        own_offset, own_gain = affine(value, measured)
        scores[name] = dict(
            raw_mT=1e3 * rmse(value, measured),
            common_mT=1e3 * rmse(offset + gain * value, measured),
            own_mT=1e3 * rmse(own_offset + own_gain * value, measured),
        )
    return dict(
        time=float(record["times"][index]),
        outline=machine_row["key"],
        solve=iron_row,
        scores=scores,
    )


def encode(value):
    """Encode numpy values for JSON."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot encode {type(value)}")


def save(path, record):
    """Write a receipt atomically, so a partial run leaves the old one intact."""
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=1, default=encode) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mesh", default="uniform-0.04", choices=sorted(measure.MACHINES)
    )
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--brick", type=float, default=0.10)
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--air-only", action="store_true")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    record = history()
    pre = prepulse(record)
    rows = per_probe(record, pre)
    quiet_record = quiet(record)
    frozen = window(record)
    landing = int(np.argmin(np.abs(record["times"] - LANDED_TIME)))
    filaments = inputs.filaments_from(coil_currents_at(record, landing))
    diagnostics = inputs.diagnostics()
    direct = measure.project(
        inputs.evaluate(measure.probe_points(diagnostics), filaments), diagnostics
    )
    identity = float(np.max(np.abs(1e3 * (direct - record["air"][:, landing]))))
    receipt = dict(
        revision=__import__("subprocess")
        .check_output(["git", "rev-parse", "HEAD"], text=True)
        .strip(),
        design=dict(
            savgol_window=SAVGOL_WINDOW,
            savgol_polyorder=SAVGOL_POLYORDER,
            quiet_fraction=QUIET_FRACTION,
            landed_time=LANDED_TIME,
            window=[
                float(record["times"][frozen][0]),
                float(record["times"][frozen][-1]),
            ],
            window_samples=int(frozen.sum()),
            plasma_current_max_A=float(np.abs(record["plasma_current"][frozen]).max()),
            groups=[group["label"] for group in record["groups"]],
            sequences=[
                ["offset, drift", "structure", "eddy"],
                ["structure", "eddy", "offset, drift"],
            ],
        ),
        identity_max_abs_mT=identity,
        pre_pulse=dict(
            interval=pre["interval"],
            samples=pre["samples"],
            offset_mT=dict(
                minimum=float(1e3 * pre["offset"].min()),
                maximum=float(1e3 * pre["offset"].max()),
                median=float(1e3 * np.median(pre["offset"])),
            ),
            drift_mT_per_s=dict(
                minimum=float(1e3 * pre["drift"].min()),
                maximum=float(1e3 * pre["drift"].max()),
                median=float(1e3 * np.median(pre["drift"])),
            ),
            rms_mT=dict(
                median=float(np.median(pre["rms_mT"])),
                maximum=float(pre["rms_mT"].max()),
            ),
            offset_sigma_max_mT=float(1e3 * pre["sigma"][:, 0].max()),
            drift_sigma_max_mT_per_s=float(1e3 * pre["sigma"][:, 1].max()),
        ),
        landed=score_sample(record, landing, pre),
        quiet=dict(
            **{key: value for key, value in quiet_record.items() if key != "pick"},
            pick=quiet_record["pick"],
            scores=score_sample(record, quiet_record["pick"]["index"], pre),
        ),
        probes=rows,
        summary=dict(
            free=summarise(rows, "free"),
            reverse=summarise(rows, "reverse"),
            anchored=summarise(rows, "anchored"),
            free_condition=dict(
                median=float(np.median([row["free"]["condition"] for row in rows])),
                maximum=float(np.max([row["free"]["condition"] for row in rows])),
            ),
            anchored_drift_sigma_median_mT_per_s=float(
                np.median([row["pre_drift_sigma_mT_per_s"] for row in rows])
            ),
        ),
    )
    if not options.air_only:
        receipt["quiet"]["iron"] = iron_arm(
            record, quiet_record["pick"]["index"], options
        )
    save(options.output / "residual-history.json", receipt)
    print("PRE " + json.dumps(receipt["pre_pulse"]), flush=True)
    print("SUMMARY " + json.dumps(receipt["summary"]), flush=True)
    print("LANDED " + json.dumps(receipt["landed"]), flush=True)
    print("QUIET " + json.dumps(receipt["quiet"]), flush=True)
    print("IDENTITY " + f"{identity:.3f} mT", flush=True)


if __name__ == "__main__":
    main()

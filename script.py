#!/usr/bin/env python3
"""Load an Octet BLI CSV export and plot every sensor trace together."""

from __future__ import annotations

import argparse
import csv
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


PHASES = (
    ("Baseline 1", 0.0, 60.0, "#6c757d"),
    ("Binder loading", 60.0, 360.0, "#0072B2"),
    ("Baseline 2", 360.0, 420.0, "#6c757d"),
    ("Association", 420.0, 720.0, "#009E73"),
    ("Dissociation", 720.0, 1020.0, "#D55E00"),
)

GLOBAL_FIT_CONCENTRATIONS_UM = (200.0, 50.0, 12.5)


@dataclass
class BLIData:
    """Numeric traces and the metadata needed to label them."""

    source: Path
    x_label: str
    x_values: list[float]
    series_names: list[str]
    concentrations: list[str]
    traces: list[list[float]]


@dataclass
class ProcessedKinetics:
    """Corrected data for fitting and a separately smoothed display copy."""

    corrected: BLIData
    smoothed: BLIData
    reference_index: int
    interstep_offsets: list[float]
    guard_seconds: float
    extrapolation_window_seconds: float


@dataclass
class TraceFitStats:
    """Per-sensor parameters and goodness-of-fit metrics."""

    index: int
    sensor: str
    concentration_um: float
    rmax_nm: float
    rmax_ci_low_nm: float
    rmax_ci_high_nm: float
    baseline_noise_nm: float
    concentration_weight: float
    rmse_nm: float
    r_squared: float


@dataclass
class KineticFitResult:
    """Parameters from a weighted global 1:1 kinetic fit."""

    ka: float
    kd: float
    equilibrium_kd_m: float
    ka_ci: tuple[float, float]
    kd_ci: tuple[float, float]
    equilibrium_kd_ci_m: tuple[float, float]
    global_rmse_nm: float
    global_r_squared: float
    fit_indices: list[int]
    rmax_by_index: dict[int, float]
    trace_stats: list[TraceFitStats]
    guard_seconds: float
    weighting_description: str


@dataclass
class LocalTraceFit:
    """Independent association and dissociation fits for one concentration."""

    index: int
    sensor: str
    concentration_um: float
    association_amplitude_nm: float
    kobs: float
    kobs_ci: tuple[float, float]
    dissociation_amplitude_nm: float
    kd: float
    kd_ci: tuple[float, float]
    ka: float
    equilibrium_kd_m: float
    association_rmse_nm: float
    association_r_squared: float
    dissociation_rmse_nm: float
    dissociation_r_squared: float
    guard_seconds: float


def default_csv_path() -> Path:
    """Return the sole CSV in the local data directory."""

    data_dir = Path(__file__).resolve().parent / "data"
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files were found in {data_dir}")
    if len(csv_files) > 1:
        names = ", ".join(path.name for path in csv_files)
        raise ValueError(
            f"Multiple CSV files were found in {data_dir}: {names}. "
            "Choose one with --input."
        )
    return csv_files[0]


def trimmed_row(row: Sequence[str]) -> list[str]:
    """Strip cells and remove empty cells appended by a trailing comma."""

    values = [cell.strip() for cell in row]
    while values and not values[-1]:
        values.pop()
    return values


def load_bli_csv(path: Path) -> BLIData:
    """Read a BLI CSV whose numeric table begins with an 'X Values' row."""

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = [trimmed_row(row) for row in csv.reader(file)]

    header_index = next(
        (index for index, row in enumerate(rows) if row and row[0].lower() == "x values"),
        None,
    )
    if header_index is None:
        raise ValueError(f"Could not find an 'X Values' header row in {path}")

    header = rows[header_index]
    if len(header) < 2:
        raise ValueError(f"The 'X Values' row in {path} has no sensor columns")

    series_names = header[1:]
    concentrations = [""] * len(series_names)
    for row in reversed(rows[:header_index]):
        if row and "concent" in row[0].lower():
            concentrations = (row[1:] + concentrations)[: len(series_names)]
            break

    x_values: list[float] = []
    traces: list[list[float]] = [[] for _ in series_names]
    expected_columns = len(series_names) + 1

    for line_number, row in enumerate(rows[header_index + 1 :], header_index + 2):
        if not row:
            continue
        if len(row) < expected_columns:
            raise ValueError(
                f"Line {line_number} has {len(row)} columns; expected {expected_columns}"
            )
        try:
            numeric_row = [float(value) for value in row[:expected_columns]]
        except ValueError as error:
            raise ValueError(f"Line {line_number} contains a non-numeric value") from error

        x_values.append(numeric_row[0])
        for trace, value in zip(traces, numeric_row[1:]):
            trace.append(value)

    if not x_values:
        raise ValueError(f"No numeric data rows were found in {path}")

    return BLIData(
        source=path,
        x_label=header[0],
        x_values=x_values,
        series_names=series_names,
        concentrations=concentrations,
        traces=traces,
    )


def process_association_dissociation(
    data: BLIData,
    guard_seconds: float = 5.0,
    extrapolation_window_seconds: float = 10.0,
    verbose: bool = True,
) -> ProcessedKinetics:
    """Create corrected-unsmoothed fit data and a smoothed display copy."""

    try:
        from scipy.signal import savgol_filter
        from scipy.stats import theilslopes
    except ImportError as error:
        raise SystemExit(
            "scipy is required for filtering. Install it with: "
            "python -m pip install scipy"
        ) from error

    try:
        numeric_concentrations = [float(value) for value in data.concentrations]
        reference_index = numeric_concentrations.index(0.0)
    except (ValueError, TypeError) as error:
        raise ValueError(
            "A 0 µM trace is required for reference subtraction"
        ) from error

    # 1. Subtract the 0 µM H7 trace from every sensor trace.
    reference_trace = data.traces[reference_index]
    corrected_traces = [
        [value - reference for value, reference in zip(trace, reference_trace)]
        for trace in data.traces
    ]

    # 2. Robustly fit the final 10 seconds of Baseline 2 and subtract the
    #    extrapolated value at 420 seconds. This handles baseline drift without
    #    anchoring the correction to one noisy boundary sample.
    baseline_start = bisect_left(data.x_values, 410.0)
    baseline_end = bisect_left(data.x_values, 420.0)
    for trace in corrected_traces:
        baseline_slope, baseline_intercept, _, _ = theilslopes(
            trace[baseline_start:baseline_end],
            data.x_values[baseline_start:baseline_end],
        )
        baseline = baseline_slope * 420.0 + baseline_intercept
        for index in range(len(trace)):
            trace[index] -= baseline

    # 3. Estimate the association endpoint and stable dissociation start using
    #    robust local lines, both extrapolated to 720 seconds. The interval just
    #    after sensor movement is deliberately excluded.
    transition_index = bisect_left(data.x_values, 720.0)
    before_start = bisect_left(
        data.x_values, 720.0 - extrapolation_window_seconds
    )
    stable_dissociation_start = bisect_left(
        data.x_values, 720.0 + guard_seconds
    )
    stable_dissociation_end = bisect_left(
        data.x_values,
        720.0 + guard_seconds + extrapolation_window_seconds,
    )
    interstep_offsets: list[float] = []
    for trace in corrected_traces:
        association_slope, association_intercept, _, _ = theilslopes(
            trace[before_start:transition_index],
            data.x_values[before_start:transition_index],
        )
        dissociation_slope, dissociation_intercept, _, _ = theilslopes(
            trace[stable_dissociation_start:stable_dissociation_end],
            data.x_values[stable_dissociation_start:stable_dissociation_end],
        )
        association_at_transition = association_slope * 720.0 + association_intercept
        dissociation_at_transition = dissociation_slope * 720.0 + dissociation_intercept
        offset = dissociation_at_transition - association_at_transition
        interstep_offsets.append(offset)
        for index in range(transition_index, len(trace)):
            trace[index] -= offset

    corrected = BLIData(
        source=data.source,
        x_label=data.x_label,
        x_values=data.x_values,
        series_names=data.series_names,
        concentrations=data.concentrations,
        traces=corrected_traces,
    )

    # 4. Smooth only stable portions of a separate display copy. Transition
    #    points are represented as gaps instead of being interpolated or hidden
    #    inside a smoothing window.
    smoothed_traces = [trace.copy() for trace in corrected_traces]
    stable_segments = (
        (420.0, 420.0 + guard_seconds, 720.0),
        (720.0, 720.0 + guard_seconds, 1020.0),
    )
    for phase_start, stable_start, end in stable_segments:
        phase_start_index = bisect_left(data.x_values, phase_start)
        start_index = bisect_left(data.x_values, stable_start)
        end_index = bisect_left(data.x_values, end)
        for trace in smoothed_traces:
            trace[phase_start_index:start_index] = [
                float("nan")
            ] * (start_index - phase_start_index)
            trace[start_index:end_index] = savgol_filter(
                trace[start_index:end_index],
                window_length=25,
                polyorder=3,
                mode="nearest",
            ).tolist()

    smoothed = BLIData(
        source=data.source,
        x_label=data.x_label,
        x_values=data.x_values,
        series_names=data.series_names,
        concentrations=data.concentrations,
        traces=smoothed_traces,
    )

    offset_text = ", ".join(
        f"{name}={offset:+.4f} nm"
        for name, offset in zip(data.series_names, interstep_offsets)
    )
    if verbose:
        print(
            f"Processed kinetics using {data.series_names[reference_index]} as the "
            f"0 uM reference; robust 720 s offsets: {offset_text}"
        )

    return ProcessedKinetics(
        corrected=corrected,
        smoothed=smoothed,
        reference_index=reference_index,
        interstep_offsets=interstep_offsets,
        guard_seconds=guard_seconds,
        extrapolation_window_seconds=extrapolation_window_seconds,
    )


def kinetic_response(times, concentration_m: float, rmax: float, ka: float, kd: float):
    """Evaluate a continuous 1:1 association/dissociation sensorgram model."""

    import numpy as np

    time_values = np.asarray(times, dtype=float)
    association_time = np.clip(time_values - 420.0, 0.0, 300.0)
    observed_rate = ka * concentration_m + kd
    equilibrium_response = rmax * ka * concentration_m / observed_rate
    association = equilibrium_response * (
        1.0 - np.exp(-observed_rate * association_time)
    )
    association_end = equilibrium_response * (
        1.0 - np.exp(-observed_rate * 300.0)
    )
    dissociation = association_end * np.exp(
        -kd * np.maximum(time_values - 720.0, 0.0)
    )
    return np.where(time_values < 720.0, association, dissociation)


def fit_global_kinetics(
    data: BLIData,
    guard_seconds: float = 5.0,
    verbose: bool = True,
    fit_concentrations_um: Sequence[float] = GLOBAL_FIT_CONCENTRATIONS_UM,
) -> KineticFitResult:
    """Fit selected concentrations to a weighted global 1:1 model."""

    try:
        import numpy as np
        from scipy.optimize import least_squares
    except ImportError as error:
        raise SystemExit(
            "numpy and scipy are required for fitting. Install them with: "
            "python -m pip install numpy scipy"
        ) from error

    concentrations_um = [float(value) for value in data.concentrations]
    requested_concentrations = tuple(float(value) for value in fit_concentrations_um)
    fit_indices = [
        index
        for index, concentration in enumerate(concentrations_um)
        if any(
            np.isclose(concentration, requested, rtol=0.0, atol=1e-9)
            for requested in requested_concentrations
        )
    ]
    missing_concentrations = [
        requested
        for requested in requested_concentrations
        if not any(
            np.isclose(concentration, requested, rtol=0.0, atol=1e-9)
            for concentration in concentrations_um
        )
    ]
    if missing_concentrations:
        missing_text = ", ".join(f"{value:g}" for value in missing_concentrations)
        raise ValueError(
            f"Requested global-fit concentrations are absent: {missing_text} µM"
        )
    if len(fit_indices) < 2:
        raise ValueError("At least two selected concentrations are required for fitting")

    maximum_concentration_um = max(
        concentrations_um[index] for index in fit_indices
    )
    concentration_weight_by_index = {
        index: concentrations_um[index] / maximum_concentration_um
        for index in fit_indices
    }

    time_values = np.asarray(data.x_values, dtype=float)
    association_mask = (
        (time_values >= 420.0 + guard_seconds) & (time_values < 720.0)
    )
    dissociation_mask = (
        (time_values >= 720.0 + guard_seconds) & (time_values < 1020.0)
    )
    fit_mask = association_mask | dissociation_mask
    fit_times = time_values[fit_mask]
    baseline_mask = (time_values >= 410.0) & (time_values < 420.0)

    observed_by_index: dict[int, object] = {}
    noise_by_index: dict[int, float] = {}
    initial_rmax: list[float] = []
    for index in fit_indices:
        trace = np.asarray(data.traces[index], dtype=float)
        observed = trace[fit_mask]
        observed_by_index[index] = observed
        baseline_noise = max(float(np.std(trace[baseline_mask], ddof=1)), 1e-5)
        noise_by_index[index] = baseline_noise
        association_values = trace[association_mask]
        response_scale = max(float(np.percentile(association_values, 95)), 0.005)
        initial_rmax.append(response_scale * 1.25)

    # Positive parameters are optimized in log space. The broad bounds keep the
    # solver physical without imposing a narrow prior on this interaction.
    initial_values = np.asarray([100.0, 1e-3, *initial_rmax], dtype=float)
    lower_values = np.asarray([1e-3, 1e-8, *([1e-5] * len(fit_indices))])
    upper_values = np.asarray([1e9, 1.0, *([10.0] * len(fit_indices))])

    def weighted_residuals(log_parameters):
        parameters = np.exp(log_parameters)
        ka, kd = parameters[:2]
        residual_blocks = []
        for parameter_index, trace_index in enumerate(fit_indices, start=2):
            concentration_m = concentrations_um[trace_index] * 1e-6
            predicted = kinetic_response(
                fit_times,
                concentration_m,
                parameters[parameter_index],
                ka,
                kd,
            )
            residual_blocks.append(
                (predicted - observed_by_index[trace_index])
                / noise_by_index[trace_index]
                * np.sqrt(concentration_weight_by_index[trace_index])
            )
        return np.concatenate(residual_blocks)

    optimization = least_squares(
        weighted_residuals,
        np.log(initial_values),
        bounds=(np.log(lower_values), np.log(upper_values)),
        loss="linear",
        x_scale="jac",
        max_nfev=20_000,
    )
    if not optimization.success:
        raise RuntimeError(f"Global kinetic fit failed: {optimization.message}")

    log_parameters = optimization.x
    parameters = np.exp(log_parameters)
    ka, kd = (float(parameters[0]), float(parameters[1]))
    equilibrium_kd_m = kd / ka

    residual_count = optimization.fun.size
    degrees_of_freedom = max(residual_count - parameters.size, 1)
    residual_variance = float(np.dot(optimization.fun, optimization.fun)) / (
        degrees_of_freedom
    )
    covariance_log = np.linalg.pinv(optimization.jac.T @ optimization.jac)
    covariance_log *= residual_variance

    def log_normal_interval(log_value: float, standard_error: float):
        return (
            float(np.exp(log_value - 1.96 * standard_error)),
            float(np.exp(log_value + 1.96 * standard_error)),
        )

    log_standard_errors = np.sqrt(np.maximum(np.diag(covariance_log), 0.0))
    ka_ci = log_normal_interval(log_parameters[0], log_standard_errors[0])
    kd_ci = log_normal_interval(log_parameters[1], log_standard_errors[1])
    log_equilibrium_kd = log_parameters[1] - log_parameters[0]
    equilibrium_variance = (
        covariance_log[1, 1]
        + covariance_log[0, 0]
        - 2.0 * covariance_log[0, 1]
    )
    equilibrium_kd_ci_m = log_normal_interval(
        log_equilibrium_kd,
        float(np.sqrt(max(equilibrium_variance, 0.0))),
    )

    trace_stats: list[TraceFitStats] = []
    rmax_by_index: dict[int, float] = {}
    all_observed = []
    all_residuals = []
    for parameter_index, trace_index in enumerate(fit_indices, start=2):
        rmax = float(parameters[parameter_index])
        rmax_by_index[trace_index] = rmax
        rmax_ci = log_normal_interval(
            log_parameters[parameter_index],
            log_standard_errors[parameter_index],
        )
        predicted = kinetic_response(
            fit_times,
            concentrations_um[trace_index] * 1e-6,
            rmax,
            ka,
            kd,
        )
        observed = observed_by_index[trace_index]
        residuals = observed - predicted
        rmse = float(np.sqrt(np.mean(residuals**2)))
        total_sum_squares = float(np.sum((observed - np.mean(observed)) ** 2))
        residual_sum_squares = float(np.sum(residuals**2))
        r_squared = (
            1.0 - residual_sum_squares / total_sum_squares
            if total_sum_squares > 0.0
            else float("nan")
        )
        trace_stats.append(
            TraceFitStats(
                index=trace_index,
                sensor=data.series_names[trace_index],
                concentration_um=concentrations_um[trace_index],
                rmax_nm=rmax,
                rmax_ci_low_nm=rmax_ci[0],
                rmax_ci_high_nm=rmax_ci[1],
                baseline_noise_nm=noise_by_index[trace_index],
                concentration_weight=concentration_weight_by_index[trace_index],
                rmse_nm=rmse,
                r_squared=r_squared,
            )
        )
        all_observed.append(observed)
        all_residuals.append(residuals)

    combined_observed = np.concatenate(all_observed)
    combined_residuals = np.concatenate(all_residuals)
    global_rmse = float(np.sqrt(np.mean(combined_residuals**2)))
    global_total_sum_squares = float(
        np.sum((combined_observed - np.mean(combined_observed)) ** 2)
    )
    global_r_squared = 1.0 - float(np.sum(combined_residuals**2)) / (
        global_total_sum_squares
    )

    result = KineticFitResult(
        ka=ka,
        kd=kd,
        equilibrium_kd_m=equilibrium_kd_m,
        ka_ci=ka_ci,
        kd_ci=kd_ci,
        equilibrium_kd_ci_m=equilibrium_kd_ci_m,
        global_rmse_nm=global_rmse,
        global_r_squared=global_r_squared,
        fit_indices=fit_indices,
        rmax_by_index=rmax_by_index,
        trace_stats=trace_stats,
        guard_seconds=guard_seconds,
        weighting_description=(
            "inverse baseline variance multiplied by normalized linear "
            "concentration (C/Cmax)"
        ),
    )
    if verbose:
        concentration_text = ", ".join(
            f"{concentrations_um[index]:g}" for index in fit_indices
        )
        print(
            f"Concentration-weighted global 1:1 fit ({concentration_text} uM): "
            f"ka={ka:.4g} M^-1 s^-1, kd={kd:.4g} s^-1, "
            f"KD={equilibrium_kd_m * 1e6:.4g} uM, "
            f"R^2={global_r_squared:.5f}, RMSE={global_rmse:.5f} nm"
        )
    weak_traces = [
        stats.sensor for stats in trace_stats if stats.r_squared < 0.8
    ]
    if verbose and (global_r_squared < 0.95 or weak_traces):
        detail = f" Weak per-trace fits: {', '.join(weak_traces)}." if weak_traces else ""
        print(
            "Warning: the global 1:1 model leaves meaningful systematic residuals."
            f"{detail} Inspect the residual plot before interpreting kinetic constants."
        )
    return result


def fit_local_kinetics(
    data: BLIData,
    guard_seconds: float = 5.0,
) -> list[LocalTraceFit]:
    """Fit association and dissociation independently for every trace."""

    try:
        import numpy as np
        from scipy.optimize import least_squares
    except ImportError as error:
        raise SystemExit(
            "numpy and scipy are required for fitting. Install them with: "
            "python -m pip install numpy scipy"
        ) from error

    time_values = np.asarray(data.x_values, dtype=float)
    association_mask = (
        (time_values >= 420.0 + guard_seconds) & (time_values < 720.0)
    )
    dissociation_mask = (
        (time_values >= 720.0 + guard_seconds) & (time_values < 1020.0)
    )
    association_times = time_values[association_mask] - 420.0
    dissociation_times = time_values[dissociation_mask] - 720.0
    concentrations_um = [float(value) for value in data.concentrations]

    def fit_phase(times, observed, phase: str):
        response_scale = max(float(np.percentile(observed, 95)), 1e-4)
        initial_rate = 5e-3 if phase == "association" else 2e-3

        def predict(parameters):
            amplitude, rate = np.exp(parameters)
            if phase == "association":
                return amplitude * (1.0 - np.exp(-rate * times))
            return amplitude * np.exp(-rate * times)

        optimization = least_squares(
            lambda parameters: predict(parameters) - observed,
            np.log([response_scale * 1.2, initial_rate]),
            bounds=(np.log([1e-5, 1e-8]), np.log([10.0, 1.0])),
            loss="linear",
            x_scale="jac",
            max_nfev=10_000,
        )
        if not optimization.success:
            raise RuntimeError(f"Local {phase} fit failed: {optimization.message}")

        amplitude, rate = np.exp(optimization.x)
        predicted = predict(optimization.x)
        residuals = observed - predicted
        rmse = float(np.sqrt(np.mean(residuals**2)))
        total_sum_squares = float(np.sum((observed - np.mean(observed)) ** 2))
        residual_sum_squares = float(np.sum(residuals**2))
        r_squared = (
            1.0 - residual_sum_squares / total_sum_squares
            if total_sum_squares > 0.0
            else float("nan")
        )

        degrees_of_freedom = max(observed.size - 2, 1)
        residual_variance = residual_sum_squares / degrees_of_freedom
        covariance_log = np.linalg.pinv(optimization.jac.T @ optimization.jac)
        covariance_log *= residual_variance
        rate_standard_error = float(
            np.sqrt(max(covariance_log[1, 1], 0.0))
        )
        lower_log_rate = optimization.x[1] - 1.96 * rate_standard_error
        upper_log_rate = optimization.x[1] + 1.96 * rate_standard_error
        rate_ci = (
            0.0 if lower_log_rate < -745.0 else float(np.exp(lower_log_rate)),
            (
                float("inf")
                if upper_log_rate > 709.0
                else float(np.exp(upper_log_rate))
            ),
        )
        return float(amplitude), float(rate), rate_ci, rmse, r_squared

    local_results: list[LocalTraceFit] = []
    for trace_index, concentration_um in enumerate(concentrations_um):
        if concentration_um <= 0.0:
            continue
        trace = np.asarray(data.traces[trace_index], dtype=float)
        association_fit = fit_phase(
            association_times,
            trace[association_mask],
            "association",
        )
        dissociation_fit = fit_phase(
            dissociation_times,
            trace[dissociation_mask],
            "dissociation",
        )
        association_amplitude, kobs, kobs_ci, association_rmse, association_r2 = (
            association_fit
        )
        dissociation_amplitude, kd, kd_ci, dissociation_rmse, dissociation_r2 = (
            dissociation_fit
        )
        concentration_m = concentration_um * 1e-6
        ka = (kobs - kd) / concentration_m
        equilibrium_kd_m = kd / ka if ka > 0.0 else float("nan")
        if ka <= 0.0:
            ka = float("nan")

        local_results.append(
            LocalTraceFit(
                index=trace_index,
                sensor=data.series_names[trace_index],
                concentration_um=concentration_um,
                association_amplitude_nm=association_amplitude,
                kobs=kobs,
                kobs_ci=kobs_ci,
                dissociation_amplitude_nm=dissociation_amplitude,
                kd=kd,
                kd_ci=kd_ci,
                ka=ka,
                equilibrium_kd_m=equilibrium_kd_m,
                association_rmse_nm=association_rmse,
                association_r_squared=association_r2,
                dissociation_rmse_nm=dissociation_rmse,
                dissociation_r_squared=dissociation_r2,
                guard_seconds=guard_seconds,
            )
        )

    print("Local association/dissociation fits:")
    for result in local_results:
        ka_text = f"{result.ka:.4g}" if np.isfinite(result.ka) else "invalid"
        kd_text = (
            f"{result.equilibrium_kd_m * 1e6:.4g} uM"
            if np.isfinite(result.equilibrium_kd_m)
            else "invalid"
        )
        print(
            f"  {result.sensor} ({result.concentration_um:g} uM): "
            f"kobs={result.kobs:.4g} s^-1, kd={result.kd:.4g} s^-1, "
            f"ka={ka_text} M^-1 s^-1, KD={kd_text}, "
            f"R2_assoc={result.association_r_squared:.4f}, "
            f"R2_diss={result.dissociation_r_squared:.4f}"
        )
    return local_results


def build_bli_figure(
    plt,
    data: BLIData,
    phases,
    title: str,
    y_label: str = "Response (nm)",
    shade_phases: bool = True,
    time_offset: float = 0.0,
    fit_result: KineticFitResult | None = None,
    exclude_zero_concentration: bool = False,
    show_phase_transitions: bool = True,
    figure_size: tuple[float, float] = (12, 7),
    font_size: float | None = None,
    legend_location: str = "outside",
    fit_text_location: tuple[float, float] = (0.985, 0.035),
    fit_text_vertical_alignment: str = "bottom",
    phase_label_color: str | None = None,
    hide_top_right_spines: bool = False,
    phase_label_y: float = 0.975,
    include_fit_style_legend: bool = True,
    legend_title: str | None = "Concentration",
    legend_bbox: tuple[float, float] | None = None,
    legend_frame: bool = True,
    compact_fit_text: bool = False,
    legend_columns: int = 1,
    include_fit_r_squared: bool = True,
    phase_label_box: bool = True,
    phase_label_fontweight: str = "bold",
    include_weighting_label: bool = True,
):
    """Build one BLI figure for the requested experimental phases."""

    figure, axes = plt.subplots(figsize=figure_size)

    # Shade and label the experimental phases behind the sensor traces.
    for phase_name, start, end, color in phases:
        display_start = start - time_offset
        display_end = end - time_offset
        label_color = phase_label_color or color
        if shade_phases:
            axes.axvspan(
                display_start,
                display_end,
                color=color,
                alpha=0.10,
                linewidth=0,
                zorder=0,
            )
        phase_bbox = (
            {
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": label_color,
                "alpha": 0.85,
            }
            if phase_label_box
            else None
        )
        axes.text(
            (display_start + display_end) / 2,
            phase_label_y,
            phase_name,
            transform=axes.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=font_size or 9,
            fontweight=phase_label_fontweight,
            color=label_color,
            bbox=phase_bbox,
            zorder=4,
        )

    if show_phase_transitions:
        for _, transition, _, _ in phases[1:]:
            axes.axvline(
                transition - time_offset,
                color="#444444",
                linestyle="--",
                linewidth=0.9,
                alpha=0.65,
                zorder=1,
            )

    numeric_concentrations = [float(value) for value in data.concentrations]
    fit_index_set = set(fit_result.fit_indices) if fit_result is not None else None
    visible_trace_indices = [
        index
        for index, concentration in enumerate(numeric_concentrations)
        if not (exclude_zero_concentration and concentration == 0.0)
        and (fit_index_set is None or index in fit_index_set)
    ]
    visible_index_set = set(visible_trace_indices)
    visible_concentrations = [
        numeric_concentrations[index] for index in visible_trace_indices
    ]
    concentration_ranks = {
        value: rank
        for rank, value in enumerate(sorted(set(visible_concentrations)))
    }
    rank_denominator = max(len(concentration_ranks) - 1, 1)
    blue_colormap = plt.get_cmap("Blues")
    start_index = bisect_left(data.x_values, phases[0][1])
    end_index = bisect_right(data.x_values, phases[-1][2])
    absolute_x_values = data.x_values[start_index:end_index]
    visible_x_values = [
        value - time_offset for value in absolute_x_values
    ]

    for trace_index, (name, concentration, numeric_concentration, trace) in enumerate(
        zip(
            data.series_names,
            data.concentrations,
            numeric_concentrations,
            data.traces,
        )
    ):
        if trace_index not in visible_index_set:
            continue
        label = f"{concentration} µM" if concentration else name
        rank = concentration_ranks[numeric_concentration]
        shade = 0.30 + 0.60 * rank / rank_denominator
        axes.plot(
            visible_x_values,
            trace[start_index:end_index],
            color=blue_colormap(shade),
            linewidth=1.2,
            label=label,
            zorder=2,
        )

    # Draw model curves after the data so the dashed fit is always on top.
    if fit_result is not None:
        for trace_index in fit_result.fit_indices:
            concentration_um = numeric_concentrations[trace_index]
            rank = concentration_ranks[concentration_um]
            shade = 0.30 + 0.60 * rank / rank_denominator
            fitted_values = kinetic_response(
                absolute_x_values,
                concentration_um * 1e-6,
                fit_result.rmax_by_index[trace_index],
                fit_result.ka,
                fit_result.kd,
            )
            axes.plot(
                visible_x_values,
                fitted_values,
                color=blue_colormap(shade),
                linewidth=1.6,
                linestyle="--",
                label="_nolegend_",
                zorder=5,
            )

        equilibrium_kd_um = fit_result.equilibrium_kd_m * 1e6
        if compact_fit_text:
            result_lines = [
                f"kₐ={fit_result.ka:.3g} M⁻¹s⁻¹",
                f"kd={fit_result.kd:.3g} s⁻¹",
                f"Kᴅ={equilibrium_kd_um:.3g} µM",
            ]
            if include_fit_r_squared:
                result_lines.append(f"R²={fit_result.global_r_squared:.4f}")
            if include_weighting_label:
                result_lines.append("C-weighted")
            result_text = "\n".join(result_lines)
        else:
            result_text = (
                f"ka = {fit_result.ka:.3g} M⁻¹ s⁻¹\n"
                f"kd = {fit_result.kd:.3g} s⁻¹\n"
                f"KD = {equilibrium_kd_um:.3g} µM\n"
                f"global R² = {fit_result.global_r_squared:.4f}\n"
                "weighted by concentration"
            )
        axes.text(
            fit_text_location[0],
            fit_text_location[1],
            result_text,
            transform=axes.transAxes,
            ha="right",
            va=fit_text_vertical_alignment,
            fontsize=font_size or 9,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": "#666666",
                "alpha": 0.9,
            },
            zorder=6,
        )

    if title:
        axes.set_title(title, fontsize=font_size)
    axes.set_xlabel(
        "Time (s)" if data.x_label.lower() == "x values" else data.x_label,
        fontsize=font_size,
    )
    axes.set_ylabel(y_label, fontsize=font_size)
    if font_size is not None:
        axes.tick_params(axis="both", labelsize=font_size)
    if hide_top_right_spines:
        axes.spines["top"].set_visible(False)
        axes.spines["right"].set_visible(False)
    axes.set_xlim(phases[0][1] - time_offset, phases[-1][2] - time_offset)
    axes.set_axisbelow(True)
    axes.grid(False)
    legend_handles, legend_labels = axes.get_legend_handles_labels()
    if fit_result is not None and include_fit_style_legend:
        from matplotlib.lines import Line2D

        legend_handles.extend(
            [
                Line2D([0], [0], color="#333333", linewidth=1.4),
                Line2D(
                    [0],
                    [0],
                    color="#333333",
                    linewidth=1.6,
                    linestyle="--",
                ),
            ]
        )
        legend_labels.extend(
            ["Smoothed data", "Concentration-weighted 1:1 fit"]
        )
    legend_options = {
        "handles": legend_handles,
        "labels": legend_labels,
        "title": legend_title,
        "fontsize": font_size,
        "title_fontsize": font_size,
        "frameon": legend_frame,
        "ncol": legend_columns,
    }
    if legend_location != "outside":
        if legend_bbox is not None:
            axes.legend(
                loc=legend_location,
                bbox_to_anchor=legend_bbox,
                **legend_options,
            )
        else:
            axes.legend(loc=legend_location, **legend_options)
    else:
        axes.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            **legend_options,
        )
    figure.tight_layout()
    return figure


def build_residual_figure(plt, data: BLIData, fit_result: KineticFitResult):
    """Plot corrected-unsmoothed residuals for the fitted time windows."""

    import numpy as np

    figure, axes = plt.subplots(figsize=(12, 5.5))
    time_values = np.asarray(data.x_values, dtype=float)
    association_mask = (
        (time_values >= 420.0 + fit_result.guard_seconds)
        & (time_values < 720.0)
    )
    dissociation_mask = (
        (time_values >= 720.0 + fit_result.guard_seconds)
        & (time_values < 1020.0)
    )
    concentrations_um = [float(value) for value in data.concentrations]
    concentration_ranks = {
        value: rank for rank, value in enumerate(sorted(set(concentrations_um)))
    }
    rank_denominator = max(len(concentration_ranks) - 1, 1)
    blue_colormap = plt.get_cmap("Blues")

    for trace_index in fit_result.fit_indices:
        concentration_um = concentrations_um[trace_index]
        rank = concentration_ranks[concentration_um]
        shade = 0.30 + 0.60 * rank / rank_denominator
        trace = np.asarray(data.traces[trace_index], dtype=float)
        for mask, label in (
            (association_mask, f"{concentration_um:g} µM"),
            (dissociation_mask, "_nolegend_"),
        ):
            predicted = kinetic_response(
                time_values[mask],
                concentration_um * 1e-6,
                fit_result.rmax_by_index[trace_index],
                fit_result.ka,
                fit_result.kd,
            )
            axes.plot(
                time_values[mask] - 420.0,
                trace[mask] - predicted,
                color=blue_colormap(shade),
                linewidth=0.8,
                label=label,
            )

    axes.axhline(0.0, color="#333333", linewidth=0.9, zorder=3)
    axes.axvline(300.0, color="#666666", linestyle="--", linewidth=0.9)
    axes.text(
        150.0,
        0.97,
        "Association",
        transform=axes.get_xaxis_transform(),
        ha="center",
        va="top",
        color=PHASES[3][3],
        fontweight="bold",
    )
    axes.text(
        450.0,
        0.97,
        "Dissociation",
        transform=axes.get_xaxis_transform(),
        ha="center",
        va="top",
        color=PHASES[4][3],
        fontweight="bold",
    )
    axes.set_title(
        "Concentration-weighted Global 1:1 Fit Residuals "
        "(corrected, unsmoothed data)"
    )
    axes.set_xlabel("Time (s)")
    axes.set_ylabel("Residual: data − fit (nm)")
    axes.set_xlim(0.0, 600.0)
    axes.legend(
        title="Concentration",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )
    figure.tight_layout()
    return figure


def build_local_fit_figure(
    plt,
    smoothed_data: BLIData,
    local_results: list[LocalTraceFit],
):
    """Create separate association and dissociation panels for local fits."""

    import numpy as np
    from matplotlib.lines import Line2D

    row_count = len(local_results)
    figure, axes_grid = plt.subplots(
        row_count,
        2,
        figsize=(12, 2.5 * row_count),
        sharex="col",
        sharey="row",
        squeeze=False,
    )
    concentrations_um = [float(value) for value in smoothed_data.concentrations]
    concentration_ranks = {
        value: rank for rank, value in enumerate(sorted(set(concentrations_um)))
    }
    rank_denominator = max(len(concentration_ranks) - 1, 1)
    blue_colormap = plt.get_cmap("Blues")
    association_start = bisect_left(smoothed_data.x_values, 420.0)
    association_end = bisect_left(smoothed_data.x_values, 720.0)
    dissociation_start = bisect_left(smoothed_data.x_values, 720.0)
    dissociation_end = bisect_left(smoothed_data.x_values, 1020.0)
    association_x = np.linspace(0.0, 300.0, 1201)
    dissociation_x = np.linspace(0.0, 300.0, 1201)

    for row_index, result in enumerate(local_results):
        rank = concentration_ranks[result.concentration_um]
        shade = 0.30 + 0.60 * rank / rank_denominator
        color = blue_colormap(shade)
        association_axes = axes_grid[row_index, 0]
        dissociation_axes = axes_grid[row_index, 1]
        association_axes.plot(
            np.asarray(
                smoothed_data.x_values[association_start:association_end]
            )
            - 420.0,
            smoothed_data.traces[result.index][association_start:association_end],
            color=color,
            linewidth=1.2,
            zorder=2,
        )
        association_axes.plot(
            association_x,
            result.association_amplitude_nm
            * (1.0 - np.exp(-result.kobs * association_x)),
            color=color,
            linewidth=1.6,
            linestyle="--",
            zorder=5,
        )
        dissociation_axes.plot(
            np.asarray(
                smoothed_data.x_values[dissociation_start:dissociation_end]
            )
            - 720.0,
            smoothed_data.traces[result.index][dissociation_start:dissociation_end],
            color=color,
            linewidth=1.2,
            zorder=2,
        )
        dissociation_axes.plot(
            dissociation_x,
            result.dissociation_amplitude_nm
            * np.exp(-result.kd * dissociation_x),
            color=color,
            linewidth=1.6,
            linestyle="--",
            zorder=5,
        )
        association_axes.set_ylabel(
            f"{result.concentration_um:g} µM\nResponse (nm)"
        )
        for axes in (association_axes, dissociation_axes):
            axes.set_xlim(0.0, 300.0)
            axes.grid(False)
        association_axes.text(
            0.98,
            0.08,
            f"R² = {result.association_r_squared:.3f}",
            transform=association_axes.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
        )
        dissociation_axes.text(
            0.98,
            0.08,
            f"R² = {result.dissociation_r_squared:.3f}",
            transform=dissociation_axes.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
        )

    axes_grid[0, 0].set_title("Association: independent local fits")
    axes_grid[0, 1].set_title("Dissociation: independent local fits")
    axes_grid[-1, 0].set_xlabel("Phase time (s)")
    axes_grid[-1, 1].set_xlabel("Phase time (s)")

    style_handles = [
        Line2D([0], [0], color="#333333", linewidth=1.4),
        Line2D(
            [0],
            [0],
            color="#333333",
            linewidth=1.6,
            linestyle="--",
        ),
    ]
    axes_grid[0, 1].legend(
        style_handles,
        ["Smoothed data", "Local fit"],
        loc="upper right",
        fontsize=8,
    )
    figure.suptitle("Separate Local Association and Dissociation Fits")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    return figure


def export_local_fit_results(
    path: Path,
    local_results: list[LocalTraceFit],
) -> None:
    """Export independent local association and dissociation parameters."""

    fieldnames = [
        "sensor",
        "concentration_uM",
        "association_model",
        "dissociation_model",
        "transition_guard_seconds",
        "association_amplitude_nm",
        "kobs_s-1",
        "kobs_95ci_low",
        "kobs_95ci_high",
        "dissociation_amplitude_nm",
        "kd_s-1",
        "kd_95ci_low",
        "kd_95ci_high",
        "ka_M-1_s-1",
        "KD_M",
        "KD_uM",
        "association_RMSE_nm",
        "association_R_squared",
        "dissociation_RMSE_nm",
        "dissociation_R_squared",
        "note",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in local_results:
            writer.writerow(
                {
                    "sensor": result.sensor,
                    "concentration_uM": result.concentration_um,
                    "association_model": "A*(1-exp(-kobs*t))",
                    "dissociation_model": "D*exp(-kd*t)",
                    "transition_guard_seconds": result.guard_seconds,
                    "association_amplitude_nm": result.association_amplitude_nm,
                    "kobs_s-1": result.kobs,
                    "kobs_95ci_low": result.kobs_ci[0],
                    "kobs_95ci_high": result.kobs_ci[1],
                    "dissociation_amplitude_nm": (
                        result.dissociation_amplitude_nm
                    ),
                    "kd_s-1": result.kd,
                    "kd_95ci_low": result.kd_ci[0],
                    "kd_95ci_high": result.kd_ci[1],
                    "ka_M-1_s-1": result.ka,
                    "KD_M": result.equilibrium_kd_m,
                    "KD_uM": result.equilibrium_kd_m * 1e6,
                    "association_RMSE_nm": result.association_rmse_nm,
                    "association_R_squared": result.association_r_squared,
                    "dissociation_RMSE_nm": result.dissociation_rmse_nm,
                    "dissociation_R_squared": result.dissociation_r_squared,
                    "note": (
                        "ka=(kobs-kd)/C; invalid when kobs<=kd. Local fits are "
                        "independent and are not concentration weighted."
                    ),
                }
            )
    print(f"Saved local fit results to {path.resolve()}")


def export_fit_results(
    path: Path,
    processing: ProcessedKinetics,
    fit_result: KineticFitResult,
) -> None:
    """Write global parameters and per-sensor diagnostics to a CSV file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fitted_concentration_text = ", ".join(
        f"{stats.concentration_um:g}" for stats in fit_result.trace_stats
    )
    fieldnames = [
        "scope",
        "sensor",
        "concentration_uM",
        "concentration_weight_C_over_Cmax",
        "model",
        "objective_weighting",
        "baseline_alignment",
        "boundary_correction",
        "transition_guard_seconds",
        "boundary_extrapolation_window_seconds",
        "association_fit_window_s",
        "dissociation_fit_window_s",
        "ka_M-1_s-1",
        "ka_95ci_low",
        "ka_95ci_high",
        "kd_s-1",
        "kd_95ci_low",
        "kd_95ci_high",
        "KD_M",
        "KD_uM",
        "KD_95ci_low_uM",
        "KD_95ci_high_uM",
        "Rmax_nm",
        "Rmax_95ci_low_nm",
        "Rmax_95ci_high_nm",
        "baseline_noise_nm",
        "RMSE_nm",
        "R_squared",
        "CI_note",
    ]
    global_values = {
        "model": "1:1 global; Rmax unlinked by sensor",
        "objective_weighting": fit_result.weighting_description,
        "baseline_alignment": "Theil-Sen fit over 410-420 s; extrapolated to 420 s",
        "boundary_correction": (
            "Theil-Sen extrapolation; transition guard excluded"
        ),
        "transition_guard_seconds": processing.guard_seconds,
        "boundary_extrapolation_window_seconds": (
            processing.extrapolation_window_seconds
        ),
        "association_fit_window_s": (
            f"{420.0 + fit_result.guard_seconds:g}-719.8"
        ),
        "dissociation_fit_window_s": (
            f"{720.0 + fit_result.guard_seconds:g}-1019.8"
        ),
        "ka_M-1_s-1": fit_result.ka,
        "ka_95ci_low": fit_result.ka_ci[0],
        "ka_95ci_high": fit_result.ka_ci[1],
        "kd_s-1": fit_result.kd,
        "kd_95ci_low": fit_result.kd_ci[0],
        "kd_95ci_high": fit_result.kd_ci[1],
        "KD_M": fit_result.equilibrium_kd_m,
        "KD_uM": fit_result.equilibrium_kd_m * 1e6,
        "KD_95ci_low_uM": fit_result.equilibrium_kd_ci_m[0] * 1e6,
        "KD_95ci_high_uM": fit_result.equilibrium_kd_ci_m[1] * 1e6,
        "CI_note": (
            "Jacobian-based approximate 95% CI; may be optimistic for "
            "autocorrelated sensorgram residuals"
        ),
    }

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "scope": "global",
                "sensor": f"selected concentrations: {fitted_concentration_text} uM",
                **global_values,
                "RMSE_nm": fit_result.global_rmse_nm,
                "R_squared": fit_result.global_r_squared,
            }
        )
        for stats in fit_result.trace_stats:
            writer.writerow(
                {
                    "scope": "sensor",
                    "sensor": stats.sensor,
                    "concentration_uM": stats.concentration_um,
                    "concentration_weight_C_over_Cmax": (
                        stats.concentration_weight
                    ),
                    **global_values,
                    "Rmax_nm": stats.rmax_nm,
                    "Rmax_95ci_low_nm": stats.rmax_ci_low_nm,
                    "Rmax_95ci_high_nm": stats.rmax_ci_high_nm,
                    "baseline_noise_nm": stats.baseline_noise_nm,
                    "RMSE_nm": stats.rmse_nm,
                    "R_squared": stats.r_squared,
                }
            )
    print(f"Saved fit results to {path.resolve()}")


def run_boundary_sensitivity(data: BLIData) -> list[dict[str, float | int | str]]:
    """Refit a grid of guard intervals and extrapolation windows."""

    records: list[dict[str, float | int | str]] = []
    for guard_seconds in (2.0, 3.0, 5.0, 7.0):
        for window_seconds in (5.0, 10.0, 15.0):
            processed = process_association_dissociation(
                data,
                guard_seconds=guard_seconds,
                extrapolation_window_seconds=window_seconds,
                verbose=False,
            )
            fit_result = fit_global_kinetics(
                processed.corrected,
                guard_seconds=guard_seconds,
                verbose=False,
            )
            records.append(
                {
                    "guard_seconds": guard_seconds,
                    "extrapolation_window_seconds": window_seconds,
                    "objective_weighting": fit_result.weighting_description,
                    "ka_M-1_s-1": fit_result.ka,
                    "kd_s-1": fit_result.kd,
                    "KD_uM": fit_result.equilibrium_kd_m * 1e6,
                    "global_R_squared": fit_result.global_r_squared,
                    "global_RMSE_nm": fit_result.global_rmse_nm,
                    "weak_trace_count_R2_below_0.8": sum(
                        stats.r_squared < 0.8 for stats in fit_result.trace_stats
                    ),
                }
            )

    ka_values = [float(record["ka_M-1_s-1"]) for record in records]
    kd_values = [float(record["kd_s-1"]) for record in records]
    equilibrium_values = [float(record["KD_uM"]) for record in records]
    print(
        "Boundary sensitivity ranges: "
        f"ka={min(ka_values):.4g}-{max(ka_values):.4g} M^-1 s^-1, "
        f"kd={min(kd_values):.4g}-{max(kd_values):.4g} s^-1, "
        f"KD={min(equilibrium_values):.4g}-{max(equilibrium_values):.4g} uM"
    )
    return records


def export_sensitivity_results(
    path: Path,
    records: list[dict[str, float | int | str]],
) -> None:
    """Save the boundary sensitivity grid to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved boundary sensitivity results to {path.resolve()}")


def plot_bli_data(
    data: BLIData,
    output: Path | None = None,
    show: bool = True,
    title: str | None = None,
    dpi: int = 150,
) -> None:
    """Create full and association/dissociation BLI plots."""

    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit(
            "matplotlib is required. Install it with: python -m pip install matplotlib"
        ) from error

    full_title = title or "Raw"
    detail_title = "Association/Dissociation"
    full_figure = build_bli_figure(plt, data, PHASES, full_title)
    processed = process_association_dissociation(data)
    fit_result = fit_global_kinetics(
        processed.corrected,
        guard_seconds=processed.guard_seconds,
    )
    local_results = fit_local_kinetics(
        processed.corrected,
        guard_seconds=processed.guard_seconds,
    )
    sensitivity_records = run_boundary_sensitivity(data)
    detail_figure = build_bli_figure(
        plt,
        processed.smoothed,
        PHASES[3:],
        detail_title,
        y_label="Response (nm)",
        shade_phases=False,
        time_offset=PHASES[3][1],
        fit_result=fit_result,
        exclude_zero_concentration=True,
        show_phase_transitions=True,
    )
    compact_figure = build_bli_figure(
        plt,
        processed.smoothed,
        PHASES[3:],
        "",
        y_label="Response (nm)",
        shade_phases=False,
        time_offset=PHASES[3][1],
        fit_result=fit_result,
        exclude_zero_concentration=True,
        show_phase_transitions=True,
        figure_size=(3, 3),
        font_size=8,
        legend_location="upper center",
        fit_text_location=(0.985, 0.82),
        fit_text_vertical_alignment="top",
        phase_label_color="black",
        hide_top_right_spines=True,
        phase_label_y=0.985,
        include_fit_style_legend=False,
        legend_title=None,
        legend_bbox=(0.5, -0.20),
        legend_frame=False,
        compact_fit_text=True,
        legend_columns=3,
        include_fit_r_squared=False,
        phase_label_box=False,
        phase_label_fontweight="normal",
        include_weighting_label=False,
    )
    residual_figure = build_residual_figure(plt, processed.corrected, fit_result)
    local_fit_figure = build_local_fit_figure(
        plt,
        processed.smoothed,
        local_results,
    )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        detail_output = output.with_name(
            f"{output.stem}_association_dissociation{output.suffix}"
        )
        residual_output = output.with_name(
            f"{output.stem}_kinetic_fit_residuals{output.suffix}"
        )
        compact_output = output.with_name(
            f"{output.stem}_association_dissociation_3x3{output.suffix}"
        )
        results_output = output.with_name(
            f"{output.stem}_kinetic_fit_results.csv"
        )
        sensitivity_output = output.with_name(
            f"{output.stem}_kinetic_fit_sensitivity.csv"
        )
        local_plot_output = output.with_name(
            f"{output.stem}_local_association_dissociation_fits{output.suffix}"
        )
        local_results_output = output.with_name(
            f"{output.stem}_local_fit_results.csv"
        )
        full_figure.savefig(output, dpi=dpi, bbox_inches="tight")
        detail_figure.savefig(detail_output, dpi=dpi, bbox_inches="tight")
        compact_figure.savefig(compact_output, dpi=dpi)
        residual_figure.savefig(residual_output, dpi=dpi, bbox_inches="tight")
        local_fit_figure.savefig(local_plot_output, dpi=dpi, bbox_inches="tight")
        export_fit_results(results_output, processed, fit_result)
        export_sensitivity_results(sensitivity_output, sensitivity_records)
        export_local_fit_results(local_results_output, local_results)
        print(f"Saved plot to {output.resolve()}")
        print(f"Saved plot to {detail_output.resolve()}")
        print(f"Saved 3x3 plot to {compact_output.resolve()}")
        print(f"Saved residual plot to {residual_output.resolve()}")
        print(f"Saved local fit plot to {local_plot_output.resolve()}")

    if show:
        plt.show()
    else:
        plt.close(full_figure)
        plt.close(detail_figure)
        plt.close(compact_figure)
        plt.close(residual_figure)
        plt.close(local_fit_figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load an Octet BLI CSV export, perform global and local kinetic "
            "fits, and plot the traces."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="CSV file to load (default: the only CSV in ./data)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help=(
            "Base PNG filename used inside ./output "
            "(default: bli_plot.png)"
        ),
    )
    parser.add_argument("--title", help="Custom plot title")
    parser.add_argument("--dpi", type=int, default=150, help="Saved image DPI (default: 150)")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the generated files without opening interactive plot windows",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        input_path = args.input or default_csv_path()
        data = load_bli_csv(input_path)
    except (FileNotFoundError, OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error

    print(
        f"Loaded {len(data.x_values):,} rows and {len(data.traces)} traces "
        f"from {data.source}"
    )
    output_name = args.output.name if args.output else "bli_plot.png"
    output_path = Path(output_name)
    if not output_path.suffix:
        output_path = output_path.with_suffix(".png")
    output_path = Path(__file__).resolve().parent / "output" / output_path
    plot_bli_data(
        data,
        output=output_path,
        show=not args.no_show,
        title=args.title,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()

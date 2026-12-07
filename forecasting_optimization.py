"""Causal weekly price forecasts and stochastic bulk carrier fleet renewal.

Use forecast_ceemdan_rf for forecasting, prepare_voyage_inputs for the
forecast-to-model interface, and build_fleet_model and solve_fleet for the MILP.
Dependencies: numpy, pandas, EMD-signal, scikit-learn, Pyomo and gurobipy.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from PyEMD import CEEMDAN
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from pyomo.core.expr.numeric_expr import LinearExpression
from pyomo.repn.standard_repn import generate_standard_repn


# Causal weekly forecasting

def _ce_bands(y, origin, config):
    length = config["length"]
    segment = np.asarray(y[max(0, origin + 1 - length) if length else 0:origin + 1], float)
    if config["transform"] == "log":
        segment = np.log(segment)
    n = len(segment)
    signal = segment
    padding = config["padding"]
    if padding:
        if config["extension"] == "mirror":
            signal = np.r_[segment, segment[-2:-padding - 2:-1]]
        else:
            tail = segment[-config["padding_window"]:]
            slope = np.polyfit(np.arange(len(tail)), tail, 1)[0]
            limit = max(np.std(np.diff(tail)), config["padding_slope_floor"])
            signal = np.r_[segment, segment[-1] + np.clip(slope, -limit, limit) * np.arange(1, padding + 1)]
    estimator = CEEMDAN(**config["ceemdan_options"])
    estimator.noise_seed(config["seed"])
    modes = estimator.ceemdan(signal, max_imf=config["max_imf"])[:, :n]
    if config["alignment"] == "native_rank":
        bands = np.zeros((config["max_imf"] + 1, n))
        take = min(config["max_imf"], len(modes) - 1)
        bands[:take] = modes[:take]
        bands[-1] = modes[take:].sum(axis=0)
    else:
        boundaries = config["period_breaks"]
        bands = np.zeros((len(boundaries) + 2, n))
        for mode in modes[:-1]:
            crossings = np.sum(np.diff(np.signbit(mode - mode.mean())) != 0)
            period = 2 * n / max(crossings, 1)
            bands[np.searchsorted(boundaries, period, side="left")] += mode
        bands[-1] = modes[-1]
    np.testing.assert_allclose(bands.sum(axis=0), segment, rtol=1e-9, atol=1e-8)
    return bands


def _published_exogenous(exogenous, origin, lag, projection):
    if exogenous is None:
        return None
    history = np.asarray(exogenous[:max(0, origin + 1 - lag)], float)
    observed = np.flatnonzero(np.isfinite(history))
    if not len(observed):
        raise ValueError("No published exogenous observations at the forecast origin.")
    last = observed[-1]
    known = history[:last + 1]
    if not np.isfinite(known).all():
        raise ValueError("The exogenous history has an internal gap.")
    gap = len(history) - last - 1
    if gap == 0:
        return known
    if projection is None:
        raise ValueError("Provide the exogenous projection configuration for a missing tail.")
    log_prices = np.log(known[-projection["window"]:])
    center = float(np.median(log_prices))
    before = log_prices[:-1] - center
    after = log_prices[1:] - center
    phi = (np.clip(np.dot(before, after) / (np.dot(before, before) + projection["ridge"]),
                   *projection["coefficient_bounds"])
           if len(log_prices) > projection["minimum_observations"] else projection["short_sample_phi"])
    return np.r_[known, np.exp(center + phi ** np.arange(1, gap + 1) * (log_prices[-1] - center))]


def _edge_window(values, width):
    return np.pad(values, (max(0, width - len(values)), 0), mode="edge")[-width:]


def _tail_statistics(values, width):
    tail = values[-width:]
    slope = np.polyfit(np.arange(len(tail)), tail, 1)[0] if len(tail) > 1 else 0.
    return tail[-1], np.mean(tail), np.std(tail), slope, float(np.mean(tail ** 2))


def _prefix_features(y, o, ex, bands, c):
    window = c["window"]
    current = y[o]
    relative = c["target_mode"] != "level"
    history = _edge_window(y[:o + 1], window)
    result = list(np.log(history / current) if relative else np.log(history))
    for width in c["statistics_windows"]:
        z = y[max(0, o + 1 - width):o + 1]
        result.extend((np.log(np.mean(z) / current), np.log(np.median(z) / current),
                       np.std(np.diff(np.log(z))), np.log(current / z[0])))
    if c["absolute_anchor"]:
        result.append(np.log(current))
    if c.get("calendar_cycle"):
        angle = 2 * np.pi * o / c["calendar_cycle"]
        result.extend((np.sin(angle), np.cos(angle)))
    if ex is not None:
        last = ex[-1]
        tail = _edge_window(ex, window)
        result.extend(np.log(tail / last) if relative else np.log(tail))
        result.extend((np.log(last), np.log(current / last)))
        end = len(ex)
        for width in c["exogenous_windows"]:
            e = ex[-width:]
            target = y[end - len(e):end]
            result.extend((np.log(last / e[0]), np.std(np.diff(np.log(e))), np.mean(target / e),
                           np.log(current / (np.mean(e) * c["exogenous_conversion_numerator"]
                                              / c["exogenous_conversion_denominator"]))))
    if bands is not None:
        scale = 1. if c["decomposition"]["transform"] == "log" else current
        for index in c["feature_imfs"]:
            z = bands[index] / scale
            if c["include_imf_window"]:
                result.extend(_edge_window(z, window))
            for width in c["imf_windows"]:
                result.extend(_tail_statistics(z, width))
    return np.asarray(result, float)


def _market_state(y, c):
    z = np.log(y[-c["history_window"]:])
    ret = np.diff(z)
    vol = np.std(ret[-c["volatility_window"]:]) + c["volatility_epsilon"]
    return np.array([z[-1] - np.median(z[-c["level_window"]:]),
                     *(z[-1] - z[-min(lag + 1, len(z))] for lag in c["return_lags"]),
                     np.std(ret[-c["short_volatility_window"]:]) / vol, vol])


def _hybrid_features(y, o, date, ex, bands, c):
    history = y[:o + 1]
    log_prices = np.log(np.maximum(history, c["feature_floor"]))
    last = log_prices[-1]
    result = [last] if c.get("level_feature") else []
    result.extend(last - log_prices[-min(lag + 1, len(log_prices))] for lag in c["return_lags"])
    for width in c["statistics_windows"]:
        z = log_prices[-width:]
        changes = np.diff(z)
        result.extend((np.mean(z) - last, np.median(z) - last, np.std(z),
                       np.std(changes) if len(changes) else 0.,
                       np.polyfit(np.arange(len(z)), z, 1)[0]))
    result.extend(_market_state(history, c["market_state"]))
    recent = log_prices[-c["window"]:]
    result.extend(recent[np.linspace(0, len(recent) - 1, c["window_samples"]).astype(int)] - last)
    week = pd.Timestamp(date).isocalendar().week
    angle = 2 * np.pi * week / c["calendar_cycle"]
    result.extend((np.sin(angle), np.cos(angle)))
    if c.get("filterbank_spans"):
        smoothed = []
        for span in c["filterbank_spans"]:
            value = log_prices[0]
            for price in log_prices[1:]:
                value += 2 / (span + 1) * (price - value)
            smoothed.append(value)
        result.extend(np.array(smoothed) - last)
        result.extend(np.diff(smoothed))
    if ex is not None:
        z = np.log(np.maximum(ex, c["feature_floor"]))
        last_ex = z[-1]
        for width in c["exogenous_windows"]:
            result.extend((last_ex - z[-min(width, len(z))], last_ex - np.median(z[-width:]),
                           np.std(np.diff(z[-width:])), last - last_ex))
    regular = np.nan_to_num(np.array(result, float), nan=0, posinf=c["infinite_feature_value"],
                            neginf=-c["infinite_feature_value"])
    if bands is None:
        return regular
    scale = 1. if c["decomposition"]["transform"] == "log" else max(history[-1], c["price_floor"])
    detail = []
    for b in c["feature_imfs"]:
        row = bands[b]
        for width in c["imf_windows"]:
            last_b, mean, std, slope, _ = _tail_statistics(row, width)
            detail.extend((last_b / scale, mean / scale, std / scale, slope / scale))
        detail.append(np.log1p(float(np.mean(row ** 2))))
    return np.r_[regular, detail]


def _kalman_anchor(y, horizon, c):
    history = np.log(y[-c["window"]:])
    returns = np.diff(history)
    mad = np.median(abs(returns - np.median(returns))) * c["mad_scale"]
    variance = max(mad ** 2, c["variance_floor"])
    transition = np.array([[1., c["phi"]], [0., c["phi"]]])
    noise = np.diag([variance * c["level_noise"], variance * c["trend_noise"]])
    state = np.array([history[0], 0.])
    covariance = np.eye(2) * variance
    for sample in history[1:]:
        state = transition @ state
        covariance = transition @ covariance @ transition.T + noise
        innovation = sample - state[0]
        uncertainty = covariance[0, 0] + variance * c["measurement"]
        if c.get("robust_cutoff"):
            radius = c["robust_cutoff"] * np.sqrt(uncertainty)
            innovation = np.clip(innovation, -radius, radius)
        gain = covariance[:, 0] / uncertainty
        state += gain * innovation
        covariance -= np.outer(gain, covariance[0])
    residual = history[-1] - state[0]
    points = []
    for step in range(1, horizon + 1):
        state = transition @ state
        points.append(state[0] + residual * np.exp(-step / c["anchor_tau"]))
    return np.exp(np.clip(points, *c["log_clip"]))


def _forecast_anchor(y, ex, horizon, c):
    mode = c["mode"]
    last = y[-1]
    h = np.arange(1, horizon + 1)
    if mode == "last":
        return np.full(horizon, last)
    if mode == "kalman":
        return _kalman_anchor(y, horizon, c)
    if mode == "gas_basis" and ex is not None:
        n = min(len(ex), len(y) - 1, c["window"])
        gas = ex[-n:]
        target = y[-n - 1:-1]
        design = np.c_[np.ones(n), gas]
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
        residual = target - design @ coef
        keep = (abs(residual - np.median(residual))
                < c["mad_cutoff"] * (np.median(abs(residual - np.median(residual))) + c["mad_epsilon"]))
        if keep.sum() > c["minimum_robust_samples"]:
            coef = np.linalg.lstsq(design[keep], target[keep], rcond=None)[0]
        implied = max(c["price_floor"], (last - coef[0]) / max(coef[1], c["minimum_slope"]))
        center = np.median(ex[-c["gas_center_window"]:])
        gas_path = center + (implied - center) * np.exp(-h / c["tau"])
        return np.maximum(coef[0] + coef[1] * gas_path, c["price_floor"])
    if mode == "gas_basis":
        return _forecast_anchor(y, ex, horizon, c["fallback"])
    history = y[-c["window"]:]
    if mode == "mean":
        return np.full(horizon, np.mean(history))
    if mode == "median":
        return np.full(horizon, np.median(history))
    z = np.log(history)
    if mode == "meanrev":
        change = np.median(z) - np.log(last)
    elif mode == "trend":
        width = max(2, len(z) // 3)
        slope = (np.median(z[-width:]) - np.median(z[:width])) / max(len(z) - width, 1)
        change = c["gain"] * slope * c["tau"]
    elif mode == "multiscale":
        change = sum(coef * np.log(last / y[-lag - 1]) for lag, coef in c["lag_coefficients"].items())
        return last * np.exp(np.clip(change * (1 - np.exp(-h / c["tau"])), *c["change_clip"]))
    else:
        raise ValueError(f"Unknown price anchor: {mode}")
    return np.exp(np.clip(np.log(last) + change * (1 - np.exp(-h / c["tau"])), *c["log_clip"]))


def _rf_direct(X, Y, query, weights, config, groups, *, native_labels=False):
    """Fit RF outputs to the specified horizon blocks and expand to weekly steps."""
    labels = Y if native_labels else np.stack([Y[:, a:b].mean(axis=1) for a, b in groups], axis=1)
    if config.get("standardize_features"):
        feature_scaler = StandardScaler().fit(X)
        X, query = feature_scaler.transform(X), feature_scaler.transform(query)
    target_scaler = StandardScaler().fit(labels) if config.get("standardize_target") else None
    if target_scaler is not None:
        labels = target_scaler.transform(labels)
    model = RandomForestRegressor(**config["rf_options"])
    model.fit(X, labels, sample_weight=weights)
    quantile = config.get("quantile")
    if quantile:
        train_leaves = model.apply(X)
        leaves = model.apply(query)[0]
        mass = np.zeros(len(X))
        for j, leaf in enumerate(leaves):
            matched = train_leaves[:, j] == leaf
            mass[matched] += weights[matched] / (weights[matched].sum() + 1e-20)
        output = []
        for j in range(labels.shape[1]):
            order = np.argsort(labels[:, j])
            cumulative = np.cumsum(mass[order])
            index = min(len(order) - 1, np.searchsorted(cumulative, quantile * cumulative[-1]))
            output.append(labels[order[index], j])
        values = np.array(output).reshape(1, -1)
    else:
        values = np.asarray(model.predict(query)).reshape(1, -1)
    if target_scaler is not None:
        values = target_scaler.inverse_transform(values)
    return np.concatenate([np.repeat(v, b - a) for v, (a, b) in zip(values[0], groups)])


def _forecast_one(y, dates, origin, cutoff, c, exogenous):
    if c.get("missing_exogenous") == "disable" and exogenous is not None:
        published = exogenous[:max(0, origin + 1 - c["exogenous_lag"])]
        if not np.isfinite(published).all():
            exogenous = None
    horizon = c["horizon"]
    architecture = c["architecture"]
    ex_cache = {}

    def observed(t):
        if t not in ex_cache:
            ex_cache[t] = _published_exogenous(exogenous, t, c["exogenous_lag"],
                                                c.get("exogenous_projection")) if c.get("use_exogenous") else None
        return ex_cache[t]

    def anchor(t, cfg):
        return _forecast_anchor(y[:t + 1], observed(t), horizon, cfg)

    if architecture == "stable_pool":
        members = [_forecast_one(y, dates, origin, cutoff, model, exogenous) for model in c["members"]]
        center = np.median(np.array(members), axis=0)
        prior = anchor(origin, c["anchor"])
        share = c["pool_share"]
        result = (prior * np.exp(share * np.log(np.maximum(center, c["price_floor"]) / prior))
                  if c["pool_mode"] == "log" else share * center + (1 - share) * prior)
        result = np.maximum(result, c["price_floor"])
        if c.get("final_blend"):
            blend = c["final_blend"]
            result = combine_forecast(result, y[:origin + 1], blend, exogenous=observed(origin))
        return result

    start = c["minimum_origin"]
    if c.get("window_sets_training_start"):
        start = max(start, c["window"] - 1)
    if c.get("training_weeks"):
        start = max(start, cutoff - c["training_weeks"])
    stride = c["training_stride"]
    if c.get("training_grid_anchor") is not None:
        start += (c["training_grid_anchor"] - start) % stride
    train = np.arange(start, cutoff - horizon + 1, stride)
    if len(train) < c["minimum_training_samples"]:
        raise ValueError("Insufficient fully observed training horizons.")
    decomp = c.get("decomposition")
    component = architecture in ("component", "native")

    @lru_cache(maxsize=None)
    def bands(t):
        return None if architecture == "raw" else _ce_bands(y, t, decomp)

    def features(t):
        if c["feature_layout"] == "hybrid":
            return _hybrid_features(y, t, dates[t], observed(t), bands(t), c)
        return _prefix_features(y, t, observed(t), bands(t), c)

    X = np.array([features(t) for t in train])
    query = features(origin)[None, :]
    future = y[train[:, None] + np.arange(1, horizon + 1)]
    weights = np.ones(len(train))
    if c.get("half_life"):
        weights *= 2. ** (-(cutoff - train - horizon) / c["half_life"])
    if c.get("robust_weight_scale"):
        weights /= 1 + abs(np.log(y[train + horizon] / y[train])) / c["robust_weight_scale"]
    if c.get("mape_weight"):
        weights /= np.mean(future, axis=1)
    if c.get("regime_weight"):
        regime = c["regime_weight"]
        states = np.array([_market_state(y[:t + 1], c["market_state"]) for t in train])
        current = _market_state(y[:origin + 1], c["market_state"])
        scale = np.maximum(states.std(axis=0), regime["scale_floor"])
        weights *= regime["base"] + (1 - regime["base"]) * np.exp(
            -np.mean(((states - current) / scale) ** 2, axis=1) / 2)
    groups = c.get("horizon_groups")
    if groups is None:
        groups = [(j, j + 1) for j in range(horizon)]
    elif [j for a, b in groups for j in range(a, b)] != list(range(horizon)):
        raise ValueError("Horizon groups must partition the forecast steps in order.")

    if component:
        # Later IMF samples are training labels matured by the fit cutoff.
        old = np.array([bands(t)[:, -1] for t in train])
        new = np.array([bands(t + horizon)[:, -horizon:] for t in train])
        now = bands(origin)[:, -1]
        mode = decomp["transform"]
        parts = []
        for j in c["prediction_imfs"]:
            if architecture == "native":
                # Each horizon block is averaged before subtracting the origin IMF.
                # Do this in the label domain to retain the original operation order.
                labels = np.stack([new[:, j, a:b].mean(axis=1) - old[:, j]
                                   for a, b in groups], axis=1)
            else:
                labels = new[:, j, :] - old[:, j, None]
                if mode != "log":
                    labels /= y[train, None]
            delta = _rf_direct(X, labels, query, weights, c, groups, native_labels=architecture == "native")
            scale = y[origin] if architecture == "component" and mode != "log" else 1.
            parts.append(delta * scale + now[j])
        total = np.sum(parts, axis=0)
        result = np.exp(np.clip(total, *c["component_log_clip"])) if mode == "log" else total
    else:
        mode = c["target_mode"]
        base = y[train, None]
        last = y[origin]
        if mode == "level":
            labels = future
        elif mode == "abs_delta":
            labels = future - base
        elif mode in ("pct", "delta"):
            labels = future / base - 1
        else:
            labels = np.log(future / base)
        if mode == "anchor_log":
            labels = np.log(future / np.array([anchor(t, c["anchor"]) for t in train]))
        if mode == "vol_log":
            def volatility(t):
                history = y[max(0, t - c["volatility_window"]):t + 1]
                return max(np.std(np.diff(np.log(history))), c["volatility_floor"])
            labels /= np.array([volatility(t) for t in train])[:, None]
        z = _rf_direct(X, labels, query, weights, c, groups)
        if mode == "level":
            result = z
        elif mode == "abs_delta":
            result = last + z
        elif mode in ("pct", "delta"):
            result = last * (1 + z)
        else:
            if mode == "vol_log":
                z *= volatility(origin)
            reference = anchor(origin, c["anchor"]) if mode == "anchor_log" else last
            result = reference * np.exp(np.clip(z, *c["return_log_clip"]))

    if c.get("blend"):
        blend = c["blend"]
        share = blend["share"]
        if blend.get("state_gate"):
            gate = blend["state_gate"]
            state = _market_state(y[:origin + 1], c["market_state"])
            share = np.clip(share / (1 + abs(state[gate["index"]]) * gate["scale"]), *gate["bounds"])
        result = share * result + (1 - share) * anchor(origin, blend["anchor"])
    if c.get("volatility_bound"):
        bound = c["volatility_bound"]
        history = y[max(0, origin + 1 - bound["window"]):origin + 1]
        sigma = max(np.std(np.diff(np.log(history))), bound["volatility_floor"])
        cap = bound["scale"] * sigma * np.sqrt(np.arange(1, horizon + 1))
        result = np.clip(result, y[origin] * np.exp(-cap), y[origin] * np.exp(cap))
    if c.get("final_blend"):
        blend = c["final_blend"]
        result = combine_forecast(np.maximum(result, c["price_floor"]), y[:origin + 1],
                                  blend, exogenous=observed(origin))
    return np.maximum(result, c["price_floor"])


def combine_forecast(prediction, history, configuration, *, exogenous=None):
    """Blend a CEEMDAN–RF price path with a history-based anchor."""
    prediction = np.asarray(prediction, float)
    history = np.asarray(history, float)
    anchor = _forecast_anchor(history, exogenous, len(prediction), configuration["anchor"])
    share = configuration["share"]
    return share * prediction + (1 - share) * anchor


def forecast_ceemdan_rf(target, dates, origin, config, *, exogenous=None, fit_cutoff=None):
    """Return a weekly price path and its dates for a single forecast origin.

    Target and optional exogenous input are aligned to dates. Origin and fit
    cutoff are zero-based row indices. The latter defaults to the origin.
    Configuration specifies horizon, architecture (feature, component, native,
    stable_pool or raw), feature_layout (prefix or hybrid), minimum_origin,
    training_stride, minimum_training_samples, and optional training_weeks
    and training_grid_anchor. Decomposition supplies CEEMDAN options, seed,
    prefix length, transform, boundary extension, maximum IMF and alignment.
    Provide feature_imfs and prediction_imfs as zero-based indices, feature
    windows in weeks, optional horizon_groups as half-open step slices, and
    rf_options as RandomForestRegressor keyword arguments. Exogenous settings
    specify the publication lag and treatment of missing observations.
    """
    dates = pd.DatetimeIndex(dates)
    y = np.asarray(target, float)
    cutoff = origin if fit_cutoff is None else fit_cutoff
    if y.ndim != 1 or len(dates) != len(y) or not 0 <= cutoff <= origin < len(y):
        raise ValueError("Invalid date alignment or forecast cutoff.")
    if not (dates[:origin + 1].to_series().diff().dropna() == pd.Timedelta(weeks=1)).all():
        raise ValueError("Target dates must lie on a consecutive weekly calendar.")
    if exogenous is not None:
        exogenous = np.asarray(exogenous, float)
        if exogenous.shape != y.shape:
            raise ValueError("Exogenous observations must align with the target calendar.")
    if not np.isfinite(y[:origin + 1]).all() or (y[:origin + 1] <= 0).any():
        raise ValueError("Target history must contain positive weekly prices.")
    forecast = _forecast_one(y[:origin + 1], dates, origin, cutoff, config, exogenous)
    out_dates = dates[origin] + pd.to_timedelta(np.arange(1, config["horizon"] + 1), unit="W")
    return {"origin_date": dates[origin], "target_dates": out_dates, "prediction": forecast}


def forecast_metrics(actual, prediction):
    """Return weekly MAE, RMSE, MAPE and the separate horizon-mean MAPE."""
    actual = np.atleast_2d(np.asarray(actual, float))
    predicted = np.atleast_2d(np.asarray(prediction, float))
    if actual.shape != predicted.shape or actual.ndim != 2:
        raise ValueError("Forecast and actual arrays must have the same origin-by-horizon shape.")
    errors = predicted - actual
    mse = float((errors ** 2).mean())
    return {"MAE": float(abs(errors).mean()), "RMSE": float(np.sqrt(mse)),
            "MAPE": float(100 * abs(errors / actual).mean()),
            "horizon_mean_MAPE": float(100 * abs((predicted.mean(1) - actual.mean(1)) / actual.mean(1)).mean())}


# Fleet inputs and voyage accounting

def _prepare_fleet_data(parameters):
    """Prepare indices and age-dependent economic coefficients."""
    d = dict(parameters)
    d["T_ALL"] = list(range(d["n_periods"]))
    d["T_FIRST"] = [0]
    d["T_SECOND"] = d["T_ALL"][1:]
    d["MAX_T"] = d["T_ALL"][-1]
    d["MAX_AGE"] = d["SCRAP_AGE"] = d["maximum_age_periods"]
    d["A"] = list(range(d["MAX_AGE"] + 1))
    d["RETROFIT_AGES"] = tuple(d["retrofit_ages"])
    d["S"] = [t for t in d["renewal_periods"] if t in d["T_ALL"] and t < d["decision_periods"]]
    d["FIRST_STAGE_SCENARIO"] = d["W"][0]

    if abs(sum(d["scenario_probability"][w] for w in d["W"]) - 1.0) > 1e-10:
        raise ValueError("Scenario probabilities must sum to one.")
    d["discount_factor"] = {t: (1 + d["interest_rate"]) ** (-t) for t in d["T_ALL"]}
    d["sell_price"] = {
        (k, a): terminal_value(d["resale_reference_purchase_cost"][k], d["scrap_price"][k],
                               a, d["sell_price_discount"], d["SCRAP_AGE"])
        for k in d["K"] for a in d["A"]
    }
    d["charter_in_cost"] = {}
    d["charter_out_revenue"] = {}
    for k, e in product(d["K"], d["E"]):
        base = d["charter_base_cost"][d["ship_hull"][k], e]
        charter_cost = base * d["charter_fuel_multiplier"][d["ship_fuel"][k]]
        d["charter_in_cost"][k, e] = charter_cost
        d["charter_out_revenue"][k, e] = charter_cost * d["charter_out_ratio"]
    d["freight_unit_factor"] = 1e-6  # USD to MUSD
    return d


def _operating_cost(data, k, t, w):
    costs = data["operating_cost"]
    hull = data["ship_hull"][k]
    for key in ((k, t, w), (k, t), k, (hull, t, w), (hull, t), hull):
        if key in costs:
            return costs[key]
    raise KeyError((k, t, w))


def terminal_value(new_price, scrap_price, age, resale_discount, maximum_age):
    """Residual value in MUSD at the end of a period. Age is in model periods."""
    return max(scrap_price, scrap_price + (new_price - scrap_price)
               * max(0.0, 1 - age / maximum_age) * resale_discount)


def forecast_means(forecasts, *, decision_date, horizon):
    """Map weekly forecast records to the price references used by the MILP.

    Each series in forecasts has origin_date, target_dates and prediction.
    Dates are weekly and aligned. Price predictions are in USD/t.
    """
    means = {}
    for name, series in forecasts.items():
        origin = pd.Timestamp(series["origin_date"])
        prediction = np.asarray(series["prediction"], float)
        dates = pd.DatetimeIndex(series["target_dates"])
        expected = origin + pd.to_timedelta(np.arange(1, horizon + 1), unit="W")
        if (origin >= pd.Timestamp(decision_date) or prediction.shape != (horizon,)
                or not dates.equals(pd.DatetimeIndex(expected)) or not np.isfinite(prediction).all()
                or (prediction <= 0).any()):
            raise ValueError(f"Invalid forecast series: {name}")
        means[name] = float(pd.Series(prediction).mean())
    return means


def effective_tank_capacity(gross_volume, density, filling_fraction, reserve_fraction):
    """Usable fuel mass (t) from gross volume (m³) and density (t/m³)."""
    return gross_volume * density * (filling_fraction - reserve_fraction)


def effective_route_payload(payload, hold_volume, stowage_factor):
    """Payload (t) restricted by hold volume (m³) and stowage (m³/t)."""
    return min(payload, hold_volume / stowage_factor)


@dataclass(frozen=True)
class _Energy:
    shaft_GJ: float
    auxiliary_GJ: float
    hull: str


def _voyage_profile(hull, distance_nm, cycle_days, vessel):
    dwt, speed, power = (vessel[k] for k in ("dwt_t", "speed_kn", "rated_power_kW"))
    sea_hours = distance_nm / speed
    port_hours = (24 * cycle_days - 2 * sea_hours) / 2
    if port_hours <= 0:
        raise ValueError(f"Cycle time is inconsistent with speed and distance for {hull}.")
    sea_aux = vessel["sea_auxiliary_load"] * power * sea_hours * .0036
    port_aux = vessel["port_auxiliary_load"] * power * port_hours * .0036
    lightship = vessel["lightship_fraction"] * dwt
    ballast_ratio = ((lightship + vessel["ballast_fraction"] * dwt) / (lightship + dwt)) ** (2 / 3)
    full_shaft = power * sea_hours * .0036
    return dwt, full_shaft, full_shaft * ballast_ratio, sea_aux, port_aux


def _phase_masses(energy, main, engineering):
    # SFC is mass per shaft kWh. Pilot share is relative to total engine heat.
    pilot = engineering["pilot_heat_share"][energy.hull, main]
    lhv = engineering["lhv_MJ_kg"]
    main_gj = energy.shaft_GJ / .0036 * engineering["main_sfc_kg_kWh"][main] * lhv[main] / 1000
    shaft = main_gj / (1 - pilot)
    auxiliary = energy.auxiliary_GJ / engineering["auxiliary_efficiency"]
    pilot_fuel = engineering["pilot_and_auxiliary_fuel"]
    fuel = {main: shaft * (1 - pilot) / lhv[main]}
    fuel[pilot_fuel] = fuel.get(pilot_fuel, 0.) + (shaft * pilot + auxiliary) / lhv[pilot_fuel]
    return fuel


def _leg_coefficients(hull, profile, main, capacity, engineering):
    dwt, full, ballast, sea_aux, port_aux = profile
    def phases(load):
        return (_Energy(0., port_aux, hull),
                _Energy(ballast + load * (full - ballast), sea_aux, hull),
                _Energy(0., port_aux, hull), _Energy(ballast, sea_aux, hull))
    low = [_phase_masses(p, main, engineering) for p in phases(0)]
    high = [_phase_masses(p, main, engineering) for p in phases(capacity / dwt)]
    return {f: tuple((a[f], (b[f] - a[f]) / capacity) for a, b in zip(low, high))
            for f in low[0]}


def summed(coefficients):
    """Combine the four voyage phases into affine fuel mass coefficients."""
    return {f: tuple(sum(phase[j] for phase in parts) for j in (0, 1))
            for f, parts in coefficients.items()}


def wtw_emissions(masses_t, lhv_MJ_kg, wtw_gCO2e_MJ):
    """Convert main, pilot and auxiliary fuel masses to tonnes CO2e."""
    return sum(mass * lhv_MJ_kg[f] * wtw_gCO2e_MJ[f] / 1000 for f, mass in masses_t.items())


def _carbon_components(masses, policy, capacity, engineering):
    """Return affine settlement and positive-part terms in MUSD."""
    a = b = 0.
    hinges = []
    if not policy["active"]:
        return (a, b), hinges
    lhv = engineering["lhv_MJ_kg"]
    gfi = engineering["wtw_gCO2e_MJ"]
    for threshold, rate, signed in [(policy["direct"], policy["tier1_USD_tCO2e"] / 1e6, True),
                                    (policy["base"], policy["tier2_increment_USD_tCO2e"] / 1e6, False)]:
        left, right = [sum((gfi[f] - threshold) * lhv[f] * v[j] / 1000
                           for f, v in masses.items()) for j in (0, 1)]
        left, right = rate * left, rate * right
        end = left + right * capacity
        if signed or min(left, end) >= -1e-12:
            a += left
            b += right
        elif max(left, end) > 1e-12:
            hinges.append((left, right))
    return (a, b), hinges


def prepare_voyage_inputs(parameters, engineering, market, forecasts):
    """Attach forecast-linked scenario prices and voyage cost coefficients.

    Fleet parameters use K (ship classes), I (routes), W (scenario leaves),
    E (charter terms), and KK (new, old retrofit pairs). Periods start at zero.
    Network inputs are route_ports[i], capacity[k] and route_cargo_ceiling[k,i]
    in tonnes, tank_tonnes[k,f], supply[port,f,t,w] in tonnes per period, and
    route_days_by_hull[i][hull] in days. Supply encodes port openings.

    Engineering inputs include vessel[hull], distance_nm[i], and
    carbon_policy[t] (active, direct/base GFI and two settlement rates).
    Market inputs include forecast_fuels[f] = series, fixed_fuel_prices[f],
    fuel_factors[t,w][f], base_freight[k,i] and freight_factors[t,w].
    Freight and fuel prices are in USD/t. The freight table supplies route
    prices independently of the forecast-derived fuel references.
    """
    d = dict(parameters)
    means = forecast_means(forecasts, decision_date=market["decision_date"],
                           horizon=market["horizon"])
    reference = dict(market["fixed_fuel_prices"])
    reference.update({fuel: means[series] for fuel, series in market["forecast_fuels"].items()})
    periods = range(d["n_periods"])
    worlds = d["W"]
    base_freight = market["base_freight"]
    d["freight_first"] = {(k, i, 0): base_freight[k, i] for k, i in product(d["K"], d["I"])}
    d["freight_second"] = {}
    d["prices"] = {}
    d["observed"] = {}
    for w in worlds:
        history = []
        for t in periods:
            factor = market["freight_factors"][t, w]
            if t:
                for k, i in product(d["K"], d["I"]):
                    d["freight_second"][k, i, t, w] = base_freight[k, i] * factor
            prices = {f: reference[f] * market["fuel_factors"][t, w].get(f, 1.)
                      for f in engineering["lhv_MJ_kg"]}
            d["prices"][t, w] = prices
            observation = tuple(round(price, 10) for price in prices.values()) + (factor,) + tuple(
                d["supply"][p, f, t, w] for p in d["ports"] for f in prices)
            history.append(observation)
            d["observed"][t, w] = tuple(history)

    d["leg_coefficients"] = {}
    d["voyage_affine_costs"] = {}
    d["carbon_hinges"] = {}
    for k, i in product(d["K"], d["I"]):
        hull, main = d["ship_hull"][k], d["ship_fuel"][k]
        profile = _voyage_profile(hull, engineering["distance_nm"][i],
                                  d["route_days_by_hull"][i][hull], engineering["vessel"][hull])
        capacity = d["capacity"][k]
        legs = _leg_coefficients(hull, profile, main, capacity, engineering)
        d["leg_coefficients"][k, i] = legs
        parts = summed(legs)
        for t in periods:
            (c0, c1), hinges = _carbon_components(parts, engineering["carbon_policy"][t],
                                                    capacity, engineering)
            if hinges:
                d["carbon_hinges"][k, i, t] = hinges
            for w in worlds:
                prices = d["prices"][t, w]
                a = sum(base * prices[fuel] / 1e6 for fuel, (base, _) in parts.items()) + c0
                b = sum(slope * prices[fuel] / 1e6 for fuel, (_, slope) in parts.items()) + c1
                d["voyage_affine_costs"][k, i, t, w] = a, b
    d["wtw_tCO2e_affine"] = {
        key: tuple(wtw_emissions({f: p[j] for f, p in summed(legs).items()},
                                 engineering["lhv_MJ_kg"], engineering["wtw_gCO2e_MJ"])
                   for j in (0, 1)) for key, legs in d["leg_coefficients"].items()
    }
    return d


def _availability_bounds(data, k, i, t, w):
    """Intersect the load domain with all cyclic tank-feasibility conditions."""
    ports = data["route_ports"][i]
    capacity = data["route_cargo_ceiling"].get((k, i), data["capacity"][k])
    for f, coeff in data["leg_coefficients"][k, i].items():
        opened = tuple(data["supply"][p, f, t, w] > 0 for p in ports)
        if not any(opened):
            return None
        groups = (coeff[:2], coeff[2:]) if all(opened) else (coeff,)
        for group in groups:
            base = sum(a for a, b in group)
            rate = sum(b for a, b in group)
            tank = data["tank_tonnes"][k, f]
            if base > tank + 1e-8:
                return None
            if rate > 0:
                capacity = min(capacity, max(0., (tank - base) / rate))
    return capacity if capacity > 1e-7 else None


def cyclic_inventory(outbound_mass, inbound_mass, origin_bunker, destination_bunker, tank_capacity):
    """Reconstruct start, arrival and end fuel inventories in tonnes."""
    start = max(0., outbound_mass - origin_bunker)
    arrival = start + origin_bunker - outbound_mass
    end = arrival + destination_bunker - inbound_mass
    if (min(start, arrival, end, origin_bunker, destination_bunker) < -1e-6
            or max(start + origin_bunker, arrival + destination_bunker) > tank_capacity + 1e-6
            or abs(end - start) > 1e-6):
        raise ValueError("The voyage violates cyclic fuel inventory constraints.")
    return start, arrival, end


def port_voyage_bound(d,k,i,t,w):
    """A cycle burns at least its ballast/port intercept across its endpoints."""
    ports=set(d['route_ports'][i])
    bound=math.inf
    for fuel,parts in d['leg_coefficients'][k,i].items():
        empty=sum(a for a,_ in parts)
        slope=sum(b for _,b in parts)
        if empty>0 and slope>=0:
            supply=sum(d['supply'][p,fuel,t,w] for p in ports)
            bound=min(bound,math.floor(supply/empty+1e-8))
    return bound


def scale_transport(m):
    """Express original continuous tonne variables in kt and scale mass rows."""
    m.scaling_factor=pyo.Suffix(direction=pyo.Suffix.LOCAL)
    f=m.scaling_factor
    for name in ('_v_q_first','_v_q_second','b_origin'):
        f[getattr(m,name)]=.001
    direct={'route_covers','bunker_balance','supply_limit'}
    for component in m.component_objects(pyo.Constraint,active=True):
        name=component.local_name
        if any(key in name for key in ('demand_', 'loading_', 'load_limit', 'cargo_limit')) or (
            'cargo_capacity' in name):
            f[component]=.001
        elif name in direct:
            for c in component.values():
                expr=generate_standard_repn(c.body)
                if name!='route_covers' or any(v.parent_component().local_name.startswith('_v_q_')
                                                for v in expr.linear_vars):
                    f[c]=.001
    pyo.TransformationFactory('core.scale_model').apply_to(m,rename=False)
    return m.component_scaling_factor_map


@lru_cache(maxsize=4096)
def nondominated_cover_positions(rows):
    """For nonnegative counts, coefficientwise stronger normalized rows imply weaker rows."""
    retained=[]
    for i,row in enumerate(rows):
        if any(j!=i and all(a<=b for a,b in zip(other,row)) and (other!=row or j<i)
               for j,other in enumerate(rows)):
            continue
        retained.append(i)
    return tuple(retained)


def compact_equalities(m,d):
    """Remove two explicitly implied row families before native presolve."""
    fixed_demand=redundant_actions=0
    for stage in ('first','second'):
        lower=getattr(m,f'{stage}_demand_lower')
        upper=getattr(m,f'{stage}_demand_upper')
        for key,lo in lower.items():
            hi=upper[key]
            value=pyo.value(lo.lower)
            if value==pyo.value(hi.upper):
                lo.set_value((value,lo.body))
                hi.deactivate()
                fixed_demand+=1
        action=getattr(m,f'{stage}_action_limit')
        balance=getattr(m,f'{stage}_owned_balance')
        for key,con in action.items():
            age,t=key[-2:] if stage=='first' else key[-3:-1]
            if key in balance and (t not in d['S'] or age not in d['RETROFIT_AGES']):
                # With no incoming retrofit, owned >=0 and its balance imply action <= pre + purchase.
                con.deactivate()
                redundant_actions+=1
    return dict(demand_row_pairs=fixed_demand,implied_action_rows=redundant_actions)

def flatten(index):
    out=[]
    for item in index:
        out.extend(item if isinstance(item,tuple) else (item,))
    return tuple(out)

def setup(data):
    refs={}
    nodes={}
    # Representative leaves index the shared history-node decisions.
    for t in data['T_ALL']:
        groups={}
        for w in data['W']:
            h=data['observed'][t,w]
            if t==0:
                h=('root',)
            groups.setdefault(h,w)
            refs[t,w]=groups[h]
        nodes[t]=list(groups.values())
    data['_node_ref']=refs
    data['_nodes']=nodes
    own={}
    pre={}
    for t in data['T_ALL']:
        for k in data['K']:
            pre[k,t]=({int(a) for (kk,a),v in data['owned_initial'].items() if kk==k and v} if t==0 else {a+1 for a in own[k,t-1] if a+1<=data['MAX_AGE']})
            if t in data['S']:
                pre[k,t].add(0)
        for k in data['K']:
            ages=set(pre[k,t])
            if t in data['S']:
                for new,old in data['KK']:
                    if new==k:
                        ages.update(a for a in pre[old,t] if a in data['RETROFIT_AGES'])
            own[k,t]={a for a in ages if a<data['MAX_AGE']}
    data['_pre_ages']=pre
    data['_owned_ages']=own
    data['_voyage_feasible']={}
    data['_voyage_cargo_limit'] = limits = {}
    for t, worlds in nodes.items():
        for w in worlds:
            for k, i in product(data['K'], data['I']):
                bounds = _availability_bounds(data, k, i, t, w)
                limits[k, i, t, w] = bounds
                data['_voyage_feasible'][k, i, t, w] = bounds is not None

def canonical(data,name,key):
    key=tuple(key)
    if name.endswith('_second'):
        key=key[:-1]+(data['_node_ref'][int(key[-2]),key[-1]],)
    return key

def permitted(data,name,key):
    second=name.endswith('_second')
    base=name.rsplit('_',1)[0]
    t=int(key[-2] if second else key[-1])
    w=key[-1] if second else data['FIRST_STAGE_SCENARIO']
    if base in ('owned','sell','scrap','retrofit'):
        a=int(key[-3] if second else key[-2])
        owner=key[1] if base=='retrofit' else key[0]
        pool=data['_owned_ages'][owner,t] if base=='owned' else data['_pre_ages'][owner,t]
        if a not in pool:
            return False
        if base=='owned' and a==data['MAX_AGE']:
            return False
        if base=='scrap' and a!=data['MAX_AGE']:
            return False
        if base=='sell' and (t not in data['S'] or a==data['MAX_AGE']):
            return False
        if base=='retrofit' and (t not in data['S'] or a not in data['RETROFIT_AGES']):
            return False
    if base=='purchase' and t not in data['S']:
        return False
    if base=='charter_in' and t+int(key[1])>data['n_periods']:
        return False
    if base in ('charter_in','charter_out') and t>=data['decision_periods']:
        return False
    if base=='charter_out' and int(key[1]) not in data['_pre_ages'][key[0],t]:
        return False
    if base in ('x','u','q') and not data['_voyage_feasible'][key[0],key[1],t,w]:
        return False
    return True

class SparseView:
    def __init__(self,var,data,name):
        self.var,self.data,self.name=var,data,name
    def __getitem__(self,key):
        key=canonical(self.data,self.name,key)
        return self.var[key] if key in self.var else 0
    def __iter__(self):
        return iter(self.var)
    def __len__(self):
        return len(self.var)
    def items(self):
        return self.var.items()
    def values(self):
        return self.var.values()
    def index_set(self):
        return self.var.index_set()

def sparse_var(model,name,*sets,domain,data):
    indices = []
    seen = set()
    for raw in product(*sets):
        key=canonical(data,name,flatten(raw))
        if key not in seen and permitted(data,name,key):
            indices.append(key)
            seen.add(key)
    dim=sum(s.dimen if isinstance(s.dimen,int) else 1 for s in sets)
    idx=pyo.Set(initialize=indices,dimen=dim,ordered=True)
    model.add_component('_idx_'+name,idx)
    base=name.rsplit('_',1)[0]
    second=name.endswith('_second')
    initial=sum(data['owned_initial'].values())
    stockmax=initial+len(data['S'])*data['max_total_purchase_per_period']
    if '_hull_age_caps' not in data:
        initial_hull=defaultdict(int)
        for (k,a),count in data['owned_initial'].items():
            initial_hull[data['ship_hull'][k],a]+=count
        assert all(data['ship_hull'][a]==data['ship_hull'][b] for a,b in data['KK'])
        age_caps={}
        fleet_caps={}
        for t in data['T_ALL']:
            for h in set(data['ship_hull'].values()):
                candidates=[k for k in data['K'] if data['ship_hull'][k]==h]
                deliveries=min(data['max_total_purchase_per_period'],sum(data['max_purchase'][k] for k in candidates))
                for a in data['A']:
                    age_caps[h,a,t]=initial_hull[h,a-t]+(deliveries if t-a in data['S'] else 0)
                fleet_caps[h,t]=sum(age_caps[h,a,t] for a in data['A'] if a<data['MAX_AGE'])
        data['_hull_age_caps']=age_caps
        data['_hull_fleet_caps']=fleet_caps
    def bounds(m,*key):
        t=int(key[-2] if second else key[-1])
        k=key[0]
        if base=='purchase':
            ub=data['max_purchase'][k]
        elif base=='sell':
            ub=data['max_sell'][k]
        elif base=='charter_in':
            ub=data['max_charter_in'][k]
        elif base=='charter_out':
            ub=data['max_charter_out'][k]
        elif base=='q':
            i=key[1]
            w=key[-1] if second else data['FIRST_STAGE_SCENARIO']
            ub=data.get('demand_upper_second',data['demand_second'])[i,t,w] if second else data['demand_first'][i,t]
        elif base in ('x','u'):
            active=max(1,sum(1 for tau in data['T_ALL'] if tau<=t and any(t<tau+e for e in data['E'])))
            ub=stockmax+active*data['max_charter_in'][k]
            if base=='x':
                ub*=data['max_voyages_per_ship'][k,key[1]]
        else:
            ub=stockmax
        h=data['ship_hull'][k]
        if base in ('owned','sell','scrap','retrofit'):
            age=int(key[-3] if second else key[-2])
            ub=min(ub,data['_hull_age_caps'][h,age,t])
        elif base=='charter_out':
            ub=min(ub,data['_hull_age_caps'][h,int(key[1]),t])
        elif base in ('x','u'):
            active=sum(1 for tau in data['T_ALL'] if tau<=t<tau+max(data['E']) and
                       tau<data['decision_periods'])
            overall=min(stockmax,data['_hull_fleet_caps'][h,t])+active*data['max_charter_in'][k]
            if base=='x':
                overall*=data['max_voyages_per_ship'][k,key[1]]
            ub=min(ub,overall)
        if base=='x':
            w=key[-1] if second else data['FIRST_STAGE_SCENARIO']
            ub=min(ub,port_voyage_bound(data,k,key[1],t,w))
        return 0,ub
    # Owned stock is determined by integer actions and preceding integer stock;
    # stock remains integer by induction from the balance equations.
    if base=='owned':
        domain=pyo.NonNegativeReals
    var=pyo.Var(idx,domain=domain,bounds=bounds)
    model.add_component('_v_'+name,var)
    return SparseView(var,data,name)

def sparse_constraint(model,name,*sets,rule,data):
    indices=[]
    second=name.startswith('second_')
    age_rule=any(x in name for x in ['owned_balance','action_limit','sell_only_s','retrofit_only_s','scrap_age'])
    for raw in product(*sets):
        key=flatten(raw)
        t=int(key[-2] if second else key[-1])
        if second and data['_node_ref'][t,key[-1]]!=key[-1]:
            continue
        if age_rule:
            a=int(key[-3] if second else key[-2])
            owner=key[1] if 'retrofit' in name else key[0]
            pool=data['_pre_ages'][owner,t]|data['_owned_ages'][owner,t]
            if a not in pool:
                continue
        indices.append(key)
    dim=sum(s.dimen if isinstance(s.dimen,int) else 1 for s in sets)
    idx=pyo.Set(initialize=indices,dimen=dim,ordered=True)
    model.add_component('_cidx_'+name,idx)
    def safe_rule(m,*key):
        expr=rule(m,*key)
        if expr is True:
            return pyo.Constraint.Skip
        if expr is False:
            return pyo.Constraint.Infeasible
        return expr
    return pyo.Constraint(idx,rule=safe_rule)

def _build_fleet_core(data):
    model = pyo.ConcreteModel(name="UP5_Green_Bulk_Fleet_Renewal")

    model.K = pyo.Set(initialize=data["K"], ordered=True)
    model.I = pyo.Set(initialize=data["I"], ordered=True)
    model.A = pyo.Set(initialize=data["A"], ordered=True)
    model.E = pyo.Set(initialize=data["E"], ordered=True)
    model.W = pyo.Set(initialize=data["W"], ordered=True)
    model.T_FIRST = pyo.Set(initialize=data["T_FIRST"], ordered=True)
    model.T_SECOND = pyo.Set(initialize=data["T_SECOND"], ordered=True)
    model.KK = pyo.Set(dimen=2, initialize=data["KK"], ordered=True)

    S_SET = set(data["S"])
    max_t = int(data["MAX_T"])
    max_age = int(data["MAX_AGE"])
    first_t = int(data["T_FIRST"][0])
    first_second_t = int(data["T_SECOND"][0])

    # Restrict charter-out indices to reachable ship ages.
    initial_ages = {int(a) for (_, a), q in data["owned_initial"].items() if q > 0}
    reachable_ages = {}
    for t in data["T_ALL"]:
        ages = {a + int(t) for a in initial_ages if a + int(t) <= max_age}
        ages.update(int(t) - s for s in S_SET if s <= int(t))
        reachable_ages[int(t)] = sorted(a for a in ages if 0 <= a <= max_age)

    out_first_index = []
    for k in data["K"]:
        for t in data["T_FIRST"]:
            for a in reachable_ages[int(t)]:
                for e in data["E"]:
                    if int(t) + int(e) - 1 <= max_t and int(a) + int(e) <= max_age:
                        out_first_index.append((k, int(a), int(e), int(t)))

    out_second_base = []
    for k in data["K"]:
        for t in data["T_SECOND"]:
            if t >= data["decision_periods"]:
                continue
            for a in reachable_ages[int(t)]:
                for e in data["E"]:
                    if int(t) + int(e) - 1 <= max_t and int(a) + int(e) <= max_age:
                        out_second_base.append((k, int(a), int(e), int(t)))

    out_second_index = [base + (w,) for base in out_second_base for w in data["W"]]
    model.OUT_FIRST_INDEX = pyo.Set(dimen=4, initialize=out_first_index, ordered=True)
    model.OUT_SECOND_INDEX = pyo.Set(dimen=5, initialize=out_second_index, ordered=True)

    # Index active and returning charter-out contracts by period.
    first_return = defaultdict(list)
    first_active = defaultdict(list)
    for k, a0, e, tau in out_first_index:
        first_return[(k, a0 + e, tau + e)].append((k, a0, e, tau))
        for t in range(tau, tau + e):
            first_active[t].append((k, a0, e, tau))

    second_return_base = defaultdict(list)
    second_active_base = defaultdict(list)
    for k, a0, e, tau in out_second_base:
        second_return_base[(k, a0 + e, tau + e)].append((k, a0, e, tau))
        for t in range(tau, tau + e):
            second_active_base[t].append((k, a0, e, tau))

    first_new_out = defaultdict(list)
    for idx in out_first_index:
        k, a, e, t = idx
        first_new_out[(k, a, t)].append(idx)

    second_new_out_base = defaultdict(list)
    for idx in out_second_base:
        k, a, e, t = idx
        second_new_out_base[(k, a, t)].append(idx)

    # Decision variables
    model.x_first = sparse_var(model, 'x_first', model.K, model.I, model.T_FIRST, domain=pyo.NonNegativeIntegers, data=data)
    model.x_second = sparse_var(model, 'x_second', model.K, model.I, model.T_SECOND, model.W, domain=pyo.NonNegativeIntegers, data=data)

    model.u_first = sparse_var(model, 'u_first', model.K, model.I, model.T_FIRST, domain=pyo.NonNegativeIntegers, data=data)
    model.u_second = sparse_var(model, 'u_second', model.K, model.I, model.T_SECOND, model.W, domain=pyo.NonNegativeIntegers, data=data)

    # Actual cargo is continuous; ship counts and voyages remain integer.
    model.q_first = sparse_var(model, 'q_first', model.K, model.I, model.T_FIRST, domain=pyo.NonNegativeReals, data=data)
    model.q_second = sparse_var(model, 'q_second', model.K, model.I, model.T_SECOND, model.W, domain=pyo.NonNegativeReals, data=data)
    model.first_cargo_capacity = sparse_constraint(model, 'first_cargo_capacity', model.K, model.I, model.T_FIRST, rule=lambda m,k,i,t: m.q_first[k,i,t] <= data["capacity"][k]*m.x_first[k,i,t], data=data)
    model.second_cargo_capacity = sparse_constraint(model, 'second_cargo_capacity', model.K, model.I, model.T_SECOND, model.W, rule=lambda m,k,i,t,w: m.q_second[k,i,t,w] <= data["capacity"][k]*m.x_second[k,i,t,w], data=data)
    # Available owned ships after renewal and new charter-out contracts.
    model.owned_first = sparse_var(model, 'owned_first', model.K, model.A, model.T_FIRST, domain=pyo.NonNegativeIntegers, data=data)
    model.owned_second = sparse_var(model, 'owned_second', model.K, model.A, model.T_SECOND, model.W, domain=pyo.NonNegativeIntegers, data=data)

    model.purchase_first = sparse_var(model, 'purchase_first', model.K, model.T_FIRST, domain=pyo.NonNegativeIntegers, data=data)
    model.purchase_second = sparse_var(model, 'purchase_second', model.K, model.T_SECOND, model.W, domain=pyo.NonNegativeIntegers, data=data)

    model.sell_first = sparse_var(model, 'sell_first', model.K, model.A, model.T_FIRST, domain=pyo.NonNegativeIntegers, data=data)
    model.sell_second = sparse_var(model, 'sell_second', model.K, model.A, model.T_SECOND, model.W, domain=pyo.NonNegativeIntegers, data=data)

    model.scrap_first = sparse_var(model, 'scrap_first', model.K, model.A, model.T_FIRST, domain=pyo.NonNegativeIntegers, data=data)
    model.scrap_second = sparse_var(model, 'scrap_second', model.K, model.A, model.T_SECOND, model.W, domain=pyo.NonNegativeIntegers, data=data)

    model.retrofit_first = sparse_var(model, 'retrofit_first', model.KK, model.A, model.T_FIRST, domain=pyo.NonNegativeIntegers, data=data)
    model.retrofit_second = sparse_var(model, 'retrofit_second', model.KK, model.A, model.T_SECOND, model.W, domain=pyo.NonNegativeIntegers, data=data)

    model.charter_in_first = sparse_var(model, 'charter_in_first', model.K, model.E, model.T_FIRST, domain=pyo.NonNegativeIntegers, data=data)
    model.charter_in_second = sparse_var(model, 'charter_in_second', model.K, model.E, model.T_SECOND, model.W, domain=pyo.NonNegativeIntegers, data=data)

    model.charter_out_first = sparse_var(model, 'charter_out_first', model.OUT_FIRST_INDEX, domain=pyo.NonNegativeIntegers, data=data)
    model.charter_out_second = sparse_var(model, 'charter_out_second', model.OUT_SECOND_INDEX, domain=pyo.NonNegativeIntegers, data=data)

    # Stock and charter accounting
    def retrofit_out_first(m, k, a, t):
        return sum(
            m.retrofit_first[new_k, old_k, a, t]
            for new_k, old_k in m.KK if old_k == k
        )

    def retrofit_in_first(m, k, a, t):
        return sum(
            m.retrofit_first[new_k, old_k, a, t]
            for new_k, old_k in m.KK if new_k == k
        )

    def retrofit_out_second(m, k, a, t, w):
        return sum(
            m.retrofit_second[new_k, old_k, a, t, w]
            for new_k, old_k in m.KK if old_k == k
        )

    def retrofit_in_second(m, k, a, t, w):
        return sum(
            m.retrofit_second[new_k, old_k, a, t, w]
            for new_k, old_k in m.KK if new_k == k
        )

    def new_out_first(m, k, a, t):
        return sum(m.charter_out_first[idx] for idx in first_new_out.get((k, int(a), int(t)), []))

    def new_out_second(m, k, a, t, w):
        return sum(
            m.charter_out_second[idx + (w,)]
            for idx in second_new_out_base.get((k, int(a), int(t)), [])
        )

    def returned_out_first_contracts(m, k, a, t):
        return sum(m.charter_out_first[idx] for idx in first_return.get((k, int(a), int(t)), []))

    def returned_out_second_contracts(m, k, a, t, w):
        return sum(
            m.charter_out_second[idx + (w,)]
            for idx in second_return_base.get((k, int(a), int(t)), [])
        )

    def active_charter_in_first(m, k, t):
        return sum(
            m.charter_in_first[k, e, tau]
            for e in m.E for tau in m.T_FIRST
            if int(tau) <= int(t) <= int(tau) + int(e) - 1
        )

    def active_charter_in_second(m, k, t, w):
        return (
            sum(
                m.charter_in_first[k, e, tau]
                for e in m.E for tau in m.T_FIRST
                if int(tau) <= int(t) <= int(tau) + int(e) - 1
            )
            + sum(
                m.charter_in_second[k, e, tau, w]
                for e in m.E for tau in m.T_SECOND
                if int(tau) <= int(t) <= int(tau) + int(e) - 1
            )
        )

    def active_charter_out_first(m, k, t):
        return sum(
            m.charter_out_first[idx]
            for idx in first_active.get(int(t), []) if idx[0] == k
        )

    def active_charter_out_second(m, k, t, w):
        first_part = sum(
            m.charter_out_first[idx]
            for idx in first_active.get(int(t), []) if idx[0] == k
        )
        second_part = sum(
            m.charter_out_second[idx + (w,)]
            for idx in second_active_base.get(int(t), []) if idx[0] == k
        )
        return first_part + second_part

    def pre_stock_second(m, k, a, t, w):
        """Owned stock before renewal, including returning chartered-out ships."""
        ai = int(a)
        ti = int(t)
        if ai == 0:
            previous = 0
        elif ti == first_second_t:
            previous = m.owned_first[k, ai - 1, first_t]
        else:
            previous = m.owned_second[k, ai - 1, ti - 1, w]

        returns = returned_out_first_contracts(m, k, ai, ti)
        returns += returned_out_second_contracts(m, k, ai, ti, w)
        return previous + returns

    # Ship-age balance, renewal and contract returns.
    def first_owned_balance_rule(m, k, a, t):
        initial = data["owned_initial"].get((k, int(a)), 0)
        purchase = m.purchase_first[k, t] if int(a) == 0 else 0
        return m.owned_first[k, a, t] == (
            initial
            + purchase
            + retrofit_in_first(m, k, a, t)
            - m.sell_first[k, a, t]
            - m.scrap_first[k, a, t]
            - retrofit_out_first(m, k, a, t)
            - new_out_first(m, k, a, t)
        )

    model.first_owned_balance = sparse_constraint(model, 'first_owned_balance', model.K, model.A, model.T_FIRST, rule=first_owned_balance_rule, data=data)

    def second_owned_balance_rule(m, k, a, t, w):
        purchase = m.purchase_second[k, t, w] if int(a) == 0 else 0
        return m.owned_second[k, a, t, w] == (
            pre_stock_second(m, k, a, t, w)
            + purchase
            + retrofit_in_second(m, k, a, t, w)
            - m.sell_second[k, a, t, w]
            - m.scrap_second[k, a, t, w]
            - retrofit_out_second(m, k, a, t, w)
            - new_out_second(m, k, a, t, w)
        )

    model.second_owned_balance = sparse_constraint(model, 'second_owned_balance', model.K, model.A, model.T_SECOND, model.W, rule=second_owned_balance_rule, data=data)

    def first_action_limit_rule(m, k, a, t):
        initial = data["owned_initial"].get((k, int(a)), 0)
        purchase = m.purchase_first[k, t] if int(a) == 0 else 0
        return (
            m.sell_first[k, a, t]
            + m.scrap_first[k, a, t]
            + retrofit_out_first(m, k, a, t)
            + new_out_first(m, k, a, t)
            <= initial + purchase
        )

    model.first_action_limit = sparse_constraint(model, 'first_action_limit', model.K, model.A, model.T_FIRST, rule=first_action_limit_rule, data=data)

    def second_action_limit_rule(m, k, a, t, w):
        purchase = m.purchase_second[k, t, w] if int(a) == 0 else 0
        return (
            m.sell_second[k, a, t, w]
            + m.scrap_second[k, a, t, w]
            + retrofit_out_second(m, k, a, t, w)
            + new_out_second(m, k, a, t, w)
            <= pre_stock_second(m, k, a, t, w) + purchase
        )

    model.second_action_limit = sparse_constraint(model, 'second_action_limit', model.K, model.A, model.T_SECOND, model.W, rule=second_action_limit_rule, data=data)

    # Admissible renewal periods, charter terms and retirement ages.
    def first_purchase_only_s_rule(m, k, t):
        return pyo.Constraint.Skip if int(t) in S_SET else m.purchase_first[k, t] == 0

    def second_purchase_only_s_rule(m, k, t, w):
        return pyo.Constraint.Skip if int(t) in S_SET else m.purchase_second[k, t, w] == 0

    model.first_purchase_only_s = sparse_constraint(model, 'first_purchase_only_s', model.K, model.T_FIRST, rule=first_purchase_only_s_rule, data=data)
    model.second_purchase_only_s = sparse_constraint(model, 'second_purchase_only_s', model.K, model.T_SECOND, model.W, rule=second_purchase_only_s_rule, data=data)

    last_update = max(S_SET, default=-1)

    def first_sell_only_s_rule(m, k, a, t):
        return pyo.Constraint.Skip if int(t) in S_SET else m.sell_first[k, a, t] == 0

    def second_sell_only_s_rule(m, k, a, t, w):
        return pyo.Constraint.Skip if int(t) in S_SET else m.sell_second[k, a, t, w] == 0

    model.first_sell_only_s = sparse_constraint(model, 'first_sell_only_s', model.K, model.A, model.T_FIRST, rule=first_sell_only_s_rule, data=data)
    model.second_sell_only_s = sparse_constraint(model, 'second_sell_only_s', model.K, model.A, model.T_SECOND, model.W, rule=second_sell_only_s_rule, data=data)

    def first_retrofit_only_s_rule(m, new_k, old_k, a, t):
        allowed = int(t) in S_SET and int(a) in data["RETROFIT_AGES"]
        return pyo.Constraint.Skip if allowed else m.retrofit_first[new_k, old_k, a, t] == 0

    def second_retrofit_only_s_rule(m, new_k, old_k, a, t, w):
        allowed = int(t) in S_SET and int(a) in data["RETROFIT_AGES"]
        return pyo.Constraint.Skip if allowed else m.retrofit_second[new_k, old_k, a, t, w] == 0

    model.first_retrofit_only_s = sparse_constraint(model, 'first_retrofit_only_s', model.KK, model.A, model.T_FIRST, rule=first_retrofit_only_s_rule, data=data)
    model.second_retrofit_only_s = sparse_constraint(model, 'second_retrofit_only_s', model.KK, model.A, model.T_SECOND, model.W, rule=second_retrofit_only_s_rule, data=data)

    def first_charter_in_horizon_rule(m, k, e, t):
        return pyo.Constraint.Skip if int(t) + int(e) - 1 <= max_t else m.charter_in_first[k, e, t] == 0

    def second_charter_in_horizon_rule(m, k, e, t, w):
        return pyo.Constraint.Skip if int(t) + int(e) - 1 <= max_t else m.charter_in_second[k, e, t, w] == 0

    model.first_charter_in_horizon = sparse_constraint(model, 'first_charter_in_horizon', model.K, model.E, model.T_FIRST, rule=first_charter_in_horizon_rule, data=data)
    model.second_charter_in_horizon = sparse_constraint(model, 'second_charter_in_horizon', model.K, model.E, model.T_SECOND, model.W, rule=second_charter_in_horizon_rule, data=data)

    def first_scrap_age_rule(m, k, a, t):
        return pyo.Constraint.Skip if int(a) == max_age else m.scrap_first[k, a, t] == 0

    def second_scrap_age_rule(m, k, a, t, w):
        return pyo.Constraint.Skip if int(a) == max_age else m.scrap_second[k, a, t, w] == 0

    model.first_scrap_age = sparse_constraint(model, 'first_scrap_age', model.K, model.A, model.T_FIRST, rule=first_scrap_age_rule, data=data)
    model.second_scrap_age = sparse_constraint(model, 'second_scrap_age', model.K, model.A, model.T_SECOND, model.W, rule=second_scrap_age_rule, data=data)

    def first_max_age_sell_rule(m, k, t):
        return m.sell_first[k, max_age, t] == 0

    def second_max_age_sell_rule(m, k, t, w):
        return m.sell_second[k, max_age, t, w] == 0

    model.first_max_age_sell = sparse_constraint(model, 'first_max_age_sell', model.K, model.T_FIRST, rule=first_max_age_sell_rule, data=data)
    model.second_max_age_sell = sparse_constraint(model, 'second_max_age_sell', model.K, model.T_SECOND, model.W, rule=second_max_age_sell_rule, data=data)

    def first_max_age_owned_rule(m, k, t):
        return m.owned_first[k, max_age, t] == 0

    def second_max_age_owned_rule(m, k, t, w):
        return m.owned_second[k, max_age, t, w] == 0

    model.first_max_age_owned = sparse_constraint(model, 'first_max_age_owned', model.K, model.T_FIRST, rule=first_max_age_owned_rule, data=data)
    model.second_max_age_owned = sparse_constraint(model, 'second_max_age_owned', model.K, model.T_SECOND, model.W, rule=second_max_age_owned_rule, data=data)

    # Deployment, voyage counts and route demand
    def first_deployment_rule(m, k, t):
        available = sum(m.owned_first[k, a, t] for a in m.A) + active_charter_in_first(m, k, t)
        return sum(m.u_first[k, i, t] for i in m.I) <= available

    def second_deployment_rule(m, k, t, w):
        available = sum(m.owned_second[k, a, t, w] for a in m.A) + active_charter_in_second(m, k, t, w)
        return sum(m.u_second[k, i, t, w] for i in m.I) <= available

    model.first_deployment = sparse_constraint(model, 'first_deployment', model.K, model.T_FIRST, rule=first_deployment_rule, data=data)
    model.second_deployment = sparse_constraint(model, 'second_deployment', model.K, model.T_SECOND, model.W, rule=second_deployment_rule, data=data)

    def first_voyage_rule(m, k, i, t):
        return m.x_first[k, i, t] <= data["max_voyages_per_ship"][(k, i)] * m.u_first[k, i, t]

    def second_voyage_rule(m, k, i, t, w):
        return m.x_second[k, i, t, w] <= data["max_voyages_per_ship"][(k, i)] * m.u_second[k, i, t, w]

    model.first_voyage = sparse_constraint(model, 'first_voyage', model.K, model.I, model.T_FIRST, rule=first_voyage_rule, data=data)
    model.second_voyage = sparse_constraint(model, 'second_voyage', model.K, model.I, model.T_SECOND, model.W, rule=second_voyage_rule, data=data)

    def first_demand_lower_rule(m, i, t):
        return sum(m.q_first[k, i, t] for k in m.K) >= data["demand_first"][(i, t)]

    def first_demand_upper_rule(m, i, t):
        return sum(m.q_first[k, i, t] for k in m.K) <= data.get("demand_upper_first", data["demand_first"])[(i,t)]

    def second_demand_lower_rule(m, i, t, w):
        return sum(m.q_second[k, i, t, w] for k in m.K) >= data["demand_second"][(i, t, w)]

    def second_demand_upper_rule(m, i, t, w):
        return sum(m.q_second[k, i, t, w] for k in m.K) <= data.get("demand_upper_second", data["demand_second"])[(i,t,w)]

    model.first_demand_lower = sparse_constraint(model, 'first_demand_lower', model.I, model.T_FIRST, rule=first_demand_lower_rule, data=data)
    model.first_demand_upper = sparse_constraint(model, 'first_demand_upper', model.I, model.T_FIRST, rule=first_demand_upper_rule, data=data)
    model.second_demand_lower = sparse_constraint(model, 'second_demand_lower', model.I, model.T_SECOND, model.W, rule=second_demand_lower_rule, data=data)
    model.second_demand_upper = sparse_constraint(model, 'second_demand_upper', model.I, model.T_SECOND, model.W, rule=second_demand_upper_rule, data=data)

    # Renewal and chartering quantity limits.
    def first_purchase_limit_rule(m, k, t):
        return m.purchase_first[k, t] <= data["max_purchase"][k]

    def second_purchase_limit_rule(m, k, t, w):
        return m.purchase_second[k, t, w] <= data["max_purchase"][k]

    def first_total_purchase_limit_rule(m, t):
        return sum(m.purchase_first[k, t] for k in m.K) <= data["max_total_purchase_per_period"]

    def second_total_purchase_limit_rule(m, t, w):
        return sum(m.purchase_second[k, t, w] for k in m.K) <= data["max_total_purchase_per_period"]

    model.first_purchase_limit = sparse_constraint(model, 'first_purchase_limit', model.K, model.T_FIRST, rule=first_purchase_limit_rule, data=data)
    model.second_purchase_limit = sparse_constraint(model, 'second_purchase_limit', model.K, model.T_SECOND, model.W, rule=second_purchase_limit_rule, data=data)
    model.first_total_purchase_limit = sparse_constraint(model, 'first_total_purchase_limit', model.T_FIRST, rule=first_total_purchase_limit_rule, data=data)
    model.second_total_purchase_limit = sparse_constraint(model, 'second_total_purchase_limit', model.T_SECOND, model.W, rule=second_total_purchase_limit_rule, data=data)

    def first_sell_limit_rule(m, k, t):
        return sum(m.sell_first[k, a, t] for a in m.A) <= data["max_sell"][k]

    def second_sell_limit_rule(m, k, t, w):
        return sum(m.sell_second[k, a, t, w] for a in m.A) <= data["max_sell"][k]

    def first_total_sell_limit_rule(m, t):
        return sum(m.sell_first[k, a, t] for k in m.K for a in m.A) <= data["max_total_sell_per_period"]

    def second_total_sell_limit_rule(m, t, w):
        return sum(m.sell_second[k, a, t, w] for k in m.K for a in m.A) <= data["max_total_sell_per_period"]

    model.first_sell_limit = sparse_constraint(model, 'first_sell_limit', model.K, model.T_FIRST, rule=first_sell_limit_rule, data=data)
    model.second_sell_limit = sparse_constraint(model, 'second_sell_limit', model.K, model.T_SECOND, model.W, rule=second_sell_limit_rule, data=data)
    model.first_total_sell_limit = sparse_constraint(model, 'first_total_sell_limit', model.T_FIRST, rule=first_total_sell_limit_rule, data=data)
    model.second_total_sell_limit = sparse_constraint(model, 'second_total_sell_limit', model.T_SECOND, model.W, rule=second_total_sell_limit_rule, data=data)

    def first_charter_in_limit_rule(m, k, t):
        return sum(m.charter_in_first[k, e, t] for e in m.E) <= data["max_charter_in"][k]

    def second_charter_in_limit_rule(m, k, t, w):
        return sum(m.charter_in_second[k, e, t, w] for e in m.E) <= data["max_charter_in"][k]

    def first_total_charter_in_limit_rule(m, t):
        return sum(m.charter_in_first[k, e, t] for k in m.K for e in m.E) <= data["max_total_charter_in_per_period"]

    def second_total_charter_in_limit_rule(m, t, w):
        return sum(m.charter_in_second[k, e, t, w] for k in m.K for e in m.E) <= data["max_total_charter_in_per_period"]

    model.first_charter_in_limit = sparse_constraint(model, 'first_charter_in_limit', model.K, model.T_FIRST, rule=first_charter_in_limit_rule, data=data)
    model.second_charter_in_limit = sparse_constraint(model, 'second_charter_in_limit', model.K, model.T_SECOND, model.W, rule=second_charter_in_limit_rule, data=data)
    model.first_total_charter_in_limit = sparse_constraint(model, 'first_total_charter_in_limit', model.T_FIRST, rule=first_total_charter_in_limit_rule, data=data)
    model.second_total_charter_in_limit = sparse_constraint(model, 'second_total_charter_in_limit', model.T_SECOND, model.W, rule=second_total_charter_in_limit_rule, data=data)

    def first_charter_out_type_limit_rule(m, k, t):
        return sum(
            m.charter_out_first[idx]
            for idx in out_first_index if idx[0] == k and idx[3] == int(t)
        ) <= data["max_charter_out"][k]

    def second_charter_out_type_limit_rule(m, k, t, w):
        return sum(
            m.charter_out_second[idx + (w,)]
            for idx in out_second_base if idx[0] == k and idx[3] == int(t)
        ) <= data["max_charter_out"][k]

    def first_total_new_charter_out_rule(m, t):
        return sum(
            m.charter_out_first[idx]
            for idx in out_first_index if idx[3] == int(t)
        ) <= data["max_new_charter_out_per_period"]

    def second_total_new_charter_out_rule(m, t, w):
        return sum(
            m.charter_out_second[idx + (w,)]
            for idx in out_second_base if idx[3] == int(t)
        ) <= data["max_new_charter_out_per_period"]

    model.first_charter_out_type_limit = sparse_constraint(model, 'first_charter_out_type_limit', model.K, model.T_FIRST, rule=first_charter_out_type_limit_rule, data=data)
    model.second_charter_out_type_limit = sparse_constraint(model, 'second_charter_out_type_limit', model.K, model.T_SECOND, model.W, rule=second_charter_out_type_limit_rule, data=data)
    model.first_total_new_charter_out_limit = sparse_constraint(model, 'first_total_new_charter_out_limit', model.T_FIRST, rule=first_total_new_charter_out_rule, data=data)
    model.second_total_new_charter_out_limit = sparse_constraint(model, 'second_total_new_charter_out_limit', model.T_SECOND, model.W, rule=second_total_new_charter_out_rule, data=data)

    def first_active_charter_out_total_rule(m, t):
        return sum(active_charter_out_first(m, k, t) for k in m.K) <= data["max_active_charter_out_total"]

    def second_active_charter_out_total_rule(m, t, w):
        return sum(active_charter_out_second(m, k, t, w) for k in m.K) <= data["max_active_charter_out_total"]

    model.first_active_charter_out_total_limit = sparse_constraint(model, 'first_active_charter_out_total_limit', model.T_FIRST, rule=first_active_charter_out_total_rule, data=data)
    model.second_active_charter_out_total_limit = sparse_constraint(model, 'second_active_charter_out_total_limit', model.T_SECOND, model.W, rule=second_active_charter_out_total_rule, data=data)

    # Discounted expected cash flows before voyage costs and terminal value
    def objective_rule(m):
        total_profit = 0.0
        base_w = data["FIRST_STAGE_SCENARIO"]

        for t in m.T_FIRST:
            discount_factor = data["discount_factor"][int(t)]
            freight_revenue = sum(
                data["freight_first"][k, i, t]
                * m.q_first[k, i, t]
                * data["freight_unit_factor"]
                for k in m.K for i in m.I
            )
            operating_cost = sum(
                _operating_cost(data, k, t, base_w) * m.u_first[k, i, t]
                for k in m.K for i in m.I
            )
            purchase_cost = sum(data["purchase_cost"][k] * m.purchase_first[k, t] for k in m.K)
            sell_revenue = sum(data["sell_price"][(k, a)] * m.sell_first[k, a, t] for k in m.K for a in m.A)
            scrap_revenue = sum(data["scrap_price"][k] * m.scrap_first[k, a, t] for k in m.K for a in m.A)
            retrofit_cost = sum(
                data["retrofit_cost"][new_k, old_k]
                * m.retrofit_first[new_k, old_k, a, t]
                for new_k, old_k in m.KK for a in m.A
            )
            charter_in_cost = sum(
                data["charter_in_cost"][(k, e)] * m.charter_in_first[k, e, t]
                for k in m.K for e in m.E
            )
            charter_out_revenue = sum(
                data["charter_out_revenue"][(k, e)] * m.charter_out_first[k, a, e, tau]
                for k, a, e, tau in m.OUT_FIRST_INDEX if int(tau) == int(t)
            )
            total_profit += discount_factor * (
                freight_revenue + sell_revenue + scrap_revenue + charter_out_revenue
                - operating_cost - purchase_cost
                - retrofit_cost - charter_in_cost
            )

        for w in m.W:
            probability = data["scenario_probability"][w]
            for t in m.T_SECOND:
                weight = probability * data["discount_factor"][int(t)]
                freight_revenue = sum(
                    data["freight_second"][k, i, t, w]
                    * m.q_second[k, i, t, w]
                    * data["freight_unit_factor"]
                    for k in m.K for i in m.I
                )
                operating_cost = sum(
                    _operating_cost(data, k, t, w) * m.u_second[k, i, t, w]
                    for k in m.K for i in m.I
                )
                purchase_cost = sum(data["purchase_cost"][k] * m.purchase_second[k, t, w] for k in m.K)
                sell_revenue = sum(data["sell_price"][(k, a)] * m.sell_second[k, a, t, w] for k in m.K for a in m.A)
                scrap_revenue = sum(data["scrap_price"][k] * m.scrap_second[k, a, t, w] for k in m.K for a in m.A)
                retrofit_cost = sum(
                    data["retrofit_cost"][new_k, old_k]
                    * m.retrofit_second[new_k, old_k, a, t, w]
                    for new_k, old_k in m.KK for a in m.A
                )
                charter_in_cost = sum(
                    data["charter_in_cost"][(k, e)] * m.charter_in_second[k, e, t, w]
                    for k in m.K for e in m.E
                )
                charter_out_revenue = sum(
                    data["charter_out_revenue"][(k, e)] * m.charter_out_second[k, a, e, tau, w]
                    for k, a, e, tau in out_second_base if int(tau) == int(t)
                )
                total_profit += weight * (
                    freight_revenue + sell_revenue + scrap_revenue + charter_out_revenue
                    - operating_cost - purchase_cost
                    - retrofit_cost - charter_in_cost
                )

        return total_profit

    model.objective = pyo.Objective(rule=objective_rule, sense=pyo.maximize)

    model._up5_out_first_index = out_first_index
    model._up5_out_second_base = out_second_base

    return model

def _add_leg_bunkering(m,d):
    """Project chronology exactly for the common-load closed-cycle allocation."""
    choices=[(k,i,t,w) for t in d['T_ALL']
             for w in d['_nodes'][t]
             for k in d['K'] for i in d['I'] if d['_voyage_feasible'][k,i,t,w]]
    dual=[(k,i,f,t,w) for k,i,t,w in choices for f in d['leg_coefficients'][k,i]
          if all(d['supply'][p,f,t,w]>0 for p in d['route_ports'][i])]
    m.b_origin=pyo.Var(dual,domain=pyo.NonNegativeReals,
                       bounds=lambda _m,k,i,f,t,w:(0,min(d['supply'][d['route_ports'][i][0],f,t,w],
                           d['tank_tonnes'][k,f]*(m.x_first[k,i,t].ub if not t else m.x_second[k,i,t,w].ub))))
    m.bunker_balance=pyo.ConstraintList()
    m.supply_limit=pyo.ConstraintList()
    hinge_keys=[(j,k,i,t,w) for k,i,t,w in choices for j,_ in enumerate(d.get('carbon_hinges',{}).get((k,i,t),()))]
    m.carbon_epigraph=pyo.Var(hinge_keys,domain=pyo.NonNegativeReals)
    m.carbon_hinges=pyo.ConstraintList()
    port_use=defaultdict(list)
    bunkers={}
    voyage_cost=0.
    weights={(t,w):sum(d['scenario_probability'][leaf] for leaf in d['W']
                      if d['_node_ref'][t,leaf]==w)
             for t in d['T_ALL'] for w in d['_nodes'][t]}
    for k,i,t,w in choices:
        x=m.x_first[k,i,t] if t==0 else m.x_second[k,i,t,w]
        q=m.q_first[k,i,t] if t==0 else m.q_second[k,i,t,w]
        load_limit=d['_voyage_cargo_limit'][k,i,t,w]
        if load_limit<d['capacity'][k]-1e-7:
            m.bunker_balance.add(q<=load_limit*x)
        a,b=d['voyage_affine_costs'][k,i,t,w]
        residual=[]
        for j,(e,factor) in enumerate(d.get('carbon_hinges',{}).get((k,i,t),())):
            ep=m.carbon_epigraph[j,k,i,t,w]
            m.carbon_hinges.add(100.*ep>=100.*(e*x+factor*q))
            ep.setub(max(0.,e,e+factor*load_limit)*x.ub)
            residual.append(ep)
        voyage_cost+=weights[t,w]*d['discount_factor'][t]*(a*x+b*q+sum(residual))
        p0,p1=d['route_ports'][i]
        for f,parts in d['leg_coefficients'][k,i].items():
            a,b=summed({f:parts})[f]
            total=a*x+b*q
            cap=d['tank_tonnes'][k,f]*x
            if (k,i,f,t,w) in m.b_origin:
                b0=m.b_origin[k,i,f,t,w]
                b1=total-b0
                m.bunker_balance.add(b0<=cap)
                m.bunker_balance.add(b1>=0)
                m.bunker_balance.add(b1<=cap)
            elif d['supply'][p0,f,t,w]>0:
                b0,b1=total,0.
            else:
                b0,b1=0.,total
            bunkers[k,i,f,0,t,w]=b0
            bunkers[k,i,f,1,t,w]=b1
            port_use[p0,f,t,w].append(b0)
            port_use[p1,f,t,w].append(b1)
    for key,terms in port_use.items():
        if any(not isinstance(x,(int,float)) for x in terms):
            m.supply_limit.add(sum(terms)<=d['supply'][key])
    return bunkers,port_use,voyage_cost

def fleet_covers(m,d):
    """Integer fleet covers from the combined throughput of multiple routes."""
    m.tree_fleet_covers=pyo.ConstraintList()
    routes=list(d['I'])
    by_days=sorted(routes,key=lambda i:-max(d['route_days_by_hull'][i].values()))
    clusters=(routes,by_days[:len(routes)//2],by_days[len(routes)//2:])
    for t,nodes in d['_nodes'].items():
        milestones={0, d['T_ALL'][-1]}
        if t not in d['S'] and t not in milestones:
            continue
        for w in nodes:
            is_first=t==0
            demand={i:d['demand_first'][i,t] if is_first else d['demand_second'][i,t,w] for i in routes}
            fleet={}
            for k in d['K']:
                owned=[m.owned_first[k,a,0] if is_first else m.owned_second[k,a,t,w] for a in m.A]
                charter=[m.charter_in_first[k,e,0] if tau==0 else m.charter_in_second[k,e,tau,w]
                    for e in m.E for tau in range(max(0,t-e+1),t+1)]
                fleet[k]=[v for v in owned+charter if hasattr(v,'is_variable_type')]
            for subset in clusters:
                if len(subset)<2 or any(demand[i]<=0. for i in subset):
                    continue
                for equal_relative_units in (False,True):
                    alpha={i:1./demand[i] if equal_relative_units else 1. for i in subset}
                    need=math.fsum(alpha[i]*demand[i] for i in subset)
                    cap={k:max(alpha[i]*min(demand[i],(d['_voyage_cargo_limit'][k,i,t,w] or 0.)*
                                            d['max_voyages_per_ship'][k,i]) for i in subset) for k in fleet}
                    peak=max(cap.values(),default=0.)
                    if peak<=0.:
                        continue
                    scales=(peak,peak/2.,need/(math.floor(need/peak)+.5))
                    used=set()
                    for scale in scales:
                        coeff=tuple(math.ceil(z/scale) for z in cap.values())
                        rhs=math.ceil(math.nextafter(need/scale,-math.inf))
                        key=coeff,rhs
                        if rhs<=1 or key in used:
                            continue
                        used.add(key)
                        terms=[(c,v) for k,c in zip(cap,coeff) if c for v in fleet[k]]
                        if terms:
                            body=LinearExpression(linear_vars=[v for _,v in terms],linear_coefs=[c for c,_ in terms])
                            m.tree_fleet_covers.add(body>=rhs)
                        else:
                            m.tree_fleet_covers.add(pyo.Constraint.Infeasible)
    return len(m.tree_fleet_covers)

def build_fleet_model(parameters, *, certified_upper_bound=None, bound_tolerance=None):
    """Build the two-stage Pyomo MILP with one decision per observed-history node.

    Use prepare_voyage_inputs to populate leg, fuel and carbon coefficients.
    Cargo and bunker quantities use tonnes. The optional upper bound uses MUSD
    and must certify the same stochastic objective; bound_tolerance is in MUSD.

    Inputs include scenario_probability[w], owned_initial[k,a], retrofit_ages,
    maximum_age_periods, renewal_periods, n_periods and decision_periods.
    Demand is indexed by (i,t) at stage one and (i,t,w) at stage two.
    Provide max_voyages_per_ship[k,i] and the model's per-type and fleet-wide
    renewal and charter limits. Asset, contract and operating costs use MUSD.
    Interest, charter fuel multipliers and resale factors are dimensionless.
    """
    d = _prepare_fleet_data(parameters)
    setup(d)
    m = _build_fleet_core(d)
    compact_equalities(m, d)
    # Valid integer covers, derived from fixed cargo demand and voyage capacity.
    # ceil(capacity/scale) is an upper approximation, hence these inequalities
    # cannot exclude an integer fleet that can carry the contracted demand.
    m.route_covers=pyo.ConstraintList()
    for t in d['T_ALL']:
        for w in d['_nodes'][t]:
            for i in d['I']:
                demand=d['demand_first'][i,t] if t==0 else d['demand_second'][i,t,w]
                ks=[k for k in d['K'] if d['_voyage_feasible'][k,i,t,w]]
                if not ks or demand<=0:
                    continue
                x={k:(m.x_first[k,i,t] if t==0 else m.x_second[k,i,t,w]) for k in ks}
                u={k:(m.u_first[k,i,t] if t==0 else m.u_second[k,i,t,w]) for k in ks}
                unit={k:d.get('_voyage_cargo_limit',{}).get((k,i,t,w),d['capacity'][k]) for k in ks}
                cap={k:unit[k]*d['max_voyages_per_ship'][k,i] for k in ks}
                m.route_covers.add(sum(x.values())>=math.ceil(demand/max(unit.values())-1e-10))
                for counts,capacity in [(u,cap),(x,unit)]:
                    constraints=[]
                    scales=sorted(set(capacity.values())|{demand/(r+.5) for r in range(1,6)})
                    for scale in scales:
                        beta=demand/scale
                        fraction=beta-math.floor(beta+1e-10)
                        if fraction<1e-8:
                            coeff={k:math.ceil(capacity[k]/scale-1e-10) for k in ks}
                        else:
                            coeff={}
                            for k in ks:
                                a=capacity[k]/scale
                                integer=math.floor(a+1e-10)
                                coeff[k]=integer+min(1.,max(0.,a-integer)/fraction)
                        rhs=math.ceil(beta-1e-10)
                        constraints.append((tuple(coeff[k] for k in ks),rhs))
                    normalized = tuple(tuple(v / rhs for v in c) for c, rhs in constraints)
                    for j in nondominated_cover_positions(normalized):
                        c,rhs=constraints[j]
                        m.route_covers.add(sum(v*counts[k] for v,k in zip(c,ks))>=rhs)
                for k in ks:
                    q=m.q_first[k,i,t] if t==0 else m.q_second[k,i,t,w]
                    m.route_covers.add(q<=min(demand,cap[k])*u[k])
    bunkers, port_use, voyage_cost = _add_leg_bunkering(m, d)
    # Scenario-weighted idle costs and terminal value in MUSD.
    idle=0.
    terminal=0.
    last=d['MAX_T']
    tdf=(1+d['interest_rate'])**(-(last+1))
    for w in m.W:
        p=d['scenario_probability'][w]
        for t in d['T_ALL']:
            for k in m.K:
                owned=sum(m.owned_first[k,a,t] if t==0 else m.owned_second[k,a,t,w] for a in m.A)
                active=sum(m.charter_in_first[k,e,tau] for e in m.E for tau in m.T_FIRST if tau<=t<tau+e)
                if t:
                    active+=sum(m.charter_in_second[k,e,tau,w] for e in m.E for tau in m.T_SECOND if tau<=t<tau+e)
                used=sum(m.u_first[k,i,t] if t==0 else m.u_second[k,i,t,w] for i in m.I)
                idle+=p*d['discount_factor'][t]*_operating_cost(d,k,t,w)*(owned+active-used)
        for k in m.K:
            for a in m.A:
                v=terminal_value(d['resale_reference_purchase_cost'][k],d['scrap_price'][k],a+1,d['sell_price_discount'], d['SCRAP_AGE'])
                terminal+=p*tdf*v*m.owned_second[k,a,last,w]
            for kk,a,e,tau in m._up5_out_second_base:
                if kk==k and tau<=last<tau+e:
                    v=terminal_value(d['resale_reference_purchase_cost'][k],d['scrap_price'][k],a+last-tau+1,d['sell_price_discount'], d['SCRAP_AGE'])
                    terminal+=p*tdf*v*m.charter_out_second[kk,a,e,tau,w]
            for kk,a,e,tau in m._up5_out_first_index:
                if kk==k and tau<=last<tau+e:
                    v=terminal_value(d['resale_reference_purchase_cost'][k],d['scrap_price'][k],a+last-tau+1,d['sell_price_discount'], d['SCRAP_AGE'])
                    terminal+=p*tdf*v*m.charter_out_first[kk,a,e,tau]
    m.idle_operating_cost=pyo.Expression(expr=idle)
    m.terminal_value=pyo.Expression(expr=terminal if d['terminal_value_enabled'] else 0.)
    m.objective.set_value(m.objective.expr - idle + m.terminal_value - voyage_cost)
    # Remove objective roundoff from cancellation of deployed operating costs.
    rep=generate_standard_repn(m.objective.expr)
    terms=[]
    roundoff=0.
    for coefficient,variable in zip(rep.linear_coefs,rep.linear_vars):
        coefficient=float(coefficient)
        if abs(coefficient)<=1e-12:
            roundoff+=abs(coefficient)*max(abs(float(variable.lb or 0)),abs(float(variable.ub or 0)))
        else:
            terms.append(coefficient*variable)
    if roundoff>1e-5:
        raise ValueError('Objective simplification exceeds numerical budget')
    m.objective.set_value(sum(terms)+float(rep.constant or 0.))
    m._objective_roundoff_bound=roundoff
    if certified_upper_bound is not None:
        if not math.isfinite(certified_upper_bound) or bound_tolerance is None or bound_tolerance < 0:
            raise ValueError('Supply a finite certified upper bound and its numerical tolerance.')
        m.ws_relaxation_bound = pyo.Constraint(
            expr=m.objective.expr <= certified_upper_bound + bound_tolerance)
    fleet_covers(m, d)
    m._revised_data=d
    m._port_use=dict(port_use)
    m._bunkers=bunkers
    return m

def solve_fleet(model, *, solver_options, mip_start=None, branch_priorities=None):
    """Solve with Gurobi and load the incumbent into the Pyomo model.

    solver_options maps native parameter names to values. Optional starts and
    branch priorities map Pyomo variable names to values in the model's units.
    Returns objective and native global upper bound in MUSD, gap and runtime.
    """
    units = scale_transport(model)
    solver = pyo.SolverFactory("gurobi_persistent")
    try:
        solver.set_instance(model)
        native = solver._solver_model
        variables = solver._pyomo_var_to_solver_var_map
        for name, value in solver_options.items():
            native.setParam(name, value)
        for variable, handle in variables.items():
            if branch_priorities is not None and variable.name in branch_priorities:
                handle.BranchPriority = branch_priorities[variable.name]
            if mip_start is not None and variable.name in mip_start:
                handle.Start = mip_start[variable.name] * units.get(variable, 1.)
        native.optimize()
        count = native.SolCount
        incumbent = float(native.ObjVal) if count else None
        upper_bound = float(native.ObjBound)
        if count:
            solver.load_vars()
        return {
            "status": native.Status,
            "solution_count": count,
            "objective_MUSD": incumbent,
            "upper_bound_MUSD": upper_bound,
            "relative_gap": None if incumbent is None else (upper_bound - incumbent) / max(1., abs(incumbent)),
            "runtime_s": native.Runtime,
        }
    finally:
        # Return the model to tonnes, including any loaded incumbent.
        _restore_transport_units(model, units)
        solver.close()


def _restore_transport_units(model, units):
    """Reverse the scaling transformation on variable values and rows."""
    model.del_component(model.scaling_factor)
    model.scaling_factor = pyo.Suffix(direction=pyo.Suffix.LOCAL)
    for component, factor in units.items():
        if factor != 1.:
            model.scaling_factor[component] = 1. / factor
    pyo.TransformationFactory("core.scale_model").apply_to(model, rename=False)
    model.del_component(model.scaling_factor)


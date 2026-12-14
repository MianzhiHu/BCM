from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import statsmodels.api as sm
from dynamax.hidden_markov_model import LinearAutoregressiveHMM
from scipy.optimize import minimize
from scipy.stats import ttest_1samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits


# ======================================================================================================================
# Load activity and calculate PC1 and PC2
# ======================================================================================================================
root = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
signals = ["%BoutsTime", "%BoutsCount", "%VM", "%Steps", "%Sedentary", "%Light", "%Moderate", "%Vigorous"]
dose_fields = [f"PAM_med{slot}_{field}" for slot in range(1, 4) for field in ("MPH_eq", "time")]
hourly = pd.read_csv(
    root / "Data" / "data_combined.csv",
    usecols=["Code", "Date", "Clock_hour", "N_Epoch", "event", "PAM_Stim_taking", *signals, *dose_fields],
    parse_dates=["Date"], low_memory=False,
)
hourly["timestamp"] = hourly["Date"] + pd.to_timedelta(hourly["Clock_hour"], unit="h")
hourly["weekend"] = hourly["Date"].dt.dayofweek.ge(5)
hourly = hourly.sort_values(["Code", "timestamp"], ignore_index=True)

# Match the current PCA: eight standardized raw columns and complete finite rows.
complete = np.isfinite(hourly[signals]).all(axis=1)
pca = PCA(n_components=2)
pcs = np.full((len(hourly), 2), np.nan)
scaled = StandardScaler().fit_transform(hourly.loc[complete, signals])
pcs[complete] = StandardScaler().fit_transform(pca.fit_transform(scaled))
print(f"PC1 and PC2 explain {pca.explained_variance_ratio_.sum():.2%} of the eight activity measures.", flush=True)

# Fit activity models on hours with enough wear. Break lagged runs at gaps.
wear = complete & hourly["N_Epoch"].ge(45)
pcs[~wear] = np.nan
new_recording = hourly["Code"].ne(hourly["Code"].shift()) | hourly["timestamp"].diff().ne(pd.Timedelta(hours=1))
new_run = new_recording | ~wear | ~wear.shift(fill_value=False)
recordings = [group.index.to_numpy() for _, group in hourly.groupby(new_recording.cumsum(), sort=False)]
runs = [group.index.to_numpy() for _, group in hourly.loc[wear].groupby(new_run.cumsum(), sort=False)]
adjacent = np.concatenate([run[1:] for run in runs])

angle = 2 * np.pi * hourly["Clock_hour"].to_numpy() / 24
clock = np.column_stack([np.ones(len(hourly)), hourly["weekend"], np.sin(angle), np.cos(angle),
                         np.sin(2 * angle), np.cos(2 * angle)])
clock_fit = sm.OLS(pcs[wear, 0], clock[wear]).fit()
clock_fit_pc2 = sm.OLS(pcs[wear, 1], clock[wear]).fit()
adjusted = pcs - np.column_stack([clock_fit.predict(clock), clock_fit_pc2.predict(clock)])
adjusted[wear] = StandardScaler().fit_transform(adjusted[wear])

fit_recordings = [recordings[i] for i in rng.choice(len(recordings), 32, replace=False)]
long_runs = [run for run in runs if len(run) >= 5]
fit_runs = [long_runs[i] for i in rng.choice(len(long_runs), 96, replace=False)]


def fit_pooled(models, start):
    # Sum the package's log-likelihoods so separate sequences start independently.
    template = models[0]

    def objective(values):
        params = template.transform_params(values)
        return -sum(model.loglike(params) for model in models)

    with threadpool_limits(limits=1, user_api="blas"):
        fit = minimize(objective, template.untransform_params(start), method="L-BFGS-B",
                       options={"maxiter": 100, "ftol": 1e-6})
    print(f"  Likelihood fit converged: {fit.success}", flush=True)
    return template.transform_params(fit.x)


# ======================================================================================================================
# ARX and seasonal SARIMAX: fit each PC and take the larger absolute error
# ======================================================================================================================
arx = np.full_like(pcs, np.nan)
sarimax = np.full_like(pcs, np.nan)
for j in range(2):
    print(f"Fitting ARX and SARIMAX for PC{j + 1}.", flush=True)
    x = np.column_stack([pcs[adjacent - 1, j], clock[adjacent]])
    fit = sm.OLS(pcs[adjacent, j], x).fit()
    arx[adjacent, j] = np.abs(fit.resid) / np.sqrt(fit.scale)

    spec = {"order": (1, 0, 0), "seasonal_order": (1, 0, 0, 24)}
    models = [SARIMAX(pcs[idx, j], exog=clock[idx], **spec) for idx in fit_recordings]
    params = fit_pooled(models, models[0].start_params)
    with threadpool_limits(limits=1, user_api="blas"):
        for idx in recordings:
            model = SARIMAX(pcs[idx, j], exog=clock[idx], **spec)
            errors = model.filter(params, return_ssm=True).standardized_forecasts_error[0]
            sarimax[idx, j] = np.abs(errors)
sarimax[~wear] = np.nan

# ======================================================================================================================
# Markov-switching autoregression: fit each PC and take the larger switch probability
# ======================================================================================================================
markov = np.full_like(pcs, np.nan)
spec = {"k_regimes": 3, "order": 1, "switching_ar": False}
for j in range(2):
    print(f"Fitting Markov autoregression for PC{j + 1}.", flush=True)
    models = [MarkovAutoregression(adjusted[idx, j], **spec) for idx in fit_runs]
    template = models[0]
    start = template.start_params
    centers = np.quantile(adjusted[wear, j], [0.2, 0.5, 0.8])
    for state in range(3):
        transition = np.full(3, 0.075)
        transition[state] = 0.85
        start[template.parameters[state, "regime_transition"]] = transition[:-1]
        start[template.parameters[state, "exog"]] = centers[state]
        start[template.parameters[state, "autoregressive"]] = 0.3
    start[template.parameters[0, "variance"]] = 1
    params = fit_pooled(models, start)
    for idx in long_runs + [run for run in runs if 3 <= len(run) < 5]:
        model = MarkovAutoregression(adjusted[idx, j], **spec)
        joint = model.filter(params, return_raw=True).filtered_joint_probabilities
        markov[idx[1:], j] = 1 - np.einsum("iit->t", joint)

# ======================================================================================================================
# Dynamax AR-HMM: fit PC1 and PC2 jointly in one two-state model
# ======================================================================================================================
print("Fitting the two-channel Dynamax AR-HMM.", flush=True)
block_size = 8
blocks = np.array([run[start:start + block_size] for run in runs
                   for start in range(0, len(run) - block_size + 1, block_size)])
emissions = jnp.asarray(adjusted[blocks], dtype=jnp.float32)
model = LinearAutoregressiveHMM(num_states=2, emission_dim=2, num_lags=1, transition_matrix_stickiness=2.0)
params, props = model.initialize(jax.random.PRNGKey(42), method="kmeans", emissions=emissions.reshape(-1, 2))
inputs = jax.vmap(model.compute_inputs)(emissions)
params, history = model.fit_em(params, props, emissions, inputs=inputs, num_iters=35, verbose=False)
print(f"  EM fit finite: {np.isfinite(np.asarray(history)).all()}", flush=True)


def switch_probability(series):
    posterior = model.filter(params, series, inputs=model.compute_inputs(series))
    # Reweight each same-state transition by the filter's update for that state.
    update = posterior.filtered_probs[1:] / posterior.predicted_probs[1:]
    stay = posterior.filtered_probs[:-1] * params.transitions.transition_matrix.diagonal() * update
    return 1 - stay.sum(axis=1)


scoring_runs = [run for run in runs if len(run) >= 3]
max_length = max(map(len, scoring_runs))
padded = np.array([np.pad(run, (0, max_length - len(run)), mode="edge") for run in scoring_runs])
probabilities = np.asarray(jax.jit(jax.vmap(switch_probability))(jnp.asarray(adjusted[padded], dtype=jnp.float32)))
arhmm = np.full(len(hourly), np.nan)
for idx, values in zip(scoring_runs, probabilities):
    arhmm[idx[1:]] = values[:len(idx) - 1]

# ======================================================================================================================
# Test change scores against the observed stimulant times
# ======================================================================================================================
stimulant_hours = []
unknown = pd.Series(False, index=hourly.index)
for slot in range(1, 4):
    stimulant = hourly[f"PAM_med{slot}_MPH_eq"].gt(0)
    given = pd.to_datetime(hourly[f"PAM_med{slot}_time"], format="%H:%M", errors="coerce").dt.hour
    stimulant_hours.append(given.where(stimulant))
    unknown |= stimulant & given.isna()
stimulant_hours = pd.concat(stimulant_hours, axis=1)
first_dose = stimulant_hours.min(axis=1)
near_dose = stimulant_hours.sub(hourly["Clock_hour"], axis=0).abs().le(1).any(axis=1)
known_day = (first_dose.notna() | hourly["PAM_Stim_taking"].eq(0)) & ~unknown
window_rows = np.concatenate([run[1:-1] for run in scoring_runs])
eligible = hourly.index.isin(window_rows) & hourly["Clock_hour"].between(1, 22) & known_day
case = eligible & hourly["event"].eq(1) & hourly["Clock_hour"].eq(first_dose)
control = eligible & ~near_dose
keys = ["Code", "Clock_hour", "weekend"]
cases = hourly.loc[case, keys].reset_index(names="dose")
controls = hourly.loc[control, keys].reset_index(names="comparison")
pre_dose = first_dose.ge(hourly["Clock_hour"] + 2) | (first_dose.isna() & hourly["PAM_Stim_taking"].eq(0))
controls["pre_dose"] = pre_dose.loc[control].to_numpy()
pairs = cases.merge(controls, on=keys)

scores = {"ARX": arx.max(axis=1), "SARIMAX": sarimax.max(axis=1),
          "Markov AR": markov.max(axis=1), "Dynamax AR-HMM": arhmm}
results = []
for name, score in scores.items():
    for label, matched in [("All matched controls", pairs), ("Pre-dose or no stimulant", pairs.loc[pairs.pre_dose])]:
        dose = matched["dose"].to_numpy()
        comparison = matched["comparison"].to_numpy()
        dose_peak = np.maximum(score[dose], score[dose + 1])
        control_peak = np.maximum(score[comparison], score[comparison + 1])
        win = (dose_peak > control_peak) + 0.5 * (dose_peak == control_peak)
        win = np.where(np.isfinite(dose_peak) & np.isfinite(control_peak), win, np.nan)
        by_dose = matched.assign(win=win).groupby(["Code", "dose"])["win"].mean().dropna()
        by_person = by_dose.groupby(level="Code").mean()
        test = ttest_1samp(by_person, popmean=0.5)
        ci = test.confidence_interval()
        results.append({
            "model": name, "controls": label, "participants": len(by_person), "dose_days": len(by_dose),
            "win_rate": by_person.mean(), "ci_low": ci.low, "ci_high": ci.high, "p": test.pvalue,
        })

results = pd.DataFrame(results)
results["p_holm"] = multipletests(results["p"], method="holm")[1]
output_dir = root / "outputs_time_series"
output_dir.mkdir(exist_ok=True)
results.to_csv(output_dir / "pca_time_series_model_results.csv", index=False)
print(results.to_string(index=False, float_format="%.5g"))

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from dynamax.hidden_markov_model import LinearAutoregressiveHMM
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import AutoReg, SARIMAX, MarkovAutoregression

from time_series_modeling import data, usable, transformed


# ======================================================================================================================
# Use the existing PCA and keep consecutive hours with at least 45 minutes of wear
# ======================================================================================================================
output = Path(__file__).resolve().parent / "outputs_time_series"
output.mkdir(exist_ok=True)
pcs = ["PC1", "PC2"]
data.loc[usable, pcs] = transformed
hourly = data.loc[usable & data["N_Epoch"].ge(0), ["Code", "Date", "Clock_hour", "event", *pcs]].copy()
hourly["time"] = hourly["Date"] + pd.to_timedelta(hourly["Clock_hour"], unit="h")
hourly = hourly.sort_values(["Code", "time"])
gap = hourly.groupby("Code")["time"].diff()
hourly["run"] = gap.ne(pd.Timedelta(hours=1)).cumsum()

# Use the first 12 consecutive hours of each qualifying run so Dynamax can fit equal-length sequences.
runs = hourly.groupby("run")
hourly = hourly.loc[runs["Code"].transform("size").ge(12) & runs.cumcount().lt(12)].copy()
hourly = hourly.reset_index(drop=True)

# ======================================================================================================================
# Fit each PC separately within each run. The packages create the autoregressive lags.
# ======================================================================================================================
for pc in pcs:
    print("Fitting", pc, flush=True)
    for run, group in hourly.groupby("run"):
        y = group[pc].to_numpy()
        x = group["Clock_hour"].to_numpy()
        rows = group.index

        # ARX with clock hour as the external predictor
        arx = AutoReg(y, lags=1, exog=x).fit()
        hourly.loc[rows[1:], "ARX_" + pc] = abs(arx.resid)

#         # SARIMAX with AR(1) errors and no seasonal term in a 12-hour recording
#         sarimax = SARIMAX(y, order=(1, 0, 0), trend="c", exog=x).fit(disp=False, cov_type="none")
#         if sarimax.mle_retvals["converged"]:
#             hourly.loc[rows[1:], "SARIMAX_" + pc] = abs(sarimax.resid[1:])
#
#         # Markov AR uses the first observation as a lag. Two fitted states are needed to see a switch.
#         model = MarkovAutoregression(y, k_regimes=2, order=1, switching_ar=False)
#         try:
#             markov = model.fit(disp=False, cov_type="none")
#         except (RuntimeError, np.linalg.LinAlgError):
#             # Some short runs have no estimable steady-state probabilities.
#             continue
#         if markov.mle_retvals["converged"]:
#             states = markov.filtered_marginal_probabilities.argmax(axis=1)
#             hourly.loc[rows[2:], "Markov_" + pc] = abs(np.diff(states))
#
# # ======================================================================================================================
# # Fit both PCs together in a two-state Dynamax AR-HMM
# # ======================================================================================================================
# model = LinearAutoregressiveHMM(num_states=2, emission_dim=2, num_lags=1)
# params, props = model.initialize(jax.random.PRNGKey(42), method="kmeans", emissions=hourly[pcs].to_numpy())
#
# # Give Dynamax one sequence per run and let it create the lagged inputs.
# sequences = jnp.array([group[pcs].to_numpy() for _, group in hourly.groupby("run")])
# inputs = jax.vmap(model.compute_inputs)(sequences)
# params, history = model.fit_em(params, props, sequences, inputs=inputs, num_iters=35, verbose=False)
# print("Final two EM objectives", history[-2:])
#
# posterior = jax.vmap(model.filter, in_axes=(None, 0, 0))(params, sequences, inputs)
# hourly["state"] = np.asarray(posterior.filtered_probs.argmax(axis=2)).flatten()
# hourly["ARHMM"] = hourly.groupby("run")["state"].diff().abs()
# hourly.to_csv(output / "simple_pc_scores.csv", index=False)
#
# # ======================================================================================================================
# # Compare the next hour after a stimulant dose with the next hour after no recorded dose
# # ======================================================================================================================
# hourly["previous_event"] = hourly.groupby("run")["event"].shift()
# hourly["weekend"] = hourly["Date"].dt.dayofweek >= 5
# hourly["hours_since_start"] = hourly.groupby("run").cumcount()
# comparison = hourly.loc[hourly["event"].eq(0)]
# scores = ["ARX_PC1", "ARX_PC2", "SARIMAX_PC1", "SARIMAX_PC2", "Markov_PC1", "Markov_PC2", "ARHMM"]
# keys = ["Code", "Clock_hour", "weekend"]
# results = []
#
# # Repeat the comparison at the same point in the recording because many doses occur near its start.
# for match in [keys, keys + ["hours_since_start"]]:
#     groups = comparison.groupby(match + ["previous_event"])
#     for score in scores:
#         matched = groups[score].mean().unstack().dropna()
#         doses = groups[score].count().unstack().loc[matched.index, 1].sum()
#
#         # Compare the two conditions within each person, then weight participants equally.
#         person = matched.groupby("Code").mean()
#         difference = person[1] - person[0]
#         test = ttest_1samp(difference, popmean=0)
#         ci = test.confidence_interval()
#         results.append(dict(score=score, match_start="hours_since_start" in match, participants=len(person),
#                             doses=doses, after_dose=person[1].mean(), control=person[0].mean(),
#                             difference=difference.mean(), low=ci.low, high=ci.high, p=test.pvalue))
#
# results = pd.DataFrame(results)
# results["p_holm"] = multipletests(results["p"], method="holm")[1]
# results.to_csv(output / "simple_pc_results.csv", index=False)
# print(results.to_string(index=False))

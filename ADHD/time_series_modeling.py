from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from time_series_plots import plot_arx_timeline, plot_activity_timeline, plot_adjusted_timeline, plot_dose_response

# Load data
root = Path(__file__).resolve().parent
data_dir = root / "Data"
data = pd.read_csv(data_dir / "data_combined.csv", parse_dates=["Date"], low_memory=False)
print(f"Loaded {len(data)} hourly rows from {data['Code'].nunique()} participants.")

# ======================================================================================================================
# PCA
# ======================================================================================================================
# activity_columns = ["%BoutsTime", "%BoutsCount", "%VM", "%Steps", "%MVPA", "%Sedentary", "%Light", "%Moderate",
#                     "%Vigorous", "%Axis1", "%Axis2", "%Axis3"]
activity_columns = ["%BoutsTime", "%BoutsCount", "%VM", "%Steps", "%Sedentary", "%Light", "%Moderate",
                    "%Vigorous"]
k = 2

# PCA requires a finite value for every selected measure.
activity = data[activity_columns]
usable = np.isfinite(activity).all(axis=1)
scaled_activity = StandardScaler().fit_transform(activity.loc[usable])

# Fit the two selected components.
pca = PCA(n_components=k).fit(scaled_activity)
transformed = pca.transform(scaled_activity)
pcs = ["PC1", "PC2"]
data.loc[usable, pcs] = transformed

# ======================================================================================================================
# ARX
# ======================================================================================================================
hours = data.copy()
hours["time"] = hours["Date"] + pd.to_timedelta(hours["Clock_hour"], unit="h")
hours["wake_hour"] = hours["time_since_awake"].round()
hours['%BoutsTime'] *= 100
hours["%Light"] *= 100
hours["%Sedentary"] *= 100
hours["%Moderate"] *= 100
hours["%Vigorous"] *= 100
hours["%MVPA"] *= 100
# Keep unknown onset times missing. A confirmed hour without onset has zero onset dose.
hours.loc[hours["expected_onset"] == 0, "expected_onset_MPH_eq"] = 0
lag_columns = activity_columns + pcs + ["expected_onset", "expected_onset_MPH_eq", "event", "event_MPH_eq", "N_Epoch"]

# Construct lags before removing incomplete observations.
gap = hours.groupby("Code")["time"].diff()
recordings = hours.groupby(gap.ne(pd.Timedelta(hours=1)).cumsum())

# Create 1-hour and 24-hour lags within each recording
for col in lag_columns:
    hours[f"{col}_lag1"] = recordings[col].shift(1)
    hours[f"{col}_lag2"] = recordings[col].shift(2)
    hours[f"{col}_lag24"] = recordings[col].shift(24)

# Remove incomplete observations
activity_columns = ["%BoutsTime", "%BoutsCount", "%VM", "%Steps", "%Sedentary", "%Light", "%Moderate",
                    "%Vigorous"]
dep_var = "%Sedentary"
med_var = "event_MPH_eq"

ind_var_list = [dep_var, f"{dep_var}_lag1", f"{dep_var}_lag24"]
med_var_list = [f"{med_var}_lag1", f"{med_var}_lag2"]
wear_var_list = ["N_Epoch", "N_Epoch_lag1", "N_Epoch_lag24"]

drop_list = ind_var_list + med_var_list + wear_var_list + ["Code", "Clock_hour", "wake_hour", "Day_of_Week"]
observed = hours.dropna(subset=drop_list).copy()

# Fit ARX
arx = smf.ols(f'Q("{dep_var}") ~ Q("{dep_var}_lag1") + Q("{dep_var}_lag24") + C(Code) + C(Clock_hour) + '
              f'C(wake_hour) + C(Day_of_Week) + {med_var}_lag1 + {med_var}_lag2 + N_Epoch + N_Epoch_lag1 + N_Epoch_lag24',
              data=observed).fit(cov_type="cluster", cov_kwds={"groups": observed["Code"]})
print(arx.summary())

# Extract medication coefficients
arx_table = pd.DataFrame({"beta": arx.params, "lower": arx.conf_int()[0], "upper": arx.conf_int()[1], "p": arx.pvalues})
print(arx_table.loc[med_var_list].round(4))

# Joint Wald test
print("Joint medication p =", arx.wald_test(f"{med_var}_lag1 = 0, {med_var}_lag2 = 0", scalar=True).pvalue)

# Plot the ARX results
plot_arx_timeline(arx_table, dep_var, med_var)
timeline = plot_activity_timeline(hours, dep_var, med_var)

# Use the same fitted ARX model, keeping each hour's covariates and setting only the medication terms to zero.
reference = observed.copy()
reference[med_var_list] = 0
observed["adjusted_activity"] = observed[dep_var] - arx.predict(reference)
adjusted_timeline = plot_adjusted_timeline(hours, observed, dep_var, med_var)

if med_var.endswith("MPH_eq"):
    plot_dose_response(arx_table, observed, dep_var, med_var)

# ======================================================================================================================
# Autoregressive models of hourly activity changes
# ======================================================================================================================
# Calculate activity levels before filtering so the lags represent actual clock hours.
levels = pd.DataFrame(index=hours.index)
levels["light"] = hours["%Light"]
levels["sedentary"] = hours["%Sedentary"]
levels["balance"] = (levels["light"] - levels["sedentary"]) / 2
levels["relative_light"] = 100 * levels["light"] / (levels["light"] + levels["sedentary"])

# Calculate changes within each recording, then lag the changes by 1 and 24 hours.
recording = gap.ne(pd.Timedelta(hours=1)).cumsum()
changes = levels.groupby(recording).diff()
previous = changes.groupby(recording).shift(1)
yesterday = changes.groupby(recording).shift(24)

controls = med_var_list + wear_var_list + ["Code", "Clock_hour", "wake_hour", "Day_of_Week"]
pairs = pd.concat([hours[controls], changes.add_prefix("change_"),
                   previous.add_suffix("_lag1"), yesterday.add_suffix("_lag24")], axis=1)

# Use the same complete observations for all five models, with no additional wear cutoff.
pairs = pairs.loc[(pairs["N_Epoch"] >= 0) & (pairs["N_Epoch_lag1"] >= 0)].dropna()
print(len(pairs), "hourly pairs from", pairs["Code"].nunique(), "participants")

# Fit each change model with its own two autoregressive predictors.
results = []
for outcome in levels.columns:
    model = smf.ols(
        f"change_{outcome} ~ {outcome}_lag1 + {outcome}_lag24 "
        f"+ C(Code) + C(Clock_hour) + C(wake_hour) + C(Day_of_Week) "
        f"+ {med_var}_lag1 + {med_var}_lag2 + N_Epoch + N_Epoch_lag1 + N_Epoch_lag24",
        data=pairs
    ).fit(cov_type="cluster", cov_kwds={"groups": pairs["Code"]})

    # Test the two post-administration hours jointly.
    lag1, lag2 = med_var_list[0:]
    joint = model.wald_test(f"{lag1} = 0, {lag2} = 0", scalar=True)
    results.append([f"change_{outcome}", model.params[lag1], model.pvalues[lag1],
                    model.params[lag2], model.pvalues[lag2], float(joint.pvalue)])

change_table = pd.DataFrame(results, columns=["Outcome", "Lag 1 beta", "Lag 1 p", "Lag 2 beta", "Lag 2 p", "Joint p"])
print(change_table.to_string(index=False, float_format="%.5g"))

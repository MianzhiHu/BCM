from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load data
root = Path(__file__).resolve().parent
data_dir = root / "Data"
data = pd.read_csv(data_dir / "data_combined.csv", parse_dates=["Date", "Clinical_date"], low_memory=False)

# ======================================================================================================================
# Choose the number of principal components from the activity scree plot
# ======================================================================================================================
# activity_columns = ["%BoutsTime", "%BoutsCount", "%VM", "%Steps", "%MVPA", "%Sedentary", "%Light", "%Moderate",
#                     "%Vigorous", "%Axis1", "%Axis2", "%Axis3"]
activity_columns = ["%BoutsTime", "%BoutsCount", "%VM", "%Steps", "%Sedentary", "%Light", "%Moderate",
                    "%Vigorous"]
variance_target = 0.90

# PCA requires a finite value for every selected measure.
activity = data[activity_columns]
usable = np.isfinite(activity).all(axis=1)
scaled_activity = StandardScaler().fit_transform(activity.loc[usable])

# Fit all components to see the complete variance curve.
pca = PCA().fit(scaled_activity)
# Convert sample-variance eigenvalues to correlation-matrix eigenvalues.
n_hours = len(scaled_activity)
eigenvalues = pca.explained_variance_ * (n_hours - 1) / n_hours
kaiser_count = int((eigenvalues > 1).sum())
explained = pca.explained_variance_ratio_
cumulative = explained.cumsum()
components = np.arange(1, len(explained) + 1)
n_components = int(np.searchsorted(cumulative, variance_target) + 1)
retained_variance = cumulative[n_components - 1]

scree = pd.DataFrame({
    "PC": components,
    "Eigenvalue": eigenvalues,
    "Explained variance (%)": 100 * explained,
    "Cumulative variance (%)": 100 * cumulative,
})
print(f"PCA used {usable.sum():,} of {len(data):,} hourly rows.")
print(scree.to_string(index=False, float_format="%.2f"))
print(f"Retain {n_components} PCs to reach {variance_target:.0%} variance ({retained_variance:.2%} retained).")
print(f"Kaiser criterion (eigenvalue > 1) retains {kaiser_count} PCs.")

# Plotting
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
ax.plot(components, 100 * explained, "o-", color="#326A8A", label="Per component")
ax.plot(components, 100 * cumulative, "s-", color="#A5532C", label="Cumulative")
ax.axhline(100 * variance_target, color="0.55", linestyle="--", linewidth=1, zorder=0,
           label=f"{variance_target:.0%} target")
ax.axvline(n_components, color="0.65", linestyle=":", linewidth=1, zorder=0)
ax.set(xlabel="Principal component", ylabel="Explained variance (%)",
       xticks=components, yticks=np.arange(0, 101, 20), ylim=(-3, 105))
ax.set_title(f"{n_components} PCs explain {retained_variance:.1%} of activity variance", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="center right", frameon=False)
fig.savefig("./Figure/pca_scree.png", dpi=600)
plt.close(fig)

# Plot the eigenvalues from the same PCA, with the Kaiser reference line at 1.
fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
ax.plot(components, eigenvalues, "o-", color="#326A8A")
ax.axhline(1, color="0.55", linestyle="--", linewidth=1, zorder=0, label="Kaiser cutoff")
ax.set(xlabel="Principal component", ylabel="Eigenvalue", xticks=components)
ax.set_title(f"{kaiser_count} PCs exceed an eigenvalue of 1", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.savefig("./Figure/pca_eigenvalue_scree.png", dpi=600)
plt.close(fig)

k = 2  # Selected by parallel analysis
scores = pca.transform(scaled_activity)[:, :k]
correlations = np.corrcoef(scaled_activity.T, scores.T)
loadings = pd.DataFrame(
    correlations[:-k, -k:],
    index=activity_columns,
    columns=["PC1", "PC2"],
)
print(loadings)


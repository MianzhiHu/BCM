from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
STYLE = {"font.family": "Arial", "font.size": 7,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7}


# ======================================================================================================================
# Plot the two medication coefficients from the fitted ARX model
# ======================================================================================================================
@plt.rc_context(STYLE)
def plot_arx_timeline(table, dep_var, med_var):
    # Activity percentages were already scaled before fitting.
    estimates = table.loc[[f"{med_var}_lag1", f"{med_var}_lag2"]]
    unit = "counts/min"
    if dep_var in ["%Sedentary", "%Light", "%Moderate", "%Vigorous", "%MVPA"]:
        unit = "percentage points"
    if dep_var == "%Steps":
        unit = "steps/min"
    if dep_var in ["PC1", "PC2"]:
        unit = "PC score"

    activity = "Vector magnitude" if dep_var == "%VM" else dep_var.strip("%")
    event = "Expected onset" if med_var.startswith("expected_onset") else "Stimulant intake"
    if med_var.endswith("MPH_eq"):
        unit += " per mg MPH equivalent"

    fig, ax = plt.subplots(figsize=(3.5, 2.65), layout="constrained")
    ax.set_title(f"{activity} after {event.lower()}", loc="left", fontsize=9, weight="bold")
    ax.set_ylabel(f"Adjusted ARX coefficient\n({unit})")
    ax.axhline(0, color="#89949C", lw=0.8, ls="--")
    ax.set_xlim(0.5, 2.5)
    ax.margins(y=0.16)

    # Each point compares that hour with the model reference, not with the other point.
    labels = []
    for hour, row in enumerate(estimates.itertuples(), start=1):
        color = "#B54F25" if hour == 1 else "#68639A"
        ax.errorbar(hour, row.beta, yerr=[[row.beta - row.lower], [row.upper - row.beta]],
                    fmt="o" if hour == 1 else "D", color=color, capsize=4, lw=1.4, markersize=5)
        label = "+1 hour" if hour == 1 else "+2 hours"
        labels.append(f"{label}\nβ = {row.beta:+.2f}   P = {row.p:.3g}")
    ax.set_xticks([1, 2], labels)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_xlabel("Bars show participant-clustered 95% confidence intervals.", labelpad=8)

    output = root / "Figure" / f"arx_{dep_var.strip('%')}_{med_var}"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)


# ======================================================================================================================
# Average activity around the first recorded stimulant intake or expected onset each day
# ======================================================================================================================
@plt.rc_context(STYLE)
def plot_activity_timeline(hours, dep_var, med_var):
    # Match actual timestamps so missing wear hours stay missing, even across midnight.
    events = hours.loc[hours[med_var] > 0].groupby(["Code", "Date"])["time"].min().reset_index()
    window = events.merge(pd.DataFrame({"hour": range(-6, 18)}), how="cross")
    window["time"] += pd.to_timedelta(window["hour"], unit="h")
    wear = hours.loc[hours["N_Epoch"] > 0, ["Code", "time", dep_var]]
    window = window.merge(wear, on=["Code", "time"], how="left", validate="many_to_one")

    # Average days within each participant first, then give each participant equal weight.
    person = window.groupby(["Code", "hour"])[dep_var].mean()
    label = dep_var.strip("%") + " (counts/min)"
    if dep_var in ["%Light", "%Moderate", "%Vigorous", "%Sedentary", "%MVPA"]:
        label = dep_var.strip("%") + " activity (% of wear time)"
    if dep_var == "%Steps":
        label = "Steps/min"
    if dep_var == "%VM":
        label = "Vector magnitude (counts/min)"
    if dep_var in ["PC1", "PC2"]:
        label = dep_var + " score"
    stats = person.groupby("hour").agg(["mean", "sem", "count"])
    event = "expected onset" if med_var.startswith("expected_onset") else "stimulant intake"

    # Show both post-event hours in the context of the full 24-hour profile.
    x, y = stats.index, stats["mean"]
    fig, (ax, counts) = plt.subplots(2, 1, figsize=(7.2, 3.4), sharex=True,
                                     height_ratios=[5, 1], layout="constrained")
    ax.set_title(f"Average activity around the first {event} of the day", loc="left", weight="bold")
    ax.axvline(0, color="#647582", ls="--", lw=0.9)
    ax.fill_between(x, y - stats["sem"], y + stats["sem"], color="#D9E8F0", label="Mean ± 1 SEM")
    ax.plot(x, y, "o-", color="#285A76", lw=1.4, markersize=3)
    ax.plot(1, y.loc[1], "o", color="#B54F25", markersize=6, label="Lag 1 (+1 hour)")
    ax.plot(2, y.loc[2], "D", color="#68639A", markersize=5, label="Lag 2 (+2 hours)")
    ax.set_ylabel(label)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.margins(y=0.2)
    ax.set_ylim(top=ax.get_ylim()[1] + 0.1 * (y.max() - y.min()))
    counts.bar(x, stats["count"], color="#9EB8C6")
    counts.set_ylabel("People")
    counts.set_xticks(x)
    counts.set_xlim(-6.6, 17.6)
    counts.set_xlabel(f"Hours relative to {event} (0)")
    fig.savefig(root / "Figure" / f"timeline_{dep_var.strip('%')}_{med_var}.png", dpi=300)
    plt.close(fig)
    return stats


# ======================================================================================================================
# Activity relative to the ARX prediction with medication terms set to zero
# ======================================================================================================================
@plt.rc_context(STYLE)
def plot_adjusted_timeline(hours, observed, dep_var, med_var):
    # Identify the first event before filtering so it matches the original timeline.
    events = hours.loc[hours[med_var] > 0].groupby(["Code", "Date"])["time"].min().reset_index()
    window = events.merge(pd.DataFrame({"hour": range(-6, 18)}), how="cross")
    window["time"] += pd.to_timedelta(window["hour"], unit="h")

    # Keep all ARX hours with recorded wear.
    wear = observed.loc[observed["N_Epoch"] > 0, ["Code", "time", "adjusted_activity"]]
    window = window.merge(wear, on=["Code", "time"], how="left", validate="many_to_one")

    # Average days within each participant, then average across participants.
    person = window.groupby(["Code", "hour"])["adjusted_activity"].mean()
    stats = person.groupby("hour").agg(["mean", "sem", "count"])
    x, y = stats.index, stats["mean"]

    activity = "Vector magnitude" if dep_var == "%VM" else dep_var.strip("%")
    event = "expected onset" if med_var.startswith("expected_onset") else "stimulant intake"
    unit = "counts/min"
    if dep_var in ["%Light", "%Moderate", "%Vigorous", "%Sedentary", "%MVPA"]:
        unit = "percentage points"
    if dep_var == "%Steps":
        unit = "steps/min"
    if dep_var in ["PC1", "PC2"]:
        unit = "PC score"

    fig, (ax, counts) = plt.subplots(2, 1, figsize=(7.2, 3.4), sharex=True,
                                     height_ratios=[5, 1], layout="constrained")
    ax.set_title(f"{activity} around the first {event} of the day, adjusted for ARX covariates",
                 loc="left", weight="bold")
    ax.axhline(0, color="#647582", lw=0.8)
    ax.axvline(0, color="#647582", ls="--", lw=0.9)
    ax.fill_between(x, y - stats["sem"], y + stats["sem"], color="#D9E8F0", label="Mean ± 1 SEM")
    ax.plot(x, y, "o-", color="#285A76", lw=1.4, markersize=3)
    ax.plot(1, y.loc[1], "o", color="#B54F25", markersize=6, label="Lag 1 (+1 hour)")
    ax.plot(2, y.loc[2], "D", color="#68639A", markersize=5, label="Lag 2 (+2 hours)")
    ax.set_ylabel(f"Difference from ARX reference\n({unit})")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.margins(y=0.18)
    counts.bar(x, stats["count"], color="#9EB8C6")
    counts.set_ylabel("People")
    counts.set_xticks(x)
    counts.set_xlim(-6.6, 17.6)
    counts.set_xlabel(f"Hours relative to {event} (0)")
    fig.supxlabel("The reference uses observed covariates and sets current and lagged medication terms to zero.",
                  fontsize=7)
    fig.savefig(root / "Figure" / f"timeline_adjusted_{dep_var.strip('%')}_{med_var}.png", dpi=300)
    plt.close(fig)
    return stats


# ======================================================================================================================
# Dose associations at each hour, holding prior activity and the other predictors fixed
# ======================================================================================================================
@plt.rc_context(STYLE)
def plot_dose_response(table, observed, dep_var, med_var):
    activity = {"%VM": "Vector magnitude", "%Light": "Light activity"}.get(dep_var, dep_var.strip("%"))
    unit = "counts/min"
    if dep_var in ["%Light", "%Sedentary", "%Moderate", "%Vigorous"]:
        unit = "percentage points"
    if dep_var == "%Steps":
        unit = "steps/min"
    if dep_var in ["PC1", "PC2"]:
        unit = "PC score"

    event = "Expected onset" if med_var.startswith("expected_onset") else "Stimulant intake"
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.28, top=0.72, wspace=0.14)
    fig.suptitle(f"{activity} after {event.lower()} by MPH-equivalent dose", fontsize=10, weight="bold")
    axes[0].set_ylabel(f"Adjusted difference vs. 0 mg\n({unit})")

    # Scale each per-mg coefficient and its confidence limits by the observed doses.
    for i, suffix in enumerate(["_lag1", "_lag2"]):
        ax = axes[i]
        term = med_var + suffix
        dose = np.sort(observed[term].unique())
        row = table.loc[term]
        color = ["#B54F25", "#68639A"][i]
        title = ["+1 hour", "+2 hours"][i]
        ax.set_title(f"{title}\n{10 * row.beta:+.2f} per 10 mg", fontsize=8, color=color)
        ax.axhline(0, color="#87929C", ls="--", lw=0.7)
        ax.fill_between(dose, dose * row.lower, dose * row.upper, color=color, alpha=0.17)
        ax.plot(dose, dose * row.beta, color=color, lw=1.5)
        ax.plot(dose, np.zeros_like(dose), "|", transform=ax.get_xaxis_transform(), color=color)

    fig.text(0.53, 0.14, "MPH-equivalent dose (mg)", ha="center", fontsize=8)
    fig.text(0.53, 0.04, "Lines show linear ARX estimates with participant-clustered 95% CIs. "
             "Ticks mark observed doses.", ha="center")
    fig.savefig(root / "Figure" / f"dose_{dep_var.strip('%')}_{med_var}.png", dpi=300)
    plt.close(fig)

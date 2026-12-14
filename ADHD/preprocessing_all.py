from pathlib import Path
import numpy as np
import pandas as pd

# ======================================================================================================================
# Load data
# ======================================================================================================================
root = Path(__file__).resolve().parent
data_dir = root / "Data"
accelerometry = pd.read_csv(data_dir / "Updated activity data set_Hourly.csv", low_memory=False)
pam = pd.read_csv(data_dir / "PAM_Logs_MPH_eq_long.csv", parse_dates=["PAM_date"])
clinical = pd.read_excel(data_dir / "PS_Accelerom_Rudolf2.xlsx")

print(f'Loaded {len(accelerometry)} hourly rows.')
print(f'Accelerometry data group: {accelerometry.groupby('Group_PS')['Code'].nunique()}')
print(f'Loaded {len(pam)} PAM logs.')
print(f'Loaded {len(clinical)} clinical rows.')

# ======================================================================================================================
# Combine PAM logs with hourly accelerometry data
# ======================================================================================================================
# Calculate accelerometry features per minute of wear time, using the number of epochs in that hour.
hourly_features = pd.DataFrame({
    "Code": accelerometry["Filename"].str.extract(r"^(V\d+)")[0],
    "Date": pd.to_datetime(accelerometry["Date"], format="%m/%d/%Y", errors="coerce"),
    "Day_of_Week": accelerometry["Day of Week"],
    "Clock_hour": pd.to_datetime(accelerometry["Hour"], format="%I:%M %p", errors="coerce").dt.hour,
    "N_Epoch": pd.to_numeric(accelerometry["Number of Epochs"]),
})
activity_columns = {
    "%BoutsTime": "Total time of Freedson (1998) Bouts occurring in this hour",
    "%BoutsCount": "Total activity counts of Freedson (1998) Bouts occurring in this hour",
    "%Sedentary": "Sedentary",
    "%Light": "Light",
    "%Moderate": "Moderate",
    "%Vigorous": "Vigorous",
    "%MVPA": "Total MVPA",
    "%VM": "Vector Magnitude Counts",
    "%Steps": "Steps Counts",
    "%Axis1": "Axis 1 Counts",
    "%Axis2": "Axis 2 Counts",
    "%Axis3": "Axis 3 Counts",
}
for feature, column in activity_columns.items():
    hourly_features[feature] = pd.to_numeric(accelerometry[column]) / hourly_features["N_Epoch"]
# hourly_features.loc[hourly_features["N_Epoch"] < 45, list(activity_columns)] = np.nan # Optionally omit hours with less than 45 minutes of wear time.

# Keep every hourly row and attach the PAM log for the same participant and date.
pam = pam.rename(columns={"PAM_date": "Date"})

# Calculate last night's sleep duration in hours from consecutive PAM days.
pam = pam.sort_values(["Code", "Date"])
wake = pam["Date"] + pd.to_timedelta(pam["PAM_wake_time"] + ":00")
bedtime = pam["Date"] + pd.to_timedelta(pam["PAM_sleep_time"] + ":00")

# A bedtime after midnight belongs to the night ending the following morning.
bedtime = bedtime + pd.to_timedelta((bedtime.dt.hour < 12).astype(int), unit="D")
previous_bedtime = bedtime.groupby(pam["Code"]).shift()
consecutive = pam.groupby("Code")["Date"].diff() == pd.Timedelta(days=1)
duration = (wake - previous_bedtime).dt.total_seconds() / 3600
pam["sleep_duration"] = duration.where(consecutive & (duration > 0))

# Collect expected onset times and corresponding stimulant doses
onsets = []

for med in range(1, 4):
    dose = pam[["Code", f"PAM_med{med}_expected_onset", f"PAM_med{med}_MPH_eq"]].dropna().copy()
    dose.columns = ["Code", "time", "expected_onset_MPH_eq"]
    dose["time"] = pd.to_datetime(dose["time"]).dt.floor("h")
    onsets.append(dose[dose["expected_onset_MPH_eq"] > 0])

# Sum doses with the same expected onset hour
onsets = pd.concat(onsets).groupby(["Code", "time"], as_index=False)["expected_onset_MPH_eq"].sum()
onsets["expected_onset"] = 1

# Remove individual expected onset timestamps
pam = pam.drop(columns=[f"PAM_med{med}_expected_onset" for med in range(1, 4)])

# Merge PAM with hourly accelerometry
combined = hourly_features.merge(pam, on=["Code", "Date"], how="left", validate="many_to_one", indicator="PAM_match")

# Calculate stimulant dose during each administration hour
combined["event_MPH_eq"] = 0.0
unknown_onset = pd.Series(False, index=combined.index)

for med in range(1, 4):
    is_stimulant = combined[f"PAM_med{med}_MPH_eq"] > 0

    # Identify the administration hour
    given_hour = pd.to_datetime(combined[f"PAM_med{med}_time"], format="%H:%M").dt.hour
    given_this_hour = combined["Clock_hour"] == given_hour

    # Add the corresponding stimulant dose
    amount = combined[f"PAM_med{med}_MPH_eq"].where(is_stimulant & given_this_hour, 0)
    combined["event_MPH_eq"] = combined["event_MPH_eq"] + amount

    # Identify stimulant administrations with unknown onset
    missing_onset = combined[f"PAM_med{med}_onset_minutes"].isna()
    unknown_onset = unknown_onset | (is_stimulant & given_hour.notna() & missing_onset)

# Keep confirmed doses. Only assign zero when all stimulant times are accounted for.
has_pam_hour = combined["PAM_match"] == "both"
known_timing = has_pam_hour & combined["PAM_unknown_stimulant_time"].eq(False)
stimulant_event = combined["event_MPH_eq"] > 0

combined["event"] = stimulant_event.astype("Int8").where(known_timing | stimulant_event)
combined["event_MPH_eq"] = combined["event_MPH_eq"].where(known_timing | stimulant_event)

# Merge expected onset and corresponding stimulant dose
combined["time"] = combined["Date"] + pd.to_timedelta(combined["Clock_hour"], unit="h")
combined = combined.merge(onsets, on=["Code", "time"], how="left", validate="many_to_one")

# Hours from today's wake time to the start of this hour. Pre-wake hours are negative.
wake_time = combined["Date"] + pd.to_timedelta(combined["PAM_wake_time"] + ":00")
combined["time_since_awake"] = (combined["time"] - wake_time).dt.total_seconds() / 3600

# Assign zero to hours without expected onset when information is available
known_onset = known_timing & ~unknown_onset
no_onset = combined["expected_onset"].isna()

combined.loc[known_onset & no_onset, "expected_onset"] = 0
combined["expected_onset"] = combined["expected_onset"].astype("Int8")

combined = combined.drop(columns="time")
# ======================================================================================================================
# Combine with clinical data
# ======================================================================================================================
clinical = clinical.rename(columns={'Date': 'Clinical_date'})
clinical = clinical.sort_values("Clinical_date")
pam_days = combined.loc[combined["PAM_match"].eq("both"), ["Code", "Date"]].drop_duplicates().sort_values("Date")

# Use the latest clinical visit on or before each PAM day.
clinical_by_day = pd.merge_asof(
    pam_days,
    clinical[["Code", "Clinical_date"]],
    by="Code",
    left_on="Date",
    right_on="Clinical_date",
    direction="backward",
)

# Use the earliest visit for PAM days before the first visit.
first_visit = clinical.drop_duplicates("Code").set_index("Code")["Clinical_date"]
clinical_by_day["Clinical_date"] = clinical_by_day["Clinical_date"].fillna(clinical_by_day["Code"].map(first_visit))

# Attach the selected visit's measurements, then join them to the hours.
clinical_by_day = clinical_by_day.merge(clinical, on=["Code", "Clinical_date"], how="left", validate="many_to_one")

# Combine all data
data_combined = combined.merge(clinical_by_day, on=["Code", "Date"], how="left", validate="many_to_one").sort_values(["Code", "Date", "Clock_hour"], ignore_index=True)
data_combined.to_csv(data_dir / 'data_combined.csv', index=False, date_format="%Y-%m-%d")
print(f"Saved {len(data_combined):,} hourly rows with {stimulant_event.sum():,} stimulant event hours to ./Data/data_combined")

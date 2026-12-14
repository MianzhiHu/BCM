from pathlib import Path
import pandas as pd


data_dir = Path(__file__).resolve().parent / "Data"
pam = pd.read_excel(data_dir / "PAM_Logs_MPH_eq.xlsx", sheet_name="Sheet1")
pam.columns = pam.columns.str.strip().str.replace(r"\s+", " ", regex=True)
print(f"N participants in PAM workbook: {pam['Code'].nunique():,}")
print(f"N by group: {pam.groupby('PAM_Stim_taking')['Code'].nunique()}")

# Repeat these form-level fields, including the reported MPH-equivalent
# amounts, on each day covered by the log.
form_columns = {
    "Code": "Code",
    "PAM_Stim_taking": "PAM_Stim_taking",
    "MPH_eq_TOTAL": "PAM_form_MPH_eq_total",
}

for med in range(1, 4):
    form_columns.update({
        f"PAM_med_info_1 - Please enter the estimated time the medication kicked in. If not sure, enter -999. - "
        f"Medication #{med} - Time in minutes": f"PAM_med{med}_onset_minutes",
        f"Med{med}_MPH_eq": f"PAM_med{med}_MPH_eq",
    })

form = pam[list(form_columns)].rename(columns=form_columns)
for med in range(1, 4):
    column = f"PAM_med{med}_onset_minutes"
    form[column] = form[column].astype("float64").replace(-999, pd.NA)

# Each pass collects the same fields for one of the eight days on every form.
first_date = pd.to_datetime(pam["PAM_date - Day 1"], format="mixed").dt.normalize()
days = []
for day in range(1, 9):
    day_reference = f"([QID7-ChoiceTextEntryValue-{day + 3}])"
    day_columns = {f"PAM_date - Day {day}": "PAM_date"}
    for label in ("Wake", "Sleep"):
        time_column = f"PAM_{label.lower()}_time"
        day_columns[f"PAM_wake_sleep - Enter 00:00 if not applicable. - "
                    f"{label} Time Day {day} {day_reference} - Time"] = time_column
        day_columns[f"PAM_wake_sleep - Select one - "
                    f"{label} Time Day {day} {day_reference}"] = f"{time_column}_status"

    # Medication 1, 2, and 3 are med occasions on the same participant-day row.
    # The workbook uses question IDs 1, 5, and 6 for those three occasions.
    for med, question_id in enumerate((1, 5, 6), start=1):
        prefix = f"PAM_med_times_{med}"
        reference = f"[QID14%231-ChoiceTextEntryValue-{question_id}-1] {day_reference}"
        day_columns.update({
            f"{prefix} - Please enter time the medication was given. Enter 00:00 if you are unsure. - "
            f"{reference} - Time Given": f"PAM_med{med}_time",
            f"{prefix} - Select One - {reference}": f"PAM_med{med}_time_status",
            f"{prefix} - Please enter time the medication wore off. Enter 00:00 if you are unsure. - "
            f"{reference} - Time Wore Off": f"PAM_med{med}_wore_off_time",
            f"{prefix} - Select One - {reference}.1": f"PAM_med{med}_wore_off_time_status",
        })

    daily = pam[list(day_columns)].rename(columns=day_columns)
    daily.insert(1, "PAM_day", day)
    daily["PAM_date"] = pd.to_datetime(daily["PAM_date"], format="mixed").dt.normalize()

    # Use the status codes to convert clock times to 24-hour HH:MM.
    status_columns = [column for column in daily if column.endswith("_status")]
    time_columns = [column.removesuffix("_status") for column in status_columns]
    has_day_info = daily[time_columns].replace("00:00", pd.NA).notna().any(axis=1) # Remove "00:00" as a placeholder for unknown times.
    has_day_info |= daily[status_columns].isin([1, 2, 4]).any(axis=1) # 1 = AM, 2 = PM, 3 = unknown, 4 = not given
    for status_column, time_column in zip(status_columns, time_columns):
        am_pm = daily[status_column].map({1: "AM", 2: "PM"}).astype("string")
        clock_time = daily[time_column].astype("string").str.strip()
        daily[time_column] = pd.to_datetime(clock_time + " " + am_pm, format="%I:%M %p", errors="coerce").dt.strftime("%H:%M")
    # A missing stimulant time is uncertain unless the log explicitly says "not given" (4).
    daily["PAM_unknown_stimulant_time"] = False
    for med in range(1, 4):
        given = f"PAM_med{med}_time"
        stimulant = form[f"PAM_med{med}_MPH_eq"].gt(0)
        unknown = daily[f"{given}_status"].eq(3)
        daily["PAM_unknown_stimulant_time"] |= stimulant & unknown

    daily = daily.drop(columns=status_columns)

    # Omit undated slots and out-of-sequence slots with no daily observations.
    expected_date = first_date + pd.Timedelta(days=day - 1)
    keep_day = daily["PAM_date"].notna() & (daily["PAM_date"].eq(expected_date) | has_day_info)
    days.append(pd.concat([form, daily], axis=1).loc[keep_day])

pam_long = pd.concat(days, ignore_index=True)
pam_long = pam_long.dropna(subset=["Code"]).sort_values(["Code", "PAM_date"])

# Keep a separate expected onset for each stimulant dose, including onsets after midnight.
for med in range(1, 4):
    stimulant = pam_long[f"PAM_med{med}_MPH_eq"].gt(0)
    given = pam_long["PAM_date"] + pd.to_timedelta(pam_long[f"PAM_med{med}_time"] + ":00")
    lag = pd.to_timedelta(pam_long[f"PAM_med{med}_onset_minutes"].astype("Float64"), unit="m")
    pam_long[f"PAM_med{med}_expected_onset"] = (given + lag).where(stimulant).dt.strftime("%Y-%m-%d %H:%M")

# Stop if two forms contain observations for the same participant and date.
if pam_long.duplicated(["Code", "PAM_date"]).any():
    raise ValueError("The PAM workbook has duplicate participant dates.")

first_columns = ["Code", "PAM_date", "PAM_day"]
other_columns = [column for column in pam_long if column not in first_columns]
pam_long = pam_long[first_columns + other_columns]

output_path = data_dir / "PAM_Logs_MPH_eq_long.csv"
pam_long.to_csv(output_path, index=False, date_format="%Y-%m-%d")
print(f"N participant after preprocessing: {pam_long['Code'].nunique():,}")
print(f"Total number of hours of PAM data after preprocessing: {len(pam_long):,}")
print(f"Total days of PAM data after preprocessing: {pam_long.groupby('Code')['PAM_date'].nunique().sum():,}")
print(f"Total days of stimulant taking: {pam_long[pam_long['PAM_form_MPH_eq_total'] > 0].groupby('Code')['PAM_date'].nunique().sum():,}")
print(f"Saved {len(pam_long):,} participant-day rows to {output_path}")

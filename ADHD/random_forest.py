from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import export_text, plot_tree


# ======================================================================================================================
# Prepare the environment
# ======================================================================================================================
os.chdir(r'C:\Users\zuire\PycharmProjects\BCM\ADHD')

data_path = Path('Data') / 'PS_Accelerom_Rudolf.xlsx'
output_dir = Path('outputs_vand_nosurvey')
random_state = 42
n_folds = 5
n_permutation_repeats = 10
n_null_permutations = 100
n_null_permutation_repeats = 1
shap_sample_size = 1000

partial_dependence_features = [
    'TANNER_SELF_GenitalBreast',
    'Age',
    'TANNER_SELF_PubicHair',
    'Sex',
    'Date_month'
]

# partial_dependence_features = [
#     'CBCL_internal_T_SCORE',
#     'CBCL_external_T_SCORE',
#     'Group_PS',
#     'MPH_exp_runTotal_dailyAvg_PMP',
# ]

# partial_dependence_features = [
#     'Group_PS',
#     'Days_since_last_Visit',
#     'MPH_exp_runTotal_dailyAvg_PMP',
#     'MPH_exp_cumulative_dailyAvg_PMP',
# ]
partial_dependence_grid_points = 10


accelerometry_out = [
    '__in_MVPA_weighted_mean',
    'Vector_Magnitude_CPM_weighted_me',
    'Steps_Per_Minute_weighted_averag',
    'Axis_1_CPM_weighted_average',
    'Axis_2_CPM_weighted_average',
    'Axis_3_CPM_weighted_average',
]

main_pred = ['VAND_avgHyperactImpul_Score',
             'VAND_avgInattention_Score',
             'VAND_avgODD_Score',
             'VAND_avgCD_Score',
             'VAND_avgInternalizing_Score',
             'VAND_avgPerformance_Score']
#
# main_pred = ['VAND_avgHyperactImpul_Score',
#              'VAND_avgInattention_Score',
#              'VAND_avgInternalizing_Score']


survey_pred = ['SCARED_C_GAD_Score', 'SCARED_C_PanicD_Score', 'SCARED_C_SocialPhob_Score', 'SCARED_C_SchoolPhob_Score',
               'SCARED_C_SeparationAnx_Score', 'CBCL_internal_T_SCORE', 'CBCL_external_T_SCORE']

other_pred = ['Visit', 'Group_PS', 'Sex', 'Age', 'Race_Ethnicity', 'Days_since_taken_stim',
              'TANNER_SELF_PubicHair', 'TANNER_SELF_GenitalBreast', 'VITALS_Height', 'VITALS_Weight', 'VITALS_WAZ',
              'VITALS_BMIZ', 'VITALS_HAZ', 'Days_since_last_Visit', 'MPH_exp_Visit_dailyAvg_PMP',
              'Days_since_last_InPerson', 'MPH_exp_runTotal_dailyAvg_PMP', 'Days_since_V0',
              'MPH_exp_cumulative_dailyAvg_PMP', 'Date_year', 'Date_month', 'Date_day', 'Date_dayofweek']

x_cols = main_pred + survey_pred + other_pred
y_cols = accelerometry_out
# x_cols = other_pred + accelerometry_out
# y_cols = main_pred

# ======================================================================================================================
# Preprocessing
# ======================================================================================================================
# Read the data
data = pd.read_excel(data_path)
print(f'   Loaded {data.shape[0]} rows and {data.shape[1]} columns from {data_path}')
print(f"   Unique participants in Code: {data['Code'].nunique()}")

# Checking accelerometry target columns
model_data = data.dropna(subset=y_cols).copy()
print(f'   Rows before dropping missing targets: {len(data)}')
print(f'   Rows after dropping missing targets:  {len(model_data)}')

# Converting date columns into numeric columns
date_columns = model_data.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
print(f'   Date columns found: {date_columns}')

for column in date_columns:
    model_data[f'{column}_year'] = model_data[column].dt.year
    model_data[f'{column}_month'] = model_data[column].dt.month
    model_data[f'{column}_day'] = model_data[column].dt.day
    model_data[f'{column}_dayofweek'] = model_data[column].dt.dayofweek

model_data = model_data.drop(columns=date_columns)
print(f'   Data shape after date conversion: {model_data.shape}')

# Separate predictors and targets
x = model_data[x_cols]
y = model_data[y_cols]
groups = model_data['Code']
print(f'   Predictor matrix shape: {x.shape}')
print(f'   Target matrix shape:    {y.shape}')
print(f'   Visits per participant: min={groups.value_counts().min()}, max={groups.value_counts().max()}')

# Identify predictor types
categorical_columns = ['Group_PS', 'Sex', 'Race_Ethnicity']
x = x.copy()
for column in categorical_columns:
    x[column] = x[column].astype('string').astype('category')

numeric_columns = [column for column in x.columns if column not in categorical_columns]
print(f'   Numeric predictors:     {len(numeric_columns)}')
print(f'   Categorical predictors: {len(categorical_columns)}')
print(f'   Categorical columns:    {categorical_columns}')

# RF starts here
print('\n Building preprocessing and random forest pipeline...')
preprocessor = ColumnTransformer(
    transformers=[
        ('numeric', 'passthrough', numeric_columns),
        (
            'categorical',
            Pipeline([
                ('imputer', SimpleImputer(missing_values=pd.NA, strategy='constant', fill_value='Missing')),
                ('one_hot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
            ]),
            categorical_columns,
        )
    ], remainder='drop',)

model = Pipeline(
    steps=[
        ('preprocess', preprocessor),
        ('random_forest', RandomForestRegressor(
            n_estimators=1000,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
            oob_score=True,
        ))])
print('   Pipeline ready.')


print(f'\n Running {n_folds}-fold cross-validation by participant Code...')
cv = GroupKFold(n_splits=n_folds)
cv_metric_rows = []
cv_validation_prediction_tables = []
cv_oob_prediction_tables = []
cv_permutation_importance_rows = []

for fold_number, (train_index, test_index) in enumerate(cv.split(x, y, groups=groups), start=1):
    x_train = x.iloc[train_index]
    x_test = x.iloc[test_index]
    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    y_scaler = StandardScaler()
    y_train_z = pd.DataFrame(
        y_scaler.fit_transform(y_train),
        columns=y.columns,
        index=y_train.index,
    )
    y_test_z = pd.DataFrame(
        y_scaler.transform(y_test),
        columns=y.columns,
        index=y_test.index,
    )

    print(f'\n   Fold {fold_number}')
    print(f'   Training rows: {len(x_train)}')
    print(f'   Validation rows: {len(x_test)}')
    print(f'   Training participants: {groups.iloc[train_index].nunique()}')
    print(f'   Validation participants: {groups.iloc[test_index].nunique()}')
    print('   Standardized y using StandardScaler fit on the training fold.')

    train_visit_counts = groups.iloc[train_index].value_counts()
    train_weights = groups.iloc[train_index].map(lambda code: 1 / train_visit_counts[code])
    train_weights = train_weights / train_weights.mean()
    print(f'   Row weights: min={train_weights.min():.3f}, max={train_weights.max():.3f}')

    validation_visit_counts = groups.iloc[test_index].value_counts()
    validation_weights = groups.iloc[test_index].map(lambda code: 1 / validation_visit_counts[code])
    validation_weights = validation_weights / validation_weights.mean()

    fold_model = clone(model)

    fold_model.fit(x_train, y_train_z, random_forest__sample_weight=train_weights)
    predictions_z = fold_model.predict(x_test)
    predictions_z = pd.DataFrame(predictions_z, columns=y.columns, index=y_test.index)
    baseline_r2_weighted = r2_score(y_test_z, predictions_z, sample_weight=validation_weights, multioutput='uniform_average')

    for column in y.columns:
        mae = mean_absolute_error(y_test_z[column], predictions_z[column])
        mae_weighted = mean_absolute_error(y_test_z[column], predictions_z[column], sample_weight=validation_weights)
        rmse = mean_squared_error(y_test_z[column], predictions_z[column]) ** 0.5
        rmse_weighted = mean_squared_error(y_test_z[column], predictions_z[column], sample_weight=validation_weights) ** 0.5
        r2 = r2_score(y_test_z[column], predictions_z[column])
        r2_weighted = r2_score(y_test_z[column], predictions_z[column], sample_weight=validation_weights)
        cv_metric_rows.append(
            {
                'fold': fold_number,
                'metric_type': 'validation',
                'target': column,
                'mae_z': mae,
                'mae_z_weighted': mae_weighted,
                'rmse_z': rmse,
                'rmse_z_weighted': rmse_weighted,
                'r2': r2,
                'r2_weighted': r2_weighted,
            }
        )

    cv_metric_rows.append(
        {
            'fold': fold_number,
            'metric_type': 'validation',
            'target': 'overall_average',
            'mae_z': mean_absolute_error(y_test_z, predictions_z),
            'mae_z_weighted': mean_absolute_error(y_test_z, predictions_z, sample_weight=validation_weights),
            'rmse_z': mean_squared_error(y_test_z, predictions_z) ** 0.5,
            'rmse_z_weighted': mean_squared_error(y_test_z, predictions_z, sample_weight=validation_weights) ** 0.5,
            'r2': r2_score(y_test_z, predictions_z, multioutput='uniform_average'),
            'r2_weighted': r2_score(y_test_z, predictions_z, sample_weight=validation_weights, multioutput='uniform_average',
            ),
        }
    )

    fold_oob_predictions_z = fold_model.named_steps['random_forest'].oob_prediction_
    fold_oob_predictions_z = pd.DataFrame(fold_oob_predictions_z, columns=y.columns, index=y_train_z.index)

    for column in y.columns:
        mae = mean_absolute_error(y_train_z[column], fold_oob_predictions_z[column])
        mae_weighted = mean_absolute_error(y_train_z[column], fold_oob_predictions_z[column], sample_weight=train_weights)
        rmse = mean_squared_error(y_train_z[column], fold_oob_predictions_z[column]) ** 0.5
        rmse_weighted = mean_squared_error(y_train_z[column], fold_oob_predictions_z[column], sample_weight=train_weights) ** 0.5
        r2 = r2_score(y_train_z[column], fold_oob_predictions_z[column])
        r2_weighted = r2_score(y_train_z[column], fold_oob_predictions_z[column], sample_weight=train_weights)
        cv_metric_rows.append(
            {
                'fold': fold_number,
                'metric_type': 'oob',
                'target': column,
                'mae_z': mae,
                'mae_z_weighted': mae_weighted,
                'rmse_z': rmse,
                'rmse_z_weighted': rmse_weighted,
                'r2': r2,
                'r2_weighted': r2_weighted,
            }
        )

    cv_metric_rows.append(
        {
            'fold': fold_number,
            'metric_type': 'oob',
            'target': 'overall_average',
            'mae_z': mean_absolute_error(y_train_z, fold_oob_predictions_z),
            'mae_z_weighted': mean_absolute_error(y_train_z, fold_oob_predictions_z, sample_weight=train_weights),
            'rmse_z': mean_squared_error(y_train_z, fold_oob_predictions_z) ** 0.5,
            'rmse_z_weighted': mean_squared_error(y_train_z, fold_oob_predictions_z, sample_weight=train_weights) ** 0.5,
            'r2': r2_score(y_train_z, fold_oob_predictions_z, multioutput='uniform_average'),
            'r2_weighted': r2_score(y_train_z, fold_oob_predictions_z, sample_weight=train_weights, multioutput='uniform_average',
            ),
        }
    )
    print(
        '   Fold OOB R2: '
        f"{cv_metric_rows[-1]['r2']:.4f} unweighted, "
        f"{cv_metric_rows[-1]['r2_weighted']:.4f} weighted"
    )

    print(f'   Permutation importance repeats: {n_permutation_repeats}')
    for feature_number, feature_name in enumerate(x.columns):
        for repeat_number in range(1, n_permutation_repeats + 1):
            print(f'      Feature: {feature_name}, repeat {repeat_number} of {n_permutation_repeats}')
            x_test_permuted = x_test.copy()
            seed = random_state + fold_number * 10000 + feature_number * 100 + repeat_number
            x_test_permuted[feature_name] = (x_test_permuted[feature_name].sample(frac=1, random_state=seed).to_numpy())

            permuted_predictions_z = fold_model.predict(x_test_permuted)
            permuted_predictions_z = pd.DataFrame(permuted_predictions_z, columns=y.columns, index=y_test.index)
            permuted_r2_weighted = r2_score(y_test_z, permuted_predictions_z, sample_weight=validation_weights, multioutput='uniform_average')
            cv_permutation_importance_rows.append(
                {
                    'fold': fold_number,
                    'repeat': repeat_number,
                    'feature': feature_name,
                    'baseline_r2_weighted': baseline_r2_weighted,
                    'permuted_r2_weighted': permuted_r2_weighted,
                    'importance_r2_drop': baseline_r2_weighted - permuted_r2_weighted,
                }
            )

    fold_predictions = predictions_z.add_prefix('predicted_z_')
    fold_predictions.insert(0, 'Code', groups.iloc[test_index].values)
    fold_predictions.insert(0, 'fold', fold_number)
    for column in y.columns:
        fold_predictions[f'actual_z_{column}'] = y_test_z[column].values
    cv_validation_prediction_tables.append(fold_predictions)

    fold_oob_predictions = fold_oob_predictions_z.add_prefix('oob_predicted_z_')
    fold_oob_predictions.insert(0, 'Code', groups.iloc[train_index].values)
    fold_oob_predictions.insert(0, 'fold', fold_number)
    for column in y.columns:
        fold_oob_predictions[f'actual_z_{column}'] = y_train_z[column].values
    cv_oob_prediction_tables.append(fold_oob_predictions)

cv_metrics = pd.DataFrame(cv_metric_rows)
cv_validation_predictions = pd.concat(cv_validation_prediction_tables).sort_index()
cv_oob_predictions = pd.concat(cv_oob_prediction_tables).sort_index()
cv_permutation_importance = pd.DataFrame(cv_permutation_importance_rows)

print('\n Cross-validation metrics on standardized y variables...')
print(cv_metrics.to_string(index=False))

# Summary metrices
cv_summary_metrics = (cv_metrics.groupby(['metric_type', 'target'], as_index=False).agg(
    mae_z_mean=('mae_z', 'mean'),
    mae_z_sd=('mae_z', 'std'),
    mae_z_weighted_mean=('mae_z_weighted', 'mean'),
    mae_z_weighted_sd=('mae_z_weighted', 'std'),
    rmse_z_mean=('rmse_z', 'mean'),
    rmse_z_sd=('rmse_z', 'std'),
    rmse_z_weighted_mean=('rmse_z_weighted', 'mean'),
    rmse_z_weighted_sd=('rmse_z_weighted', 'std'),
    r2_mean=('r2', 'mean'),
    r2_sd=('r2', 'std'),
    r2_weighted_mean=('r2_weighted', 'mean'),
    r2_weighted_sd=('r2_weighted', 'std'))
)
print('\n Average cross-validation metrics...')
print(cv_summary_metrics.to_string(index=False))

cv_permutation_importance_summary = (
    cv_permutation_importance
    .groupby('feature', as_index=False)
    .agg(importance_r2_drop_mean=('importance_r2_drop', 'mean'),
         importance_r2_drop_sd=('importance_r2_drop', 'std'))
    .sort_values('importance_r2_drop_mean', ascending=False)
)
print('\n Cross-validation permutation importance...')
print(cv_permutation_importance_summary.head(20).to_string(index=False))

# Empirical p-values for permutation importance
print(f'\n Running {n_null_permutations} null permutations for empirical p-values...')
print('   This is slower because each null permutation refits the cross-validation models.')
print('   Null outcomes are visit-level participant blocks permuted once across the whole dataset.')
cv_permutation_importance_null_rows = []
participant_codes = groups.drop_duplicates()

for null_number in range(1, n_null_permutations + 1):
    print(f'   Null permutation {null_number} of {n_null_permutations}')

    permuted_participant_codes = participant_codes.sample(
        frac=1,
        random_state=random_state + null_number * 10000,
    )
    y_null = pd.DataFrame(index=y.index, columns=y.columns, dtype=float)
    for participant_number, (recipient_code, donor_code) in enumerate(zip(participant_codes, permuted_participant_codes)):
        recipient_index = groups[groups == recipient_code].index
        donor_block = y.loc[groups == donor_code, y.columns]
        donor_block = donor_block.sample(
            n=len(recipient_index),
            replace=len(donor_block) < len(recipient_index),
            random_state=random_state + null_number * 10000 + participant_number,
        )
        y_null.loc[recipient_index, y.columns] = donor_block.to_numpy()

    for fold_number, (train_index, test_index) in enumerate(cv.split(x, y, groups=groups), start=1):
        x_train = x.iloc[train_index]
        x_test = x.iloc[test_index]
        y_train_null = y_null.iloc[train_index]
        y_test_null = y_null.iloc[test_index]

        y_null_scaler = StandardScaler()
        y_train_null_z = pd.DataFrame(
            y_null_scaler.fit_transform(y_train_null),
            columns=y.columns,
            index=y_train_null.index,
        )
        y_test_null_z = pd.DataFrame(
            y_null_scaler.transform(y_test_null),
            columns=y.columns,
            index=y_test_null.index,
        )

        train_visit_counts = groups.iloc[train_index].value_counts()
        train_weights = groups.iloc[train_index].map(lambda code: 1 / train_visit_counts[code])
        train_weights = train_weights / train_weights.mean()

        validation_visit_counts = groups.iloc[test_index].value_counts()
        validation_weights = groups.iloc[test_index].map(lambda code: 1 / validation_visit_counts[code])
        validation_weights = validation_weights / validation_weights.mean()

        null_model = clone(model)
        null_model.fit(x_train, y_train_null_z, random_forest__sample_weight=train_weights)

        null_predictions_z = null_model.predict(x_test)
        null_predictions_z = pd.DataFrame(null_predictions_z, columns=y.columns, index=y_test_null.index)
        null_baseline_r2_weighted = r2_score(
            y_test_null_z,
            null_predictions_z,
            sample_weight=validation_weights,
            multioutput='uniform_average',
        )

        for feature_number, feature_name in enumerate(x.columns):
            for repeat_number in range(1, n_null_permutation_repeats + 1):
                x_test_permuted = x_test.copy()
                seed = (
                    random_state
                    + null_number * 1000000
                    + fold_number * 10000
                    + feature_number * 100
                    + repeat_number
                )
                x_test_permuted[feature_name] = (
                    x_test_permuted[feature_name]
                    .sample(frac=1, random_state=seed)
                    .to_numpy()
                )
                null_permuted_predictions_z = null_model.predict(x_test_permuted)
                null_permuted_predictions_z = pd.DataFrame(
                    null_permuted_predictions_z,
                    columns=y.columns,
                    index=y_test_null.index,
                )
                null_permuted_r2_weighted = r2_score(
                    y_test_null_z,
                    null_permuted_predictions_z,
                    sample_weight=validation_weights,
                    multioutput='uniform_average',
                )
                cv_permutation_importance_null_rows.append(
                    {
                        'null_permutation': null_number,
                        'fold': fold_number,
                        'repeat': repeat_number,
                        'feature': feature_name,
                        'null_baseline_r2_weighted': null_baseline_r2_weighted,
                        'null_permuted_r2_weighted': null_permuted_r2_weighted,
                        'null_importance_r2_drop': null_baseline_r2_weighted - null_permuted_r2_weighted,
                    }
                )

cv_permutation_importance_null = pd.DataFrame(cv_permutation_importance_null_rows)
cv_permutation_importance_null_summary = (
    cv_permutation_importance_null
    .groupby(['null_permutation', 'feature'], as_index=False)
    .agg(null_importance_r2_drop_mean=('null_importance_r2_drop', 'mean'))
)

empirical_p_value_rows = []
for _, observed_row in cv_permutation_importance_summary.iterrows():
    feature_name = observed_row['feature']
    observed_importance = observed_row['importance_r2_drop_mean']
    null_importances = cv_permutation_importance_null_summary.loc[
        cv_permutation_importance_null_summary['feature'] == feature_name,
        'null_importance_r2_drop_mean',
    ]
    p_value = ((null_importances >= observed_importance).sum() + 1) / (len(null_importances) + 1)
    empirical_p_value_rows.append(
        {
            'feature': feature_name,
            'importance_r2_drop_mean': observed_importance,
            'importance_r2_drop_sd': observed_row['importance_r2_drop_sd'],
            'null_importance_r2_drop_mean': null_importances.mean(),
            'null_importance_r2_drop_sd': null_importances.std(),
            'empirical_p_value': p_value,
            'n_null_permutations': len(null_importances),
        }
    )

cv_permutation_importance_with_p_values = (
    pd.DataFrame(empirical_p_value_rows)
    .sort_values(['empirical_p_value', 'importance_r2_drop_mean'], ascending=[True, False])
)

print('\n Cross-validation permutation importance with empirical p-values...')
print(cv_permutation_importance_with_p_values.head(20).to_string(index=False))

# Train the final model
print('\nTraining final model on all rows with standardized y...')
y_scaler_final = StandardScaler()
y_z = pd.DataFrame(
    y_scaler_final.fit_transform(y),
    columns=y.columns,
    index=y.index,
)
visit_counts = groups.value_counts()
row_weights = groups.map(lambda code: 1 / visit_counts[code])
row_weights = row_weights / row_weights.mean()
model.fit(x, y_z, random_forest__sample_weight=row_weights)
print('   Final model training complete.')
print(f'   Final row weights: min={row_weights.min():.3f}, max={row_weights.max():.3f}')

final_training_predictions_z = model.predict(x)
final_training_predictions_z = pd.DataFrame(final_training_predictions_z, columns=y.columns, index=y.index)

final_training_metric_rows = []
for column in y.columns:
    mae = mean_absolute_error(y_z[column], final_training_predictions_z[column])
    mae_weighted = mean_absolute_error(y_z[column], final_training_predictions_z[column], sample_weight=row_weights)
    rmse = mean_squared_error(y_z[column], final_training_predictions_z[column]) ** 0.5
    rmse_weighted = mean_squared_error(
        y_z[column],
        final_training_predictions_z[column],
        sample_weight=row_weights,
    ) ** 0.5
    r2 = r2_score(y_z[column], final_training_predictions_z[column])
    r2_weighted = r2_score(y_z[column], final_training_predictions_z[column], sample_weight=row_weights)
    final_training_metric_rows.append(
        {
            'target': column,
            'mae_z': mae,
            'mae_z_weighted': mae_weighted,
            'rmse_z': rmse,
            'rmse_z_weighted': rmse_weighted,
            'r2': r2,
            'r2_weighted': r2_weighted,
        }
    )

final_training_metric_rows.append(
    {
        'target': 'overall_average',
        'mae_z': mean_absolute_error(y_z, final_training_predictions_z),
        'mae_z_weighted': mean_absolute_error(y_z, final_training_predictions_z, sample_weight=row_weights),
        'rmse_z': mean_squared_error(y_z, final_training_predictions_z) ** 0.5,
        'rmse_z_weighted': mean_squared_error(y_z, final_training_predictions_z, sample_weight=row_weights) ** 0.5,
        'r2': r2_score(y_z, final_training_predictions_z, multioutput='uniform_average'),
        'r2_weighted': r2_score(y_z, final_training_predictions_z, sample_weight=row_weights, multioutput='uniform_average'),
    }
)
final_training_metrics = pd.DataFrame(final_training_metric_rows)
print('\n Final model metrics on all training rows...')
print(final_training_metrics.to_string(index=False))

final_oob_predictions_z = model.named_steps['random_forest'].oob_prediction_
final_oob_predictions_z = pd.DataFrame(final_oob_predictions_z, columns=y.columns, index=y.index)

final_oob_metric_rows = []
for column in y.columns:
    mae = mean_absolute_error(y_z[column], final_oob_predictions_z[column])
    mae_weighted = mean_absolute_error(y_z[column], final_oob_predictions_z[column], sample_weight=row_weights)
    rmse = mean_squared_error(y_z[column], final_oob_predictions_z[column]) ** 0.5
    rmse_weighted = mean_squared_error(y_z[column], final_oob_predictions_z[column], sample_weight=row_weights) ** 0.5
    r2 = r2_score(y_z[column], final_oob_predictions_z[column])
    r2_weighted = r2_score(y_z[column], final_oob_predictions_z[column], sample_weight=row_weights)
    final_oob_metric_rows.append(
        {
            'target': column,
            'mae_z': mae,
            'mae_z_weighted': mae_weighted,
            'rmse_z': rmse,
            'rmse_z_weighted': rmse_weighted,
            'r2': r2,
            'r2_weighted': r2_weighted,
        }
    )

final_oob_metric_rows.append(
    {
        'target': 'overall_average',
        'mae_z': mean_absolute_error(y_z, final_oob_predictions_z),
        'mae_z_weighted': mean_absolute_error(y_z, final_oob_predictions_z, sample_weight=row_weights),
        'rmse_z': mean_squared_error(y_z, final_oob_predictions_z) ** 0.5,
        'rmse_z_weighted': mean_squared_error(y_z, final_oob_predictions_z, sample_weight=row_weights) ** 0.5,
        'r2': r2_score(y_z, final_oob_predictions_z, multioutput='uniform_average'),
        'r2_weighted': r2_score(y_z, final_oob_predictions_z, sample_weight=row_weights, multioutput='uniform_average'),
    }
)
final_oob_metrics = pd.DataFrame(final_oob_metric_rows)
print('\n Final model OOB metrics...')
print(final_oob_metrics.to_string(index=False))
print(f"   sklearn OOB R2, unweighted: {model.named_steps['random_forest'].oob_score_:.4f}")
print(
    '   Final model OOB R2, weighted: '
    f"{final_oob_metrics.loc[final_oob_metrics['target'] == 'overall_average', 'r2_weighted'].iloc[0]:.4f}"
)

feature_names = model.named_steps['preprocess'].get_feature_names_out()
forest_importances = model.named_steps['random_forest'].feature_importances_

mdi_feature_importance = (pd.DataFrame({'transformed_feature': feature_names, 'importance': forest_importances}).
                          sort_values('importance', ascending=False))

original_feature_names = []
for transformed_feature in mdi_feature_importance['transformed_feature']:
    transformer_name, feature_name = transformed_feature.split('__', 1)
    if transformer_name == 'numeric':
        original_feature_names.append(feature_name)
    elif transformer_name == 'categorical':
        matched_column = feature_name
        for categorical_column in categorical_columns:
            if feature_name == categorical_column or feature_name.startswith(f'{categorical_column}_'):
                matched_column = categorical_column
                break
        original_feature_names.append(matched_column)
    else:
        original_feature_names.append(feature_name)

mdi_feature_importance['original_feature'] = original_feature_names
mdi_predictor_importance = (
    mdi_feature_importance
    .groupby('original_feature', as_index=False)
    .agg(importance=('importance', 'sum'))
    .sort_values('importance', ascending=False)
)

print('\n Random forest impurity importance by predictor...')
print(mdi_predictor_importance.head(20).to_string(index=False))

print('\n Calculating SHAP values for the final random forest model...')
shap_sample = x.sample(n=min(shap_sample_size, len(x)), random_state=random_state)
shap_sample_codes = groups.loc[shap_sample.index]
shap_x = model.named_steps['preprocess'].transform(shap_sample)
shap_x = pd.DataFrame(shap_x, columns=feature_names, index=shap_sample.index)

shap_original_feature_names = []
for transformed_feature in feature_names:
    transformer_name, feature_name = transformed_feature.split('__', 1)
    if transformer_name == 'numeric':
        shap_original_feature_names.append(feature_name)
    elif transformer_name == 'categorical':
        matched_column = feature_name
        for categorical_column in categorical_columns:
            if feature_name == categorical_column or feature_name.startswith(f'{categorical_column}_'):
                matched_column = categorical_column
                break
        shap_original_feature_names.append(matched_column)
    else:
        shap_original_feature_names.append(feature_name)

shap_explainer = shap.TreeExplainer(model.named_steps['random_forest'])
shap_values_raw = shap_explainer.shap_values(shap_x)
shap_values_array = np.asarray(shap_values_raw)

if isinstance(shap_values_raw, list):
    shap_values_by_target = shap_values_raw
elif shap_values_array.ndim == 3 and shap_values_array.shape[2] == len(y_cols):
    shap_values_by_target = [shap_values_array[:, :, target_number] for target_number in range(len(y_cols))]
elif shap_values_array.ndim == 3 and shap_values_array.shape[0] == len(y_cols):
    shap_values_by_target = [shap_values_array[target_number, :, :] for target_number in range(len(y_cols))]
else:
    raise ValueError(f'Unexpected SHAP values shape: {shap_values_array.shape}')

shap_feature_rows = []
shap_sample_tables = []
for target_number, target in enumerate(y_cols):
    target_shap_values = np.asarray(shap_values_by_target[target_number])
    for feature_number, transformed_feature in enumerate(feature_names):
        shap_feature_rows.append(
            {
                'target': target,
                'transformed_feature': transformed_feature,
                'original_feature': shap_original_feature_names[feature_number],
                'mean_abs_shap': np.abs(target_shap_values[:, feature_number]).mean(),
                'mean_shap': target_shap_values[:, feature_number].mean(),
            }
        )

    target_shap_table = pd.DataFrame(
        target_shap_values,
        columns=[f'shap_{feature_name}' for feature_name in feature_names],
        index=shap_sample.index,
    )
    target_shap_table.insert(0, 'Code', shap_sample_codes.values)
    target_shap_table.insert(0, 'target', target)
    shap_sample_tables.append(target_shap_table)

shap_feature_importance = pd.DataFrame(shap_feature_rows)
shap_predictor_importance = (
    shap_feature_importance
    .groupby(['target', 'original_feature'], as_index=False)
    .agg(mean_abs_shap=('mean_abs_shap', 'sum'),
         mean_shap=('mean_shap', 'sum'))
    .sort_values(['target', 'mean_abs_shap'], ascending=[True, False])
)
shap_predictor_importance_overall = (
    shap_predictor_importance
    .groupby('original_feature', as_index=False)
    .agg(mean_abs_shap=('mean_abs_shap', 'mean'),
         mean_shap=('mean_shap', 'mean'))
    .sort_values('mean_abs_shap', ascending=False)
)
shap_values_sample = pd.concat(shap_sample_tables)

shap_contribution_rows = []
for target_number, target in enumerate(y_cols):
    target_shap_values = np.asarray(shap_values_by_target[target_number])
    for feature_name in partial_dependence_features:
        transformed_feature_numbers = [
            feature_number
            for feature_number, original_feature in enumerate(shap_original_feature_names)
            if original_feature == feature_name
        ]
        feature_contributions = target_shap_values[:, transformed_feature_numbers].sum(axis=1)
        for sample_number, sample_index in enumerate(shap_sample.index):
            shap_contribution_rows.append(
                {
                    'row_index': sample_index,
                    'Code': shap_sample_codes.loc[sample_index],
                    'feature': feature_name,
                    'feature_value': shap_sample.loc[sample_index, feature_name],
                    'target': target,
                    'shap_contribution_z': feature_contributions[sample_number],
                }
            )

shap_contributions = pd.DataFrame(shap_contribution_rows)
shap_contributions_overall = (
    shap_contributions
    .groupby(['row_index', 'Code', 'feature', 'feature_value'], as_index=False)
    .agg(mean_shap_contribution_z=('shap_contribution_z', 'mean'),
         mean_abs_shap_contribution_z=('shap_contribution_z', lambda values: np.abs(values).mean()))
)

print(f'   SHAP sample rows: {len(shap_sample)}')
print('\n SHAP importance by predictor, averaged across outcomes...')
print(shap_predictor_importance_overall.head(20).to_string(index=False))
print('\n SHAP contribution examples, averaged across outcomes...')
print(shap_contributions_overall.head(20).to_string(index=False))

print('\n Calculating partial dependence from the final random forest model...')
partial_dependence_rows = []
for feature_name in partial_dependence_features:
    if feature_name in categorical_columns:
        grid_values = [value for value in x[feature_name].cat.categories if pd.notna(value)]
    else:
        observed_values = np.sort(x[feature_name].dropna().unique())
        if len(observed_values) <= partial_dependence_grid_points:
            grid_values = observed_values
        else:
            grid_values = np.unique(
                np.quantile(
                    observed_values,
                    np.linspace(0, 1, partial_dependence_grid_points),
                )
            )

    for grid_value in grid_values:
        x_partial = x.copy()
        x_partial[feature_name] = grid_value

        predicted_z = model.predict(x_partial)
        predicted_original = y_scaler_final.inverse_transform(predicted_z)

        mean_predicted_z = np.average(predicted_z, axis=0, weights=row_weights)
        mean_predicted_original = np.average(predicted_original, axis=0, weights=row_weights)

        for outcome_number, outcome in enumerate(y_cols):
            partial_dependence_rows.append(
                {
                    'feature': feature_name,
                    'feature_value': grid_value,
                    'target': outcome,
                    'mean_predicted_z': mean_predicted_z[outcome_number],
                    'mean_predicted_original_units': mean_predicted_original[outcome_number],
                }
            )

partial_dependence = pd.DataFrame(partial_dependence_rows)
print('\n Partial dependence, first rows...')
print(partial_dependence.head(30).to_string(index=False))

top_mdi_predictors = mdi_predictor_importance.head(20).sort_values('importance')
mdi_figure = plt.figure(figsize=(10, 8))
plt.barh(top_mdi_predictors['original_feature'], top_mdi_predictors['importance'])
plt.xlabel('Mean decrease in impurity importance')
plt.title('Random forest feature importance')
plt.tight_layout()

top_permutation_predictors = cv_permutation_importance_summary.head(20).sort_values('importance_r2_drop_mean')
permutation_figure = plt.figure(figsize=(10, 8))
plt.barh(top_permutation_predictors['feature'], top_permutation_predictors['importance_r2_drop_mean'])
plt.xlabel('Weighted validation R2 drop after permutation')
plt.title('Cross-validation permutation importance')
plt.tight_layout()

top_shap_predictors = shap_predictor_importance_overall.head(20).sort_values('mean_abs_shap')
shap_figure = plt.figure(figsize=(10, 8))
plt.barh(top_shap_predictors['original_feature'], top_shap_predictors['mean_abs_shap'])
plt.xlabel('Mean absolute SHAP value')
plt.title('Random forest SHAP importance')
plt.tight_layout()

partial_dependence_figures = {}
partial_dependence_original_unit_figures = {}
for feature_name in partial_dependence_features:
    feature_partial_dependence = partial_dependence.loc[partial_dependence['feature'] == feature_name].copy()
    partial_dependence_figure = plt.figure(figsize=(10, 7))
    for outcome in y_cols:
        outcome_partial_dependence = feature_partial_dependence.loc[
            feature_partial_dependence['target'] == outcome
        ].copy()
        plt.plot(
            outcome_partial_dependence['feature_value'],
            outcome_partial_dependence['mean_predicted_z'],
            marker='o',
            label=outcome,
        )
    plt.xlabel(feature_name)
    plt.ylabel('Mean predicted Vanderbilt variables, z-score')
    plt.title(f'Partial dependence: {feature_name}')
    plt.legend(fontsize=7)
    plt.tight_layout()
    partial_dependence_figures[feature_name] = partial_dependence_figure

    partial_dependence_original_unit_figure, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    axes = axes.ravel()
    for outcome_number, outcome in enumerate(y_cols):
        outcome_partial_dependence = feature_partial_dependence.loc[
            feature_partial_dependence['target'] == outcome
        ].copy()
        axes[outcome_number].plot(
            outcome_partial_dependence['feature_value'],
            outcome_partial_dependence['mean_predicted_original_units'],
            marker='o',
        )
        axes[outcome_number].set_title(outcome, fontsize=9)
        axes[outcome_number].set_xlabel(feature_name)
        axes[outcome_number].set_ylabel('Predicted original units')
    partial_dependence_original_unit_figure.suptitle(f'Partial dependence in original units: {feature_name}')
    partial_dependence_original_unit_figure.tight_layout()
    partial_dependence_original_unit_figures[feature_name] = partial_dependence_original_unit_figure

shap_contribution_figures = {}
for feature_name in partial_dependence_features:
    feature_contributions = shap_contributions_overall.loc[
        shap_contributions_overall['feature'] == feature_name
    ].copy()
    shap_contribution_figure = plt.figure(figsize=(9, 6))
    plt.scatter(
        feature_contributions['feature_value'],
        feature_contributions['mean_shap_contribution_z'],
        alpha=0.65,
    )
    plt.axhline(0, color='black', linewidth=1)
    plt.xlabel(feature_name)
    plt.ylabel('Mean SHAP contribution across outcomes, z-score')
    plt.title(f'SHAP contribution: {feature_name}')
    plt.tight_layout()
    shap_contribution_figures[feature_name] = shap_contribution_figure


print('\n Saving outputs...')
output_dir.mkdir(exist_ok=True)
cv_metrics.to_csv(output_dir / 'random_forest_cv_metrics_by_fold.csv', index=False)
cv_summary_metrics.to_csv(output_dir / 'random_forest_cv_metrics_summary.csv', index=False)
final_training_metrics.to_csv(output_dir / 'random_forest_final_model_metrics.csv', index=False)
final_oob_metrics.to_csv(output_dir / 'random_forest_oob_metrics.csv', index=False)
cv_validation_predictions.to_csv(output_dir / 'random_forest_cv_predictions.csv', index=True)
cv_oob_predictions.to_csv(output_dir / 'random_forest_cv_oob_predictions.csv', index=True)
final_training_predictions_z.to_csv(output_dir / 'random_forest_final_model_predictions.csv', index=True)
final_oob_predictions_z.to_csv(output_dir / 'random_forest_oob_predictions.csv', index=True)
mdi_feature_importance.to_csv(output_dir / 'random_forest_mdi_feature_importance_transformed.csv', index=False)
mdi_predictor_importance.to_csv(output_dir / 'random_forest_mdi_feature_importance_by_predictor.csv', index=False)
cv_permutation_importance.to_csv(output_dir / 'random_forest_cv_permutation_importance_by_repeat.csv', index=False)
cv_permutation_importance_summary.to_csv(output_dir / 'random_forest_cv_permutation_importance_summary.csv', index=False)
cv_permutation_importance_null.to_csv(output_dir / 'random_forest_cv_permutation_importance_null_distribution.csv', index=False)
cv_permutation_importance_null_summary.to_csv(output_dir / 'random_forest_cv_permutation_importance_null_summary.csv', index=False)
cv_permutation_importance_with_p_values.to_csv(output_dir / 'random_forest_cv_permutation_importance_p_values.csv', index=False)
shap_feature_importance.to_csv(output_dir / 'random_forest_shap_feature_importance_transformed.csv', index=False)
shap_predictor_importance.to_csv(output_dir / 'random_forest_shap_feature_importance_by_predictor.csv', index=False)
shap_predictor_importance_overall.to_csv(output_dir / 'random_forest_shap_feature_importance_overall.csv', index=False)
shap_values_sample.to_csv(output_dir / 'random_forest_shap_values_sample.csv', index=True)
shap_contributions.to_csv(output_dir / 'random_forest_shap_contributions.csv', index=False)
shap_contributions_overall.to_csv(output_dir / 'random_forest_shap_contributions_overall.csv', index=False)
partial_dependence.to_csv(output_dir / 'random_forest_partial_dependence.csv', index=False)
mdi_figure.savefig(output_dir / 'random_forest_mdi_feature_importance_top20.png', dpi=200)
permutation_figure.savefig(output_dir / 'random_forest_cv_permutation_importance_top20.png', dpi=200)
shap_figure.savefig(output_dir / 'random_forest_shap_feature_importance_top20.png', dpi=200)
for feature_name, partial_dependence_figure in partial_dependence_figures.items():
    safe_feature_name = feature_name.replace('/', '_').replace('\\', '_')
    partial_dependence_figure.savefig(output_dir / f'random_forest_partial_dependence_{safe_feature_name}.png', dpi=200)
for feature_name, partial_dependence_original_unit_figure in partial_dependence_original_unit_figures.items():
    safe_feature_name = feature_name.replace('/', '_').replace('\\', '_')
    partial_dependence_original_unit_figure.savefig(
        output_dir / f'random_forest_partial_dependence_original_units_{safe_feature_name}.png', dpi=200
    )
for feature_name, shap_contribution_figure in shap_contribution_figures.items():
    safe_feature_name = feature_name.replace('/', '_').replace('\\', '_')
    shap_contribution_figure.savefig(output_dir / f'random_forest_shap_contribution_{safe_feature_name}.png', dpi=200)

pd.DataFrame({'target': y_cols, 'mean': y_scaler_final.mean_, 'sd': y_scaler_final.scale_}).to_csv(
    output_dir / 'random_forest_y_standardization.csv', index=False)

pd.DataFrame({'Code': groups.values, 'row_weight': row_weights.values}, index=model_data.index).to_csv(
    output_dir / 'random_forest_row_weights.csv', index=True)

joblib.dump(model, output_dir / 'random_forest_accelerometry_model.joblib')

print('\nDone.')

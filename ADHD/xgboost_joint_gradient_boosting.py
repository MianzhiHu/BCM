from pathlib import Path
import os
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


# ======================================================================================================================
# Prepare the environment
# ======================================================================================================================
os.chdir(r'C:\Users\zuire\PycharmProjects\BCM\ADHD')

data_path = Path('Data') / 'PS_Accelerom_Rudolf.xlsx'
output_dir = Path('outputs')
random_state = 42
n_folds = 5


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

survey_pred = ['SCARED_C_GAD_Score', 'SCARED_C_PanicD_Score', 'SCARED_C_SocialPhob_Score', 'SCARED_C_SchoolPhob_Score',
               'SCARED_C_SeparationAnx_Score', 'CBCL_internal_T_SCORE', 'CBCL_external_T_SCORE']

other_pred = ['Visit', 'Group_PS', 'Sex', 'Age', 'Race_Ethnicity', 'Days_since_taken_stim',
              'TANNER_SELF_PubicHair', 'TANNER_SELF_GenitalBreast', 'VITALS_Height', 'VITALS_Weight', 'VITALS_WAZ',
              'VITALS_BMIZ', 'VITALS_HAZ', 'Days_since_last_Visit', 'MPH_exp_Visit_dailyAvg_PMP',
              'Days_since_last_InPerson', 'MPH_exp_runTotal_dailyAvg_PMP', 'Days_since_V0',
              'MPH_exp_cumulative_dailyAvg_PMP', 'Date_year', 'Date_month', 'Date_day', 'Date_dayofweek']


# ======================================================================================================================
# Preprocessing
# ======================================================================================================================
data = pd.read_excel(data_path)
print(f'   Loaded {data.shape[0]} rows and {data.shape[1]} columns from {data_path}')
print(f"   Unique participants in Code: {data['Code'].nunique()}")

model_data = data.dropna(subset=accelerometry_out).copy()
print(f'   Rows before dropping missing targets: {len(data)}')
print(f'   Rows after dropping missing targets:  {len(model_data)}')

date_columns = model_data.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
print(f'   Date columns found: {date_columns}')

for column in date_columns:
    model_data[f'{column}_year'] = model_data[column].dt.year
    model_data[f'{column}_month'] = model_data[column].dt.month
    model_data[f'{column}_day'] = model_data[column].dt.day
    model_data[f'{column}_dayofweek'] = model_data[column].dt.dayofweek

model_data = model_data.drop(columns=date_columns)
print(f'   Data shape after date conversion: {model_data.shape}')

x = model_data[main_pred + survey_pred + other_pred]
y = model_data[accelerometry_out]
groups = model_data['Code']
print(f'   Predictor matrix shape: {x.shape}')
print(f'   Target matrix shape:    {y.shape}')
print(f'   Visits per participant: min={groups.value_counts().min()}, max={groups.value_counts().max()}')

categorical_columns = ['Group_PS', 'Sex', 'Race_Ethnicity']
x = x.copy()
for column in categorical_columns:
    x[column] = x[column].astype('string').astype('category')

numeric_columns = [column for column in x.columns if column not in categorical_columns]
print(f'   Numeric predictors:     {len(numeric_columns)}')
print(f'   Categorical predictors: {len(categorical_columns)}')
print(f'   Categorical columns:    {categorical_columns}')


# ======================================================================================================================
# Joint multi-output XGBoost model
# ======================================================================================================================
print('\n Building preprocessing and joint multi-output XGBoost pipeline...')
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
    ],
    remainder='drop',
)

joint_xgboost = XGBRegressor(
    objective='reg:squarederror',
    tree_method='hist',
    multi_strategy='multi_output_tree',
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=3,
    min_child_weight=10,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    random_state=random_state,
    n_jobs=-1,
)

model = Pipeline(
    steps=[
        ('preprocess', preprocessor),
        ('joint_xgboost', joint_xgboost)
    ]
)
print('   Pipeline ready.')
print('   This is a true joint multi-output boosted-tree model, not six independent regressors.')


# ======================================================================================================================
# Grouped cross-validation
# ======================================================================================================================
print(f'\n Running {n_folds}-fold cross-validation by participant Code...')
cv = GroupKFold(n_splits=n_folds)
cv_metric_rows = []
cv_prediction_tables = []

for fold_number, (train_index, test_index) in enumerate(cv.split(x, y, groups=groups), start=1):
    x_train = x.iloc[train_index]
    x_test = x.iloc[test_index]
    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    y_scaler = StandardScaler()
    y_train_z = pd.DataFrame(y_scaler.fit_transform(y_train), columns=accelerometry_out, index=y_train.index)
    y_test_z = pd.DataFrame(y_scaler.transform(y_test), columns=accelerometry_out, index=y_test.index)

    train_visit_counts = groups.iloc[train_index].value_counts()
    train_weights = groups.iloc[train_index].map(lambda code: 1 / train_visit_counts[code])
    train_weights = train_weights / train_weights.mean()

    validation_visit_counts = groups.iloc[test_index].value_counts()
    validation_weights = groups.iloc[test_index].map(lambda code: 1 / validation_visit_counts[code])
    validation_weights = validation_weights / validation_weights.mean()

    print(f'\n   Fold {fold_number}')
    print(f'   Training rows: {len(x_train)}')
    print(f'   Validation rows: {len(x_test)}')
    print(f'   Training participants: {groups.iloc[train_index].nunique()}')
    print(f'   Validation participants: {groups.iloc[test_index].nunique()}')
    print(f'   Training row weights: min={train_weights.min():.3f}, max={train_weights.max():.3f}')

    fold_model = clone(model)
    fold_model.fit(x_train, y_train_z, joint_xgboost__sample_weight=train_weights)
    predictions_z = fold_model.predict(x_test)
    predictions_z = pd.DataFrame(predictions_z, columns=accelerometry_out, index=y_test.index)

    for column in accelerometry_out:
        mae = mean_absolute_error(y_test_z[column], predictions_z[column])
        mae_weighted = mean_absolute_error(y_test_z[column], predictions_z[column], sample_weight=validation_weights)
        rmse = mean_squared_error(y_test_z[column], predictions_z[column]) ** 0.5
        rmse_weighted = mean_squared_error(
            y_test_z[column],
            predictions_z[column],
            sample_weight=validation_weights,
        ) ** 0.5
        r2 = r2_score(y_test_z[column], predictions_z[column])
        r2_weighted = r2_score(y_test_z[column], predictions_z[column], sample_weight=validation_weights)

        cv_metric_rows.append(
            {
                'fold': fold_number,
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
            'target': 'overall_average',
            'mae_z': mean_absolute_error(y_test_z, predictions_z),
            'mae_z_weighted': mean_absolute_error(y_test_z, predictions_z, sample_weight=validation_weights),
            'rmse_z': mean_squared_error(y_test_z, predictions_z) ** 0.5,
            'rmse_z_weighted': mean_squared_error(
                y_test_z,
                predictions_z,
                sample_weight=validation_weights,
            ) ** 0.5,
            'r2': r2_score(y_test_z, predictions_z, multioutput='uniform_average'),
            'r2_weighted': r2_score(
                y_test_z,
                predictions_z,
                sample_weight=validation_weights,
                multioutput='uniform_average',
            ),
        }
    )
    print(
        '   Validation R2: '
        f"{cv_metric_rows[-1]['r2']:.4f} unweighted, "
        f"{cv_metric_rows[-1]['r2_weighted']:.4f} weighted"
    )

    fold_predictions = predictions_z.add_prefix('predicted_z_')
    fold_predictions.insert(0, 'Code', groups.iloc[test_index].values)
    fold_predictions.insert(0, 'fold', fold_number)
    for column in accelerometry_out:
        fold_predictions[f'actual_z_{column}'] = y_test_z[column].values
    cv_prediction_tables.append(fold_predictions)

cv_metrics = pd.DataFrame(cv_metric_rows)
cv_predictions = pd.concat(cv_prediction_tables).sort_index()

print('\n Cross-validation metrics on standardized y variables...')
print(cv_metrics.to_string(index=False))

cv_summary_metrics = (cv_metrics.groupby('target', as_index=False).agg(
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


# ======================================================================================================================
# Final model
# ======================================================================================================================
print('\nTraining final model on all rows with standardized y...')
y_scaler_final = StandardScaler()
y_z = pd.DataFrame(y_scaler_final.fit_transform(y), columns=accelerometry_out, index=y.index)

visit_counts = groups.value_counts()
row_weights = groups.map(lambda code: 1 / visit_counts[code])
row_weights = row_weights / row_weights.mean()

model.fit(x, y_z, joint_xgboost__sample_weight=row_weights)
print('   Final model training complete.')
print(f'   Final row weights: min={row_weights.min():.3f}, max={row_weights.max():.3f}')

final_predictions_z = model.predict(x)
final_predictions_z = pd.DataFrame(final_predictions_z, columns=accelerometry_out, index=y.index)

final_metric_rows = []
for column in accelerometry_out:
    mae = mean_absolute_error(y_z[column], final_predictions_z[column])
    mae_weighted = mean_absolute_error(y_z[column], final_predictions_z[column], sample_weight=row_weights)
    rmse = mean_squared_error(y_z[column], final_predictions_z[column]) ** 0.5
    rmse_weighted = mean_squared_error(y_z[column], final_predictions_z[column], sample_weight=row_weights) ** 0.5
    r2 = r2_score(y_z[column], final_predictions_z[column])
    r2_weighted = r2_score(y_z[column], final_predictions_z[column], sample_weight=row_weights)

    final_metric_rows.append(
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

final_metric_rows.append(
    {
        'target': 'overall_average',
        'mae_z': mean_absolute_error(y_z, final_predictions_z),
        'mae_z_weighted': mean_absolute_error(y_z, final_predictions_z, sample_weight=row_weights),
        'rmse_z': mean_squared_error(y_z, final_predictions_z) ** 0.5,
        'rmse_z_weighted': mean_squared_error(y_z, final_predictions_z, sample_weight=row_weights) ** 0.5,
        'r2': r2_score(y_z, final_predictions_z, multioutput='uniform_average'),
        'r2_weighted': r2_score(
            y_z,
            final_predictions_z,
            sample_weight=row_weights,
            multioutput='uniform_average',
        ),
    }
)
final_metrics = pd.DataFrame(final_metric_rows)
print('\n Final model metrics on all training rows...')
print(final_metrics.to_string(index=False))


# ======================================================================================================================
# Save outputs
# ======================================================================================================================
print('\n Saving outputs...')
output_dir.mkdir(exist_ok=True)
cv_metrics_path = output_dir / 'xgboost_joint_cv_metrics_by_fold.csv'
cv_summary_metrics_path = output_dir / 'xgboost_joint_cv_metrics_summary.csv'
cv_predictions_path = output_dir / 'xgboost_joint_cv_predictions.csv'
final_metrics_path = output_dir / 'xgboost_joint_final_model_metrics.csv'
final_predictions_path = output_dir / 'xgboost_joint_final_model_predictions.csv'
y_standardization_path = output_dir / 'xgboost_joint_y_standardization.csv'
row_weights_path = output_dir / 'xgboost_joint_row_weights.csv'
model_path = output_dir / 'xgboost_joint_accelerometry_model.joblib'

cv_metrics.to_csv(cv_metrics_path, index=False)
cv_summary_metrics.to_csv(cv_summary_metrics_path, index=False)
cv_predictions.to_csv(cv_predictions_path, index=True)
final_metrics.to_csv(final_metrics_path, index=False)
final_predictions_z.to_csv(final_predictions_path, index=True)
pd.DataFrame(
    {
        'target': accelerometry_out,
        'mean': y_scaler_final.mean_,
        'sd': y_scaler_final.scale_,
    }
).to_csv(
    y_standardization_path,
    index=False,
)
pd.DataFrame({'Code': groups.values, 'row_weight': row_weights.values}, index=model_data.index).to_csv(
    row_weights_path,
    index=True,
)
joblib.dump(model, model_path)

print(f'   CV fold metrics saved to: {cv_metrics_path}')
print(f'   CV summary saved to:      {cv_summary_metrics_path}')
print(f'   CV predictions saved to:  {cv_predictions_path}')
print(f'   Final metrics saved to:   {final_metrics_path}')
print(f'   Final predictions saved to: {final_predictions_path}')
print(f'   Y scaling saved to:       {y_standardization_path}')
print(f'   Row weights saved to:     {row_weights_path}')
print(f'   Final model saved to:     {model_path}')
print('\nDone.')

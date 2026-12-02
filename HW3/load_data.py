import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
base = str(Path(__file__).resolve().parents[1] / "data" / "b2ai-voice-pediatric" / "1.1.0")

features = pd.read_csv(
    base + "/features/static_features.tsv",
    sep="\t"
)

medical = pd.read_csv(
    base + "/phenotype/pediatric/pediatric_medical_conditions.tsv",
    sep="\t"
)

print("Features shape:", features.shape)
print("Medical shape:", medical.shape)

picture14 = features[features["task_name"] == "picture-14"]

medical_valid = medical[medical["peds_mc_a_therapy"].isin(["Yes", "No"])]

medical_valid = medical_valid.sort_values(
    by=["participant_id", "peds_mc_completed_at"],
    na_position="last"
)

medical_valid = medical_valid.drop_duplicates(
    subset="participant_id",
    keep="first"
)

working_data = pd.merge(
    picture14,

    medical_valid,
    on="participant_id",
    how="inner"
)

print("Working data shape:", working_data.shape)

print("Target counts:")
print(working_data["peds_mc_a_therapy"].value_counts())

print("Unique participants:", working_data["participant_id"].nunique())

print("\nPicture-14 rows:", len(picture14))
print("Picture-14 unique participants:", picture14["participant_id"].nunique())

print("\nMedical valid rows:", len(medical_valid))
print("Medical valid unique participants:", medical_valid["participant_id"].nunique())

duplicates = working_data[
    working_data.duplicated("participant_id", keep=False)
]

print("\nDuplicated participant after merge:")
print(duplicates[["participant_id", "peds_mc_a_therapy"]])

medical_dups = medical_valid[
    medical_valid.duplicated("participant_id", keep=False)
]

print("\nDuplicated participants in medical data:")
print(
    medical_dups[
        [
            "participant_id",
            "peds_mc_session_id",
            "peds_mc_completed_at",
            "peds_mc_a_therapy"
        ]
    ].sort_values("participant_id")
)


y = working_data["peds_mc_a_therapy"]
print(y.shape)
print(y.value_counts())



feature_columns = [
    col for col in features.columns
    if col not in ["participant_id", "session_id", "task_name", "transcription"]
]

X = working_data[feature_columns]

print(X.shape)
print(X.columns[:10])

print("\nColumns with missing values:")
print(X.isnull().sum()[X.isnull().sum() > 0])


X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)
print("Train:", X_train.shape, y_train.shape)
print("Temporary:", X_temp.shape, y_temp.shape)
print(y_train.value_counts())
print(y_temp.value_counts())

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    stratify=y_temp,
    random_state=42
)

print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

print(y_val.value_counts())
print(y_test.value_counts())

imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)

X_val_imputed = imputer.transform(X_val)

X_test_imputed = imputer.transform(X_test)

print("Imputed train shape:", X_train_imputed.shape)
print("Imputed validation shape:", X_val_imputed.shape)
print("Imputed test shape:", X_test_imputed.shape)

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train_imputed, y_train)

y_val_pred = rf_model.predict(X_val_imputed)
accuracy = accuracy_score(y_val, y_val_pred)
print("Validation accuracy:", accuracy)
print("Validation predictions:")
print(pd.Series(y_val_pred).value_counts())


cm = confusion_matrix(y_val, y_val_pred, labels=["No", "Yes"])

print("Validation confusion matrix:")
print(cm)


rf_balanced = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

rf_balanced.fit(X_train_imputed, y_train)

y_val_pred_balanced = rf_balanced.predict(X_val_imputed)

balanced_accuracy = accuracy_score(y_val, y_val_pred_balanced)

print("Balanced RF validation accuracy:", balanced_accuracy)

print("Balanced RF validation predictions:")
print(pd.Series(y_val_pred_balanced).value_counts())

cm_balanced = confusion_matrix(
    y_val,
    y_val_pred_balanced,
    labels=["No", "Yes"]
)

print("Balanced RF validation confusion matrix:")
print(cm_balanced)

y_test_pred = rf_model.predict(X_test_imputed)

test_accuracy = accuracy_score(y_test, y_test_pred)

cm_test = confusion_matrix(
    y_test,
    y_test_pred,
    labels=["No", "Yes"]
)

print("Test accuracy:", test_accuracy)
print("Test confusion matrix:")
print(cm_test)


# train_rf.py
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib

def load_data(csv_path):
    # Include all features including 'Cycle'
    df = pd.read_csv(csv_path)
    selected_columns = ['Thala', 'Cycle', 'RMS', 'SpectralCentroid', 'Flatness', 'Rolloff', 'MFCC1']
    return df[selected_columns]

def train_rf_model(df):
    # Separate target and features
    X = df.drop(['Thala', 'Cycle'], axis=1)  # Don't use 'Cycle' as a feature
    y = df['Thala']

    # Encode the Thala labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Convert to DataFrame to keep column names
    feature_cols = X.columns
    X_df = pd.DataFrame(X, columns=feature_cols)

    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)  # Keep column names for compatibility

    # Split and train the classifier
    X_train, X_test, y_train, y_test = train_test_split(X_scaled_df, y_encoded, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate the model
    y_pred = clf.predict(X_test)
    print("✅ Model Evaluation:\n")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    print(f"🎯 Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

    return clf, scaler, label_encoder

def save_artifacts(model_dir, clf, scaler, label_encoder):
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(clf, os.path.join(model_dir, "thala_classifier.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(model_dir, "label_encoder.pkl"))
    print(f"\n✅ Model and preprocessors saved to: {model_dir}")

if __name__ == "__main__":
    # Update paths accordingly
    csv_path = r"C:\Users\Ananya Acharya\Desktop\Thala_Classification\Dataset\Processed\features_selected.csv"
    model_dir = r"C:\Users\Ananya Acharya\Desktop\Yakshagana_Thala_Detection"

    if not os.path.exists(csv_path):
        print(f"❌ CSV file not found: {csv_path}")
    else:
        df = load_data(csv_path)
        clf, scaler, label_encoder = train_rf_model(df)
        save_artifacts(model_dir, clf, scaler, label_encoder)

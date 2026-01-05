import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def train_eeg_classifier(feature_csv="/Users/bobo/PycharmProjects/featureextraction2/eeg_features.csv"):
    # Load extracted features
    df = pd.read_csv(feature_csv)

    # Encode phrases as numerical labels
    le = LabelEncoder()
    df['label'] = le.fit_transform(df['phrase'])

    # Select features (exclude non-numeric columns)
    feature_cols = ['mean', 'std', 'max', 'min', 'skewness', 'kurtosis', 'psd_mean', 'psd_max', 'psd_peak_freq']
    X = df[feature_cols]
    y = df['label']

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split into train/test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    # Train classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print("Accuracy Score:", accuracy_score(y_test, y_pred))

if __name__ == "__main__":
    train_eeg_classifier()
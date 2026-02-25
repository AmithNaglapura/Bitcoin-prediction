import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
# Load data
df = pd.read_csv('Bitcoin_Price_Dataset_2014_2023.csv')
# Feature Engineering
# Target: Will the price close higher tomorrow than today?
df['Target_Next_Day_Up'] = (df['Close'].shift(-1) > df['Close']).astype(int)
# Drop the last row as it won't have a target
df = df.dropna(subset=['Target_Next_Day_Up'])
# Create some derived features to avoid leakage and improve prediction
df['MA7_Ratio'] = df['Close'] / df['MA_7']
df['MA30_Ratio'] = df['Close'] / df['MA_30']
df['MA90_Ratio'] = df['Close'] / df['MA_90']
df['Volatility_Ratio'] = df['Price_Range'] / df['Close']
# Select features
features = ['Volume', 'Daily_Return', 'Volatility_Ratio', 'MA7_Ratio', 'MA30_Ratio', 'MA90_Ratio',
'Volatility_30d']
df = df.dropna(subset=features)
X = df[features]
y = df['Target_Next_Day_Up']
# Split data (chronological split for time series data)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Models
models = {
'Logistic Regression': LogisticRegression(random_state=42),
'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}
results = {}
for name, model in models.items():
model.fit(X_train_scaled, y_train)
preds = model.predict(X_test_scaled)
probs = model.predict_proba(X_test_scaled)[:, 1]
acc = accuracy_score(y_test, preds)
auc = roc_auc_score(y_test, probs)
results[name] = {'Accuracy': acc, 'AUC': auc}
# Feature Importance for Random Forest
rf_model = models['Random Forest']
importances = rf_model.feature_importances_
feat_imp = pd.Series(importances, index=features).sort_values(ascending=False)
print("Model Results:", results)
print("\nFeature Importances:\n", feat_imp)

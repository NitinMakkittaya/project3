import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

def generate_synthetic_dataset(rows=5000):
    print("🌍 Generating 5,000 rows of synthetic meteorological data...")
    np.random.seed(42)
    data = {
        'temperature': np.random.uniform(10, 45, rows),
        'humidity': np.random.uniform(20, 95, rows),
        'rainfall': np.random.exponential(scale=20, size=rows),
        'elevation': np.random.uniform(0, 2000, rows),
        'soil_type': np.random.choice(['clay', 'sandy', 'loamy'], rows)
    }
    df = pd.DataFrame(data)
    
    def calculate_risk(row):
        if row['rainfall'] > 100 or (row['temperature'] > 40 and row['humidity'] < 30): return 'High'
        if row['rainfall'] > 40 or row['temperature'] > 35: return 'Medium'
        return 'Low'
        
    df['damage_risk'] = df.apply(calculate_risk, axis=1)
    df.to_csv('dataset_training.csv', index=False)
    return df

if __name__ == '__main__':
    df = generate_synthetic_dataset()
    X = df[['temperature', 'humidity', 'rainfall', 'soil_type', 'elevation']]
    y = df['damage_risk']

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), ['temperature', 'humidity', 'rainfall', 'elevation']),
        ('cat', OneHotEncoder(), ['soil_type'])
    ])

    pipeline = Pipeline([
        ('preproc', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42))
    ])

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    print("⚙️ Training optimized Random Forest...")
    pipeline.fit(X, y_enc)
    joblib.dump(pipeline, 'model_pipeline.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    print("✅ Large-scale Model successfully trained and saved!")
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def train_and_save_model():
    df = pd.read_csv('data/diabetes.csv')
    
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Đánh giá nhanh
    accuracy = pipeline.score(X_test, y_test)
    print(f"Model Accuracy: {accuracy:.4f}")
    
    joblib.dump(pipeline, 'models/best_model.pkl')
    print("Model đã được lưu vào models/best_model.pkl")

if __name__ == "__main__":
    train_and_save_model()
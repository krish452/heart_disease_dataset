import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score



df = pd.read_csv(r"C:\Users\DELL\Documents\PythonDSA\heart_disease\dataset\heart.csv")

y = df['target']
x = df.drop(columns='target')

x_train, x_test, y_train, y_test = train_test_split(x,y,random_state=42,stratify=y)

categorical_cols = ['cp', 'restecg', 'thal']
numeric_cols = [col for col in x_train.columns if col not in categorical_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ('num', StandardScaler(), numeric_cols)
    ]
)

x_train_processed = preprocessor.fit_transform(x_train)
x_test_processed = preprocessor.fit_transform(x_test)

model = LogisticRegression(random_state=0, max_iter=1000)
model.fit(x_train_processed, y_train)
y_pred_proba = model.predict_proba(x_test_processed)[:,1]

roc_auc = roc_auc_score(y_test, y_pred_proba)
print(roc_auc)

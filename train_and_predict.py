import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import pickle

# Load data
df = pd.read_csv("sales_data.csv")

# Encode categorical columns
df['store_type'] = LabelEncoder().fit_transform(df['store_type'])
df['promotion_shown'] = LabelEncoder().fit_transform(df['promotion_shown'])

# Define features and target
X = df.drop("successful_order", axis=1)
y = df["successful_order"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
print("✅ Model saved as model.pkl")

# model_train.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import tensorflow as tf

# 1️⃣ Load the dataset
data = pd.read_csv("AmesHousing.csv")

# 2️⃣ Select relevant features and target
# You can adjust features if needed
features = ['LotArea', 'GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath']
target = 'SalePrice'

X = data[features].values
y = data[target].values.reshape(-1, 1)

# 3️⃣ Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save the scaler for later use in app.py
joblib.dump(scaler, 'scaler.pkl')

# 4️⃣ Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5️⃣ Build the model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error')

# 6️⃣ Train the model
model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test))

# 7️⃣ Save the trained model
model.save('house_price_model.keras')  # new Keras format
print("✅ Model trained and saved successfully!")

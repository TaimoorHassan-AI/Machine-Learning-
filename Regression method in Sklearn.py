from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor  


# Load dataset
X, y = fetch_california_housing(return_X_y=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Preprocessing
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create model
reg = RandomForestRegressor()

# Train model
reg.fit(X_train_scaled, y_train)

# Check accuracy (R² score)
print("Model Score:", reg.score(X_test_scaled, y_test))

# Take one instance
single_instance = X_test_scaled[0]

print("Single Instance:", single_instance)

# Predict
prediction = reg.predict([single_instance])

print("Predicted House Value:", prediction[0])

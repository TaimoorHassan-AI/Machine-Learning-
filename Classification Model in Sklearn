from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
X, y = load_breast_cancer(return_X_y=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Preprocessing
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Import KNN
from sklearn.neighbors import KNeighborsClassifier

# Create model
clf = KNeighborsClassifier()

# Train model
clf.fit(X_train_scaled, y_train)

# Check accuracy
print("Training Accuracy:", clf.score(X_train_scaled, y_train))
print("Testing Accuracy:", clf.score(X_test_scaled, y_test))

# Select one test instance
single_instance = X_test_scaled[0]

print(single_instance)
print(clf.predict([single_instance]))
print(clf.predict_proba([single_instance]))

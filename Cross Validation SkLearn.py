from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

X, y = load_breast_cancer(return_X_y=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
from sklearn.model_selection import cross_val_score

clf = KNeighborsClassifier()
scores = cross_val_score(clf, X_scaled, y, cv=5)
print("Cross-validation scores:", scores)
import numpy as np
print("Mean cross-validation score:", np.mean(scores))

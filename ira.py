import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
sns.set(style="whitegrid") 

data = {
    'fruit': ['apple', 'orange', 'apple', 'orange', 'apple', 'orange',
              'apple', 'orange', 'apple', 'orange', 'apple', 'orange'],
    'weight': [150, 200, 180, 220, 160, 210, 170, 230, 155, 205, 165, 215],
    'color': ['red', 'orange', 'green', 'yellow', 'pink', 'brown',
              'light green', 'dark orange', 'cherry red', 'peel yellow', 'bright pink', 'reddish brown']
}
df = pd.DataFrame(data)

def color_to_number(color):
    apple_colors = ['red', 'green', 'pink', 'light green', 'cherry red', 'bright pink']
    return 0 if color in apple_colors else 1

df['color_code'] = df['color'].apply(color_to_number)

df.drop('color', axis=1, inplace=True)

X = df.drop(['fruit'], axis=1)
y = df['fruit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"Точность модели: {accuracy:.2f}")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel('Predicted labels')
plt.ylabel('True labels')
plt.title('Confusion Matrix')
plt.show()

report = classification_report(y_test, y_pred)
print(report)

new_fruit = {'weight': 170, 'color_code': 0}  
new_data = pd.DataFrame([new_fruit])

new_data_scaled = scaler.transform(new_data)

predicted_class = knn_model.predict(new_data_scaled)
print(f"Предсказанный класс: {predicted_class[0]}")

# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Import required Python libraries such as pandas, sklearn and numpy.

2.Load the spam dataset and select the required columns (label and message).

3.Convert text messages into numerical features using CountVectorizer.

4.Split the dataset into training and testing data.

5.Train the model using Support Vector Machine (SVM) classifier.

6.Predict the output using test data.

7.Evaluate the model accuracy.

## Program:
```
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: THIRUMALAIVASAN J
RegisterNumber:  212224060287
*/
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv(r"C:\Users\acer\Downloads\spam.csv", encoding='latin-1')

data = data[['v1','v2']]
data.columns = ['label','message']

data['label'] = data['label'].map({'ham':0, 'spam':1})

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['message'])
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SVC(kernel='linear')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
```

## Output:
<img width="462" height="269" alt="image" src="https://github.com/user-attachments/assets/5da5f9f3-2a9f-42c4-898a-69dac53c7dc6" />



## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.

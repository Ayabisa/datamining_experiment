import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import category_encoders as ce

def main():
    # Buat dataset sederhana
    data = pd.DataFrame({
        'Warna': ['Merah', 'Biru', 'Hijau', 'Merah', 'Biru', 'Hijau'],
        'Ukuran': ['Kecil', 'Sedang', 'Besar', 'Sedang', 'Besar', 'Kecil'],
        'Label': [0, 1, 0, 1, 0, 1]
    })

    print("Dataset asli:")
    print(data)
    print("-" * 40)

    X = data[['Warna', 'Ukuran']]
    y = data['Label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

    # 1️⃣ Label Encoding
    label_enc = ce.OrdinalEncoder()
    X_train_le = label_enc.fit_transform(X_train)
    X_test_le = label_enc.transform(X_test)

    model1 = RandomForestClassifier(random_state=42)
    model1.fit(X_train_le, y_train)
    y_pred1 = model1.predict(X_test_le)
    print("Label Encoding -> Accuracy:", round(accuracy_score(y_test, y_pred1), 3))

    # 2️⃣ One-Hot Encoding
    onehot_enc = ce.OneHotEncoder(use_cat_names=True)
    X_train_oh = onehot_enc.fit_transform(X_train)
    X_test_oh = onehot_enc.transform(X_test)

    model2 = RandomForestClassifier(random_state=42)
    model2.fit(X_train_oh, y_train)
    y_pred2 = model2.predict(X_test_oh)
    print("One-Hot Encoding -> Accuracy:", round(accuracy_score(y_test, y_pred2), 3))

    # 3️⃣ Target Encoding
    target_enc = ce.TargetEncoder()
    X_train_te = target_enc.fit_transform(X_train, y_train)
    X_test_te = target_enc.transform(X_test)

    model3 = RandomForestClassifier(random_state=42)
    model3.fit(X_train_te, y_train)
    y_pred3 = model3.predict(X_test_te)
    print("Target Encoding -> Accuracy:", round(accuracy_score(y_test, y_pred3), 3))

    print("\nHasil eksperimen berhasil dijalankan ✅")

if __name__ == "__main__":
    main()

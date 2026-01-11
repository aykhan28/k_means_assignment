import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Wine veri seti
wine = load_wine()
X = wine.data
y = wine.target

print("\n Veri setinin temel istatistikleri:")
print(f"Toplam örnek sayısı: {X.shape[0]}")
print(f"Öznitelik (feature) sayısı: {X.shape[1]}")
print(f"Sınıf sayısı: {len(np.unique(y))}")
print(f"Sınıf etiketleri: {np.unique(y)}")

# Her sınıfın örnek sayısı (stratify için)
print("\n Verinin tam hali:")
for sinif in np.unique(y):
    adet = np.sum(y == sinif)
    print(f"  Sınıf {sinif}: {adet} örnek ({adet/len(y)*100:.1f}%)")

# Özelliklerin istatistiklerini göster
print("\n Normalizasyonun gerekliliğini anlamak için:")
print(f"\n{'Özellik':<25} {'Min':<12} {'Max':<12} {'Ortalama':<12} {'Std Sapma':<12}")
print("-" * 70)
for i, isim in enumerate(wine.feature_names):
    print(f"{isim:<25} {X[:, i].min():<12.2f} {X[:, i].max():<12.2f} "
          f"{X[:, i].mean():<12.2f} {X[:, i].std():<12.2f}")

# Test ve train ayrımı
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n Verinin bölünmüş hali:")
print("\n Train seti:")
for sinif in np.unique(y_train):
    adet = np.sum(y_train == sinif)
    print(f"  Sınıf {sinif}: {adet} örnek ({adet/len(y_train)*100:.1f}%)")

print("\nTest seti:")
for sinif in np.unique(y_test):
    adet = np.sum(y_test == sinif)
    print(f"  Sınıf {sinif}: {adet} örnek ({adet/len(y_test)*100:.1f}%)")

# 1.3. NORMALİZASYON / STANDARDİZASYON
def normalize_data(X_train, X_test):
    # Train verisinden ortalama ve standart sapma hesapla
    N = X_train.shape[0]
    mean = np.sum(X_train, axis=0) / N
    std = np.sqrt(np.sum((X_train - mean)**2, axis=0) / N)

    # Train verisini normalize
    X_train_norm = (X_train - mean) / std
    
    # Test verisini aynı parametrelerle normalize
    X_test_norm = (X_test - mean) / std
    
    return X_train_norm, X_test_norm, mean, std

X_train_norm, X_test_norm, mean, std = normalize_data(X_train, X_test)

print("\n Normalizasyon Parametreleri:")
for i, isim in enumerate(wine.feature_names):
    print(f"{isim:<25} {mean[i]:<15.3f} {std[i]:<15.3f}")


print("\n Normalize Edilmiş Verinin İstatistikleri:")

print("Train verisi:")
print(f"{'Özellik':<25} {'Ortalama':<12} {'Std Sapma':<12}")
print("-" * 70)
for i, isim in enumerate(wine.feature_names):
    print(f"{isim:<25} {X_train_norm[:, i].mean():<12.6f} {X_train_norm[:, i].std():<12.6f}")

print("\nTest verisi:")
print(f"{'Özellik':<25} {'Ortalama':<12} {'Std Sapma':<12}")
print("-" * 70)
for i, isim in enumerate(wine.feature_names):
    print(f"{isim:<25} {X_test_norm[:, i].mean():<12.6f} {X_test_norm[:, i].std():<12.6f}")


# Bazı notlar:
# Normalizasyonun amacı özelliklerin değerlendirmeye etkisini eşitlemektir. Aksi halde büyükler küçükleri ezer.
# Stratify parametresi sınıf dağılımının train-test setlerinde korunmasını sağlar. Aksi halde dengesiz veri setlerinde bazı sınıflar test setinde hiç olmayabilir. Yine etkilemekle alakalıdır.
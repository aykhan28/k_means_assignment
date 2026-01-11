import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import normalized_mutual_info_score

# Bolum 1

# Iris veri set
iris = load_iris()
X = iris.data
y = iris.target

print("Veriseti bilgileri:")
print(f"  Toplam örnek sayısı: {X.shape[0]}")
print(f"  Öznitelik sayısı: {X.shape[1]}")
print(f"  Sınıf sayısı: {len(np.unique(y))}")
print(f"  Sınıf etiketleri: {np.unique(y)}")

for i, isim in enumerate(iris.feature_names, 1):
    print(f"\n  {i}. {isim}")

for sinif in np.unique(y):
    adet = np.sum(y == sinif)
    print(f"\n  Sınıf {sinif} ({iris.target_names[sinif]}): {adet} örnek ({adet/len(y)*100:.0f}%)")

print(f"\n {'Özellik':<20} {'Min':<10} {'Max':<10} {'Ortalama':<10} {'Std':<10}")
print("-" * 60)
for i, isim in enumerate(iris.feature_names):
    print(f"{isim:<20} {X[:, i].min():<10.2f} {X[:, i].max():<10.2f} "
          f"{X[:, i].mean():<10.2f} {X[:, i].std():<10.2f}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain/Test ayrımı:")
print(f"  X_train: {X_train.shape}")
print(f"  X_test: {X_test.shape}")
print(f"  y_train: {y_train.shape}")
print(f"  y_test: {y_test.shape}")

# Normalizasyon
def normalize_data(X_train, X_test):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std
    return X_train_norm, X_test_norm, mean, std

X_train_norm, X_test_norm, mean, std = normalize_data(X_train, X_test)

print(f"\n  Train ortalama: {X_train_norm.mean(axis=0)[:2]} ... (≈ 0)")
print(f"  Train standart sapma: {X_train_norm.std(axis=0)[:2]} ... (≈ 1)")

print("\nBolum 1 bitti (Veri seti hazırlanması, train/test ayrımı ve normalizasyon).")

# K-Means algoritması
def my_kmeans(X, k, max_iter=300, random_state=42):
    np.random.seed(random_state)
    n_samples, n_features = X.shape
    indices = np.random.choice(n_samples, k, replace=False)
    centers = X[indices].copy()
    
    for iteration in range(max_iter):
        distances = np.zeros((n_samples, k))
        for i in range(k):
            distances[:, i] = np.sqrt(np.sum((X - centers[i])**2, axis=1))
        labels = np.argmin(distances, axis=1)
        
        new_centers = np.zeros((k, n_features))
        for i in range(k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                new_centers[i] = cluster_points.mean(axis=0)
            else:
                new_centers[i] = X[np.random.choice(n_samples)]
        
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    
    inertia = 0
    for i in range(k):
        cluster_points = X[labels == i]
        if len(cluster_points) > 0:
            inertia += np.sum((cluster_points - centers[i])**2)
    
    return labels, centers, inertia

# Silhouette skoru fonksiyonu
def my_silhouette_score(X, labels):
    n_samples = X.shape[0]
    silhouette_vals = np.zeros(n_samples)
    
    for i in range(n_samples):
        own_cluster = labels[i]
        own_cluster_points = X[labels == own_cluster]
        
        if len(own_cluster_points) > 1:
            distances_own = np.sqrt(np.sum((own_cluster_points - X[i])**2, axis=1))
            a_i = np.sum(distances_own) / (len(own_cluster_points) - 1)
        else:
            a_i = 0
        
        unique_clusters = np.unique(labels)
        b_i = np.inf
        
        for cluster in unique_clusters:
            if cluster != own_cluster:
                other_cluster_points = X[labels == cluster]
                distances_other = np.sqrt(np.sum((other_cluster_points - X[i])**2, axis=1))
                avg_distance_other = np.mean(distances_other)
                b_i = min(b_i, avg_distance_other)
        
        if max(a_i, b_i) > 0:
            silhouette_vals[i] = (b_i - a_i) / max(a_i, b_i)
        else:
            silhouette_vals[i] = 0
    
    return np.mean(silhouette_vals)

# ARI fonksiyonu
def my_ari(y_true, y_pred):
    n = len(y_true)
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    
    contingency_table = np.zeros((len(true_labels), len(pred_labels)), dtype=int)
    for i, true_label in enumerate(true_labels):
        for j, pred_label in enumerate(pred_labels):
            contingency_table[i, j] = np.sum((y_true == true_label) & (y_pred == pred_label))
    
    a_i = np.sum(contingency_table, axis=1)
    b_j = np.sum(contingency_table, axis=0)
    
    index = 0
    for i in range(len(true_labels)):
        for j in range(len(pred_labels)):
            n_ij = contingency_table[i, j]
            if n_ij > 1:
                index += n_ij * (n_ij - 1) / 2
    
    sum_a_comb = sum(a * (a - 1) / 2 for a in a_i if a > 1)
    sum_b_comb = sum(b * (b - 1) / 2 for b in b_j if b > 1)
    
    if n > 1:
        n_comb = n * (n - 1) / 2
        expected_index = (sum_a_comb * sum_b_comb) / n_comb
    else:
        expected_index = 0
    
    max_index = (sum_a_comb + sum_b_comb) / 2
    
    if max_index - expected_index == 0:
        ari = 0
    else:
        ari = (index - expected_index) / (max_index - expected_index)
    
    return ari

# Bolum 2
k_min = 2
k_true = len(np.unique(y_train))
n_train = X_train_norm.shape[0]
k_max = k_true + int(np.floor(np.log(n_train)))
k_values = range(k_min, k_max + 1)

inertias_norm = []
silhouettes_norm = []

for k in k_values:
    labels, centers, inertia = my_kmeans(X_train_norm, k=k, random_state=42)
    inertias_norm.append(inertia)
    
    if k > 1:
        silhouette = my_silhouette_score(X_train_norm, labels)
        silhouettes_norm.append(silhouette)
    else:
        silhouettes_norm.append(0)

best_k_norm = k_values[np.argmax(silhouettes_norm)]
print(f"\nEn iyi k (Normalizasyonlu): {best_k_norm} (Silhouette = {max(silhouettes_norm):.4f})")
print("\nBolum 2 bitti (Normalizasyonlu Elbow ve Silhouette analizleri).")

# Bolum 3
inertias_unnorm = []
silhouettes_unnorm = []

for k in k_values:
    labels, centers, inertia = my_kmeans(X_train, k=k, random_state=42)
    inertias_unnorm.append(inertia)
    
    if k > 1:
        silhouette = my_silhouette_score(X_train, labels)
        silhouettes_unnorm.append(silhouette)
    else:
        silhouettes_unnorm.append(0)

best_k_unnorm = k_values[np.argmax(silhouettes_unnorm)]
print(f"\nEn iyi k (Normalizasyonsuz): {best_k_unnorm} (Silhouette = {max(silhouettes_unnorm):.4f})")
print("\nBolum 3 bitti (Normalizasyonsuz Elbow ve Silhouette analizleri).")

# Bolum 4
ari_train_list = []
ari_test_list = []
nmi_train_list = []
nmi_test_list = []

for k in k_values:
    labels_train, centers, _ = my_kmeans(X_train_norm, k=k, random_state=42)
    
    n_test = X_test_norm.shape[0]
    distances_test = np.zeros((n_test, k))
    for i in range(k):
        distances_test[:, i] = np.sqrt(np.sum((X_test_norm - centers[i])**2, axis=1))
    labels_test = np.argmin(distances_test, axis=1)
    
    ari_train = my_ari(y_train, labels_train)
    ari_test = my_ari(y_test, labels_test)
    ari_train_list.append(ari_train)
    ari_test_list.append(ari_test)
    
    nmi_train = normalized_mutual_info_score(y_train, labels_train)
    nmi_test = normalized_mutual_info_score(y_test, labels_test)
    nmi_train_list.append(nmi_train)
    nmi_test_list.append(nmi_test)

print("\nGrafikte oluşturulacak veriler hazır.")
print("\nBolum 4 bitti (ARI ve NMI hesaplamaları).")

# Sonuç tablosu
print("\nSonuç Tablosu:")
print("=" * 80)

print(f"{'k':<5} {'Inertia(N)':<12} {'Silh.(N)':<12} {'ARI(Tr)':<12} "
      f"{'ARI(Te)':<12} {'NMI(Tr)':<12} {'NMI(Te)':<12}")
print("-" * 100)

for i, k in enumerate(k_values):
    marker = ".." if k == k_true else ""
    print(f"{k:<5} {inertias_norm[i]:<12.2f} {silhouettes_norm[i]:<12.4f} "
          f"{ari_train_list[i]:<12.4f} {ari_test_list[i]:<12.4f} "
          f"{nmi_train_list[i]:<12.4f} {nmi_test_list[i]:<12.4f}{marker}")

# Grafikler
print("\n\nGrafikler oluşturuluyor..")

fig = plt.figure(figsize=(18, 12))

# 1. Elbow - Normalizasyonsuz
ax1 = plt.subplot(2, 3, 1)
ax1.plot(k_values, inertias_unnorm, 'ro-', linewidth=2, markersize=8)
ax1.axvline(x=k_true, color='green', linestyle='--', linewidth=2, label=f'Gerçek k={k_true}')
ax1.set_xlabel('Küme Sayısı (k)', fontweight='bold')
ax1.set_ylabel('Inertia', fontweight='bold')
ax1.set_title('Elbow - NORMALİZASYONSUZ\nIris Veri Seti', fontweight='bold', color='red')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xticks(k_values)

# 2. Elbow - Normalizasyonlu
ax2 = plt.subplot(2, 3, 2)
ax2.plot(k_values, inertias_norm, 'bo-', linewidth=2, markersize=8)
ax2.axvline(x=k_true, color='green', linestyle='--', linewidth=2, label=f'Gerçek k={k_true}')
ax2.set_xlabel('Küme Sayısı (k)', fontweight='bold')
ax2.set_ylabel('Inertia', fontweight='bold')
ax2.set_title('Elbow - NORMALİZASYONLU\nIris Veri Seti', fontweight='bold', color='blue')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xticks(k_values)

# 3. Silhouette Karşılaştırma
ax3 = plt.subplot(2, 3, 3)
ax3.plot(k_values, silhouettes_unnorm, 'ro-', linewidth=2, markersize=8, label='Ham Veri', alpha=0.7)
ax3.plot(k_values, silhouettes_norm, 'bo-', linewidth=2, markersize=8, label='Normalize', alpha=0.7)
ax3.axvline(x=k_true, color='green', linestyle='--', linewidth=2, label=f'Gerçek k={k_true}')
ax3.set_xlabel('Küme Sayısı (k)', fontweight='bold')
ax3.set_ylabel('Silhouette Skoru', fontweight='bold')
ax3.set_title('Silhouette Karşılaştırma\nIris Veri Seti', fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.set_xticks(k_values)
ax3.set_ylim([0, 1])

# 4. ARI
ax4 = plt.subplot(2, 3, 4)
ax4.plot(k_values, ari_train_list, 'bo-', linewidth=2, markersize=8, label='Train', alpha=0.7)
ax4.plot(k_values, ari_test_list, 'ro-', linewidth=2, markersize=8, label='Test', alpha=0.7)
ax4.axvline(x=k_true, color='green', linestyle='--', linewidth=2, label=f'Gerçek k={k_true}')
ax4.set_xlabel('Küme Sayısı (k)', fontweight='bold')
ax4.set_ylabel('ARI Skoru', fontweight='bold')
ax4.set_title('ARI Analizi\nIris Veri Seti', fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.set_xticks(k_values)
ax4.set_ylim([-0.1, 1.0])

# 5. NMI
ax5 = plt.subplot(2, 3, 5)
ax5.plot(k_values, nmi_train_list, 'bo-', linewidth=2, markersize=8, label='Train', alpha=0.7)
ax5.plot(k_values, nmi_test_list, 'ro-', linewidth=2, markersize=8, label='Test', alpha=0.7)
ax5.axvline(x=k_true, color='green', linestyle='--', linewidth=2, label=f'Gerçek k={k_true}')
ax5.set_xlabel('Küme Sayısı (k)', fontweight='bold')
ax5.set_ylabel('NMI Skoru', fontweight='bold')
ax5.set_title('NMI Analizi\nIris Veri Seti', fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3)
ax5.set_xticks(k_values)
ax5.set_ylim([0, 1.0])


plt.tight_layout()
plt.savefig('iris_full_analysis.png', dpi=300, bbox_inches='tight')
print("Bolum 5 bitti.")
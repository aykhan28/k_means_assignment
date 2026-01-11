import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import normalized_mutual_info_score

# Veri hazırlama
wine = load_wine()
X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def normalize_data(X_train, X_test):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std
    return X_train_norm, X_test_norm, mean, std

X_train_norm, X_test_norm, mean, std = normalize_data(X_train, X_test)

print(f"\nTrain veri: {X_train_norm.shape}")
print(f"Test veri: {X_test_norm.shape}")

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

# ARI fonksiyonu
def my_ari(y_true, y_pred):
    n = len(y_true)
    
    # Kontenjans tablosu oluştur
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    
    # n_ij: i sınıfından j kümesine düşen örnek sayısı
    contingency_table = np.zeros((len(true_labels), len(pred_labels)), dtype=int)
    
    for i, true_label in enumerate(true_labels):
        for j, pred_label in enumerate(pred_labels):
            contingency_table[i, j] = np.sum((y_true == true_label) & (y_pred == pred_label))
    
    # Satır toplamları (a_i): Her gerçek sınıftaki örnek sayısı
    a_i = np.sum(contingency_table, axis=1)
    
    # Sütun toplamları (b_j): Her tahmin kümesindeki örnek sayısı
    b_j = np.sum(contingency_table, axis=0)
    
    # Index
    index = 0
    for i in range(len(true_labels)):
        for j in range(len(pred_labels)):
            n_ij = contingency_table[i, j]
            if n_ij > 1:
                index += n_ij * (n_ij - 1) / 2
    
    # Expected Index
    sum_a_comb = 0
    for a in a_i:
        if a > 1:
            sum_a_comb += a * (a - 1) / 2
    
    sum_b_comb = 0
    for b in b_j:
        if b > 1:
            sum_b_comb += b * (b - 1) / 2
    
    if n > 1:
        n_comb = n * (n - 1) / 2
        expected_index = (sum_a_comb * sum_b_comb) / n_comb
    else:
        expected_index = 0
    
    # Max Index
    max_index = (sum_a_comb + sum_b_comb) / 2
    
    # ARI hesaplama
    if max_index - expected_index == 0:
        ari = 0
    else:
        ari = (index - expected_index) / (max_index - expected_index)
    
    return ari

# Tüm k'lar için
k_min = 2
k_true = len(np.unique(y_train))
n_train = X_train_norm.shape[0]
k_max = k_true + int(np.floor(np.log(n_train)))
k_values = range(k_min, k_max + 1)

ari_train_list = []
ari_test_list = []
nmi_train_list = []
nmi_test_list = []

for k in k_values:
    # Train verisi K-means
    labels_train, centers, _ = my_kmeans(X_train_norm, k=k, random_state=42)
    
    # Test verisini K-means
    n_test = X_test_norm.shape[0]
    distances_test = np.zeros((n_test, k))
    for i in range(k):
        distances_test[:, i] = np.sqrt(np.sum((X_test_norm - centers[i])**2, axis=1))
    labels_test = np.argmin(distances_test, axis=1)
    
    # ARI hesapla
    ari_train = my_ari(y_train, labels_train)
    ari_test = my_ari(y_test, labels_test)
    ari_train_list.append(ari_train)
    ari_test_list.append(ari_test)
    
    # NMI hesapla
    nmi_train = normalized_mutual_info_score(y_train, labels_train)
    nmi_test = normalized_mutual_info_score(y_test, labels_test)
    nmi_train_list.append(nmi_train)
    nmi_test_list.append(nmi_test)

# Sonuç tablosu
print(f"{'k':<5} {'ARI (Train)':<15} {'ARI (Test)':<15} {'NMI (Train)':<15} {'NMI (Test)':<15}")
print("-" * 90)

for i, k in enumerate(k_values):
    marker = ".." if k == k_true else ""
    print(f"{k:<5} {ari_train_list[i]:<15.4f} {ari_test_list[i]:<15.4f} "
          f"{nmi_train_list[i]:<15.4f} {nmi_test_list[i]:<15.4f}{marker}")

# Grafik 
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ARI Grafiği
ax1 = axes[0]
ax1.plot(k_values, ari_train_list, 'bo-', linewidth=2, markersize=8, 
         label='ARI (Train)', alpha=0.7)
ax1.plot(k_values, ari_test_list, 'ro-', linewidth=2, markersize=8, 
         label='ARI (Test)', alpha=0.7)
ax1.axvline(x=k_true, color='green', linestyle='--', linewidth=2, 
            label=f'Gerçek k={k_true}')
ax1.set_xlabel('Küme Sayısı (k)', fontsize=12, fontweight='bold')
ax1.set_ylabel('ARI Skoru', fontsize=12, fontweight='bold')
ax1.set_title('Adjusted Rand Index (ARI) Analizi\nWine Veri Seti', 
              fontsize=13, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(k_values)
ax1.set_ylim([-0.1, 1.0])

# NMI Grafiği
ax2 = axes[1]
ax2.plot(k_values, nmi_train_list, 'bo-', linewidth=2, markersize=8, 
         label='NMI (Train)', alpha=0.7)
ax2.plot(k_values, nmi_test_list, 'ro-', linewidth=2, markersize=8, 
         label='NMI (Test)', alpha=0.7)
ax2.axvline(x=k_true, color='green', linestyle='--', linewidth=2, 
            label=f'Gerçek k={k_true}')
ax2.set_xlabel('Küme Sayısı (k)', fontsize=12, fontweight='bold')
ax2.set_ylabel('NMI Skoru', fontsize=12, fontweight='bold')
ax2.set_title('Normalized Mutual Information (NMI) Analizi\nWine Veri Seti', 
              fontsize=13, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(k_values)
ax2.set_ylim([0, 1.0])

plt.tight_layout()
plt.savefig('wine_ari_nmi_analysis.png', dpi=300, bbox_inches='tight')

'''
Kontenjans Tablosu:
              Küme 0  Küme 1  Küme 2
Gerçek Sınıf 0:  45      3       0     → 48 örnek
Gerçek Sınıf 1:   2     52       3     → 57 örnek  
Gerçek Sınıf 2:   1      2      34     → 37 örnek

train ve test arasında fark küçük -> model iyi genelleme yapıyor.
train ve test arasında fark büyük -> model overfitting yapıyor olabilir.
'''
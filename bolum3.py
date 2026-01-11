import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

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

print(f"\n✓ Train veri: {X_train.shape}")
print(f"✓ Test veri: {X_test.shape}")
print(f"✓ Normalizasyon hazırlandı")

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

# Silhouette skoru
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

# Küme sayısı aralığı
k_min = 2
k_true = len(np.unique(y_train))
n_train = X_train.shape[0]
k_max = k_true + int(np.floor(np.log(n_train)))
k_values = range(k_min, k_max + 1)

print(f"\n📊 Küme sayısı aralığı: k = {k_min} ile {k_max}")

# Normalizasyonsuz analiz
print("\n🔄 Normalizasyonsuz analiz (HAM VERİ)...")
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

# Normalizasyonlu analiz
print("🔄 Normalizasyonlu analiz (NORMALİZE VERİ)...")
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

print("✅ Hesaplamalar tamamlandı!")

# En iyi k değerleri
best_k_unnorm = k_values[np.argmax(silhouettes_unnorm)]
best_k_norm = k_values[np.argmax(silhouettes_norm)]

# Sonuçlar
print("\n📊 SONUÇLAR:")
print("-" * 80)
print(f"{'k':<5} {'Inertia (Ham)':<18} {'Inertia (Norm.)':<18} "
      f"{'Silh. (Ham)':<15} {'Silh. (Norm.)':<15}")
print("-" * 80)

for i, k in enumerate(k_values):
    print(f"{k:<5} {inertias_unnorm[i]:<18.2f} {inertias_norm[i]:<18.2f} "
          f"{silhouettes_unnorm[i]:<15.4f} {silhouettes_norm[i]:<15.4f}")

print("-" * 80)
print(f"\n🏆 En iyi küme sayıları:")
print(f"  • Normalizasyonsuz (Ham): k = {best_k_unnorm} "
      f"(Silhouette = {max(silhouettes_unnorm):.4f})")
print(f"  • Normalizasyonlu:       k = {best_k_norm} "
      f"(Silhouette = {max(silhouettes_norm):.4f})")
print(f"  • Gerçek küme sayısı:    k = {k_true}")

# Grafik
print("\n📈 Grafik oluşturuluyor...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Elbow - Normalizasyonsuz
ax1 = axes[0, 0]
ax1.plot(k_values, inertias_unnorm, 'ro-', linewidth=2, markersize=8, 
         label='Inertia (Ham Veri)')
ax1.axvline(x=k_true, color='blue', linestyle='--', linewidth=2, 
            label=f'Gerçek k={k_true}')
ax1.axvline(x=best_k_unnorm, color='green', linestyle='--', linewidth=2,
            label=f'En iyi k={best_k_unnorm}')
ax1.set_xlabel('Küme Sayısı (k)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Inertia', fontsize=12, fontweight='bold')
ax1.set_title('Elbow Metodu - NORMALİZASYONSUZ\n(Ham Veri)', 
              fontsize=13, fontweight='bold', color='red')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(k_values)

# 2. Elbow - Normalizasyonlu
ax2 = axes[0, 1]
ax2.plot(k_values, inertias_norm, 'bo-', linewidth=2, markersize=8, 
         label='Inertia (Normalize Veri)')
ax2.axvline(x=k_true, color='blue', linestyle='--', linewidth=2, 
            label=f'Gerçek k={k_true}')
ax2.axvline(x=best_k_norm, color='green', linestyle='--', linewidth=2,
            label=f'En iyi k={best_k_norm}')
ax2.set_xlabel('Küme Sayısı (k)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Inertia', fontsize=12, fontweight='bold')
ax2.set_title('Elbow Metodu - NORMALİZASYONLU\n(Normalize Veri)', 
              fontsize=13, fontweight='bold', color='blue')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(k_values)

# 3. Silhouette - Normalizasyonsuz
ax3 = axes[1, 0]
ax3.plot(k_values, silhouettes_unnorm, 'ro-', linewidth=2, markersize=8, 
         label='Silhouette (Ham Veri)')
ax3.axvline(x=k_true, color='blue', linestyle='--', linewidth=2, 
            label=f'Gerçek k={k_true}')
ax3.axhline(y=max(silhouettes_unnorm), color='orange', linestyle=':', linewidth=1.5,
            label=f'Maks = {max(silhouettes_unnorm):.4f}')
ax3.set_xlabel('Küme Sayısı (k)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Silhouette Skoru', fontsize=12, fontweight='bold')
ax3.set_title('Silhouette Analizi - NORMALİZASYONSUZ\n(Ham Veri)', 
              fontsize=13, fontweight='bold', color='red')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)
ax3.set_xticks(k_values)
ax3.set_ylim([0, 1])

# 4. Silhouette - Normalizasyonlu
ax4 = axes[1, 1]
ax4.plot(k_values, silhouettes_norm, 'bo-', linewidth=2, markersize=8, 
         label='Silhouette (Normalize Veri)')
ax4.axvline(x=k_true, color='blue', linestyle='--', linewidth=2, 
            label=f'Gerçek k={k_true}')
ax4.axhline(y=max(silhouettes_norm), color='orange', linestyle=':', linewidth=1.5,
            label=f'Maks = {max(silhouettes_norm):.4f}')
ax4.set_xlabel('Küme Sayısı (k)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Silhouette Skoru', fontsize=12, fontweight='bold')
ax4.set_title('Silhouette Analizi - NORMALİZASYONLU\n(Normalize Veri)', 
              fontsize=13, fontweight='bold', color='blue')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)
ax4.set_xticks(k_values)
ax4.set_ylim([0, 1])

plt.tight_layout()
plt.savefig('wine_normalized_vs_unnormalized_comparison.png', dpi=300, bbox_inches='tight')





# magnesium ve proline özelliklerine göre K-means kümeleme görselleştirme
print("\n📊 magnesium ve proline özelliklerine göre K-means kümeleme...")

# Özellik indekslerini bulma
feature_names = wine.feature_names
try:
    mag_idx = list(feature_names).index('magnesium')
    pro_idx = list(feature_names).index('proline')
except:
    mag_idx = 4
    pro_idx = 12

# 1. HAM VERİ ile K-means (k=2)
print("1. Ham veri ile k=2 kümeleme...")
labels_ham, centers_ham, inertia_ham = my_kmeans(X_train[:, [mag_idx, pro_idx]], k=2, random_state=42)

plt.figure(figsize=(14, 6))

# 1. Grafik: Ham veri ile k=2
plt.subplot(1, 2, 1)
colors = ['red', 'blue']
for cluster_idx in range(2):
    cluster_mask = labels_ham == cluster_idx
    plt.scatter(X_train[cluster_mask, mag_idx], 
                X_train[cluster_mask, pro_idx], 
                c=colors[cluster_idx], s=50, alpha=0.6,
                label=f'Küme {cluster_idx}', edgecolors='w', linewidth=0.5)

# Merkezleri çiz
plt.scatter(centers_ham[:, 0], centers_ham[:, 1], 
           c='black', marker='X', s=200, label='Merkezler', 
           edgecolors='yellow', linewidth=2, zorder=10)

plt.xlabel('Magnesium (mg)', fontsize=12, fontweight='bold')
plt.ylabel('Proline', fontsize=12, fontweight='bold')
plt.title(f'HAM VERİ - K-means (k=2)\nInertia: {inertia_ham:.2f}', 
          fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# 2. NORMALİZE VERİ ile K-means (k=3)
print("2. Normalize veri ile k=3 kümeleme...")
# Sadece magnesium ve proline özelliklerini seç ve normalize et
X_train_mag_pro = X_train[:, [mag_idx, pro_idx]]
X_test_mag_pro = X_test[:, [mag_idx, pro_idx]]

mean_mag_pro = np.mean(X_train_mag_pro, axis=0)
std_mag_pro = np.std(X_train_mag_pro, axis=0)
X_train_norm_mag_pro = (X_train_mag_pro - mean_mag_pro) / std_mag_pro

labels_norm, centers_norm, inertia_norm = my_kmeans(X_train_norm_mag_pro, k=3, random_state=42)

# Merkezleri denormalize et (grafikte orijinal ölçekte görmek için)
centers_norm_denorm = centers_norm * std_mag_pro + mean_mag_pro

plt.subplot(1, 2, 2)
colors = ['red', 'blue', 'green']
for cluster_idx in range(3):
    cluster_mask = labels_norm == cluster_idx
    plt.scatter(X_train_mag_pro[cluster_mask, 0], 
                X_train_mag_pro[cluster_mask, 1], 
                c=colors[cluster_idx], s=50, alpha=0.6,
                label=f'Küme {cluster_idx}', edgecolors='w', linewidth=0.5)

# Merkezleri çiz
plt.scatter(centers_norm_denorm[:, 0], centers_norm_denorm[:, 1], 
           c='black', marker='X', s=200, label='Merkezler', 
           edgecolors='yellow', linewidth=2, zorder=10)

plt.xlabel('Magnesium (mg)', fontsize=12, fontweight='bold')
plt.ylabel('Proline', fontsize=12, fontweight='bold')
plt.title(f'NORMALİZE VERİ - K-means (k=3)\nInertia: {inertia_norm:.2f}', 
          fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('wine_magnesium_proline_kmeans_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Grafikler kaydedildi: wine_magnesium_proline_kmeans_comparison.png")


# Bazı notlar:
# Normalizasyon olmadığı için k=2 bulundu. Çünkü büyük veriler (ör. proline) inertia'yı domine etti.
# Normalizasyon olmadığı için shilhouette skoru daha yüksek oldu. Bu şans değil, yanıltma. Çünkü pay kısmı ne kadar büyükse skor da büyük olur.
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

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

# Küme sayısı parametreleri
k_min = 2
k_true = len(np.unique(y_train))  # Gerçek sınıf sayısı
n_train = X_train_norm.shape[0]    # Train örnek sayısı

k_max = k_true + int(np.floor(np.log(n_train)))

# K means
def my_kmeans(X, k, max_iter=300, random_state=42):
    np.random.seed(random_state)
    n_samples, n_features = X.shape
    
    # 1. ADIM: Rastgele k örnek seç (başlangıç merkezleri)
    indices = np.random.choice(n_samples, k, replace=False)
    centers = X[indices].copy()
    
    # Her iterasyonda merkezler güncellenir
    for iteration in range(max_iter):
        # 2. ADIM: Her örneği en yakın merkeze ata
        distances = np.zeros((n_samples, k))
        for i in range(k):
            distances[:, i] = np.sqrt(np.sum((X - centers[i])**2, axis=1))
        
        # En yakın merkezi bul (minimum mesafe)
        labels = np.argmin(distances, axis=1)
        
        # 3. ADIM: Yeni merkezleri hesapla (her kümenin ortalaması)
        new_centers = np.zeros((k, n_features))
        for i in range(k):
            # i'nci kümeye ait örnekleri bul
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                new_centers[i] = cluster_points.mean(axis=0)
            else:
                # Eğer bir küme boşsa, rastgele bir nokta ata
                new_centers[i] = X[np.random.choice(n_samples)]
        
        # 4. ADIM: Yakınsama kontrolü (merkezler değişti mi?)
        if np.allclose(centers, new_centers):
            break
        
        centers = new_centers
    
    # 5. ADIM: Inertia hesapla
    inertia = 0
    for i in range(k):
        cluster_points = X[labels == i]
        if len(cluster_points) > 0:
            # Her noktanın merkezine olan kare uzaklığını topla
            inertia += np.sum((cluster_points - centers[i])**2)
    
    return labels, centers, inertia

labels_test, centers_test, inertia_test = my_kmeans(X_train_norm, k=3, random_state=42)

# Silhouette skoru
def my_silhouette_score(X, labels):
    n_samples = X.shape[0]
    silhouette_vals = np.zeros(n_samples)
    
    # Her örnek için silhouette değeri hesapla
    for i in range(n_samples):
        own_cluster = labels[i]
        
        # a(i): Kendi kümesindeki diğer noktalara ortalama uzaklık
        own_cluster_points = X[labels == own_cluster]
        if len(own_cluster_points) > 1:
            # Kendisi hariç diğer noktalara uzaklık
            distances_own = np.sqrt(np.sum((own_cluster_points - X[i])**2, axis=1))
            a_i = np.sum(distances_own) / (len(own_cluster_points) - 1)
        else:
            a_i = 0  # Tek başına bir kümede
        
        # b(i): En yakın diğer kümeye ortalama uzaklık
        unique_clusters = np.unique(labels)
        b_i = np.inf
        
        for cluster in unique_clusters:
            if cluster != own_cluster:
                other_cluster_points = X[labels == cluster]
                distances_other = np.sqrt(np.sum((other_cluster_points - X[i])**2, axis=1))
                avg_distance_other = np.mean(distances_other)
                b_i = min(b_i, avg_distance_other)
        
        # s(i) = (b(i) - a(i)) / max(a(i), b(i))
        if max(a_i, b_i) > 0:
            silhouette_vals[i] = (b_i - a_i) / max(a_i, b_i)
        else:
            silhouette_vals[i] = 0
    
    # Ortalama silhouette skoru
    silhouette_avg = np.mean(silhouette_vals)
    
    return silhouette_avg

silhouette_test = my_silhouette_score(X_train_norm, labels_test)

# Grafikler
inertias = []
silhouettes = []
k_values = range(k_min, k_max + 1)

for k in k_values:
    print(f"\n  k = {k}:", end=" ")
    
    # K-Means çalıştır
    labels, centers, inertia = my_kmeans(X_train_norm, k=k, random_state=42)
    inertias.append(inertia)
    print(f"Inertia = {inertia:.2f}", end=" | ")
    
    # Silhouette hesapla
    if k > 1:  # Silhouette için en az 2 küme gerekli
        silhouette = my_silhouette_score(X_train_norm, labels)
        silhouettes.append(silhouette)
        print(f"Silhouette = {silhouette:.4f}")
    else:
        silhouettes.append(0)
        print("Silhouette = N/A")

print("\n✅ Tüm k değerleri için hesaplama tamamlandı!")

# İstatistikler
print("\n📊 SONUÇLAR TABLOSU:")
print("-" * 80)
print(f"{'k':<5} {'Inertia':<15} {'Silhouette':<15}")
for i, k in enumerate(k_values):
    inertia = inertias[i]
    silhouette = silhouettes[i]
    
    print(f"{k:<5} {inertia:<15.2f} {silhouette:<15.4f}")

print("-" * 80)

# En iyi k'yı bul
best_k_silhouette = k_values[np.argmax(silhouettes)]
print(f"\n🏆 En yüksek Silhouette skoru: k = {best_k_silhouette} "
      f"(Silhouette = {max(silhouettes):.4f})")

# Grafikleri çiz
print("\n📈 Grafikler oluşturuluyor...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 1. Elbow Grafiği
ax1 = axes[0]
ax1.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8, label='Inertia')
ax1.axvline(x=k_true, color='red', linestyle='--', linewidth=2, 
            label=f'Gerçek küme sayısı (k={k_true})')
ax1.axvline(x=best_k_silhouette, color='green', linestyle='--', linewidth=2,
            label=f'En iyi Silhouette (k={best_k_silhouette})')
ax1.set_xlabel('Küme Sayısı (k)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Inertia (WCSS)', fontsize=12, fontweight='bold')
ax1.set_title('Elbow Metodu - Wine Veri Seti\n(Normalizasyonlu)', 
              fontsize=13, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(k_values)

# 2. Silhouette Grafiği
ax2 = axes[1]
ax2.plot(k_values, silhouettes, 'go-', linewidth=2, markersize=8, label='Silhouette')
ax2.axvline(x=k_true, color='red', linestyle='--', linewidth=2, 
            label=f'Gerçek küme sayısı (k={k_true})')
ax2.axhline(y=max(silhouettes), color='orange', linestyle=':', linewidth=1.5,
            label=f'Maks Silhouette = {max(silhouettes):.4f}')
ax2.set_xlabel('Küme Sayısı (k)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Silhouette Skoru', fontsize=12, fontweight='bold')
ax2.set_title('Silhouette Analizi - Wine Veri Seti\n(Normalizasyonlu)', 
              fontsize=13, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(k_values)
ax2.set_ylim([0, 1])

plt.tight_layout()
plt.savefig('wine_elbow_silhouette_normalized.png', dpi=300, bbox_inches='tight')

# Bazı notlar:
# Elbow metodunda dirsek noktası her zaman gerçek küme sayısını vermez. Bu nedenle Silhouette skoru gibi ek metrikler kullanmak faydalıdır.
# Silhouette skoru -1 ile 1 arasında değişir. 1'e yakın değerler iyi kümelenmeyi, 0 belirsizliği, -1 ise kötü kümelenmeyi gösterir.
# Silhouette skoru küme içindekilere yakın olduğunda yüksek, diğer kümelere yakın olduğunda düşük olur.
# Interia sürekli azalır çünkü küme sayısı arttıkça her küme daha küçük ve daha homojen hale gelir. Bu yüzden tek başına karar vermek için yeterli değildir.
# Interia en sonunda her noktanın kendi kümesinde tek başına kaldığı durumda sıfıra iner.
# log(n) kullanıyoruz çünkü mmantıklı değerler veriyor ve çok büyük k'lara çıkmıyoruz. (ör. veri seti 142 olursa log(n) olmazsa k = 3+142 = 145 olur)
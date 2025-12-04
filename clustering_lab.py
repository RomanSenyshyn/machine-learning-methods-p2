import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score


def main():
    # Step 2. Load the data
    iris = load_iris()
    X = iris.data
    y_true = iris.target

    # Step 3. Apply clustering algorithms
    # K-Means
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels_km = kmeans.fit_predict(X)

    # Agglomerative Clustering
    agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
    labels_agg = agg.fit_predict(X)

    # DBSCAN
    dbscan = DBSCAN(eps=0.6, min_samples=5)
    labels_db = dbscan.fit_predict(X)

    # Step 4. Evaluate clustering quality
    print("Clustering quality metrics (Silhouette, ARI):")
    for name, labels in {
        "KMeans": labels_km,
        "Agglomerative": labels_agg,
        "DBSCAN": labels_db,
    }.items():
        if len(set(labels)) > 1:
            sil = silhouette_score(X, labels)
            ari = adjusted_rand_score(y_true, labels)
            print(f"{name:15s} | Silhouette: {sil:.3f} | ARI: {ari:.3f}")
        else:
            print(f"{name:15s} | кластерів не виявлено")

    # Step 5. Visualization
    methods = {
        "KMeans": labels_km,
        "Agglomerative": labels_agg,
        "DBSCAN": labels_db,
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, (name, labels) in zip(axes, methods.items()):
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="rainbow", s=40)
        ax.set_title(name)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")

    plt.suptitle("Порівняння методів кластеризації (Iris dataset)")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


if __name__ == "__main__":
    main()



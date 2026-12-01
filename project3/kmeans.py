import os
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from plotter import plot_clusters


def run_kmeans(X, k):
    # fit k-means with k clusters and return each point's cluster and the centers
    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(X)
    centers = model.cluster_centers_
    return labels, centers


def choose_k(X, name):
    # try k = 2 to 8 and keep the k with the highest silhouette score
    best_k = 2
    best_score = -1

    for k in range(2, 9):
        labels, centers = run_kmeans(X, k)
        score = silhouette_score(X, labels)
        print(f"{name}, k = {k}: silhouette = {score:.3f}")

        if score > best_score:
            best_score = score
            best_k = k

    return best_k


def save_clusters(X, labels, k, name):
    folder = f"project3/Output/{name}/k{k}"
    os.makedirs(folder, exist_ok=True)
    for i in range(k):
        np.savetxt(f"{folder}/cluster_{i}.csv", X[labels == i], delimiter=",")


def cluster_dataset(name):
    X = np.loadtxt(f"project3/Data/{name}.csv", delimiter=",")
    best_k = choose_k(X, name)

    for k in [best_k - 1, best_k, best_k + 1]:
        labels, centers = run_kmeans(X, k)
        save_clusters(X, labels, k, name)
        plot_clusters(X, labels, centers, title=f"{name} | k = {k}")

if __name__ == '__main__':
    cluster_dataset("Dataset 1")
    cluster_dataset("Dataset 2")
    cluster_dataset("Dataset 3")
    cluster_dataset("Dataset 4")
    cluster_dataset("Dataset 5")
    cluster_dataset("Dataset 6")
    cluster_dataset("Dataset 7")
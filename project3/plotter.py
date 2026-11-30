import matplotlib.pyplot as plt


def plot_clusters(X, labels, centers=None, title=""):
    num_features = X.shape[1]
    num_clusters = max(labels) + 1

    # make a 2D or 3D plot depending on the data
    fig = plt.figure()
    if num_features == 3:
        ax = fig.add_subplot(projection="3d")
    else:
        ax = fig.add_subplot()

    # plot each cluster
    for i in range(num_clusters):
        points = X[labels == i]
        if num_features == 3:
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], label=f"Cluster {i}")
        else:
            ax.scatter(points[:, 0], points[:, 1], label=f"Cluster {i}")

    # plot the cluster centers as big black X's
    if centers is not None:
        if num_features == 3:
            ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2],
                       color="black", marker="x", s=200, label="Centers")
        else:
            ax.scatter(centers[:, 0], centers[:, 1],
                       color="black", marker="x", s=200, label="Centers")

    ax.set_title(title)
    ax.legend()
    plt.show()
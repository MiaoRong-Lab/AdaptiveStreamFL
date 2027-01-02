"""Bounded local prototypes and a server cache of recently created prototypes."""

from __future__ import annotations

import numpy as np


def posterior_mean(hits, seen):
    """Beta(1, 1) prior and Bernoulli feedback, one posterior per client."""
    return (hits + 1.0) / (seen + 2.0)


class RecentPrototypes:
    """FIFO server memory. Distances use the *previous* synchronization's scores."""

    def __init__(self, capacity, features):
        self.centers = np.empty((capacity, features))
        self.labels = np.empty(capacity, dtype=np.int64)
        self.owners = np.empty(capacity, dtype=int)
        self.count = self.cursor = 0
        self.quality = None
        self.valid = np.zeros(capacity, dtype=bool)
        self.rejected = set()

    def sync(self, pending, quality):
        # Apply negative feedback only after all predictions in the round.
        for index in self.rejected:
            self.valid[index] = False
        self.rejected.clear()
        for owner, center, label in pending:
            self.valid[self.cursor] = True
            self.centers[self.cursor] = center
            self.labels[self.cursor] = label
            self.owners[self.cursor] = owner
            self.cursor = (self.cursor + 1) % len(self.centers)
            self.count = min(self.count + 1, len(self.centers))
        self.quality = quality

    def predict(self, point, client, local_label, local_distance):
        if not self.count:
            return local_label, None
        owners = self.owners[:self.count]
        distances = np.linalg.norm(self.centers[:self.count] - point, axis=1)
        distances[(owners == client) | ~self.valid[:self.count]] = np.inf
        if self.quality is not None:
            distances *= self.quality[client] / self.quality[owners]
        best = int(np.argmin(distances))
        if distances[best] < local_distance:
            return int(self.labels[best]), best
        return local_label, None


class LocalMemory:
    """Update a matching prototype within its radius, otherwise open a new one."""

    def __init__(self, store):
        n = store.max_clusters
        self.size = len(store)
        self.center = np.empty((n, store.feature_count))
        self.label = np.empty(n, dtype=np.int64)
        self.mass = np.zeros(n)
        self.scatter = np.zeros(n)
        self.score = np.ones(n)
        self.last = np.zeros(n, dtype=int)
        self.decay_rate = store.decay_rate
        for i, cluster in enumerate(store.clusters):
            self.center[i] = cluster.centroid
            self.label[i] = cluster.label
            self.mass[i] = cluster.weight
            self.scatter[i] = cluster.weight * store.feature_count * cluster.radius ** 2

    def query(self, point, k):
        distance = np.linalg.norm(self.center[:self.size] - point, axis=1)
        neighbors = np.argsort(distance, kind="stable")[:k]
        nearest = neighbors[0]
        uncertainty = distance[nearest] / (1.0 + distance[neighbors].mean())
        return int(self.label[nearest]), distance[nearest], float(uncertainty), neighbors

    def prune(self, threshold):
        keep = np.flatnonzero(self.score[:self.size] >= threshold)
        if not len(keep):
            keep = np.array([self.score[:self.size].argmax()])
        if len(keep) != self.size:
            for field in (self.center, self.label, self.mass, self.scatter, self.score, self.last):
                field[:len(keep)] = field[keep]
            self.size = len(keep)

    def learn(self, point, label, step, neighbors, distance, scale, threshold):
        self.score[:self.size] *= 2.0 ** (-self.decay_rate)
        self.score[neighbors] += np.where(self.label[neighbors] == label, 1.0, -1.0)
        i = neighbors[0]
        radius = np.sqrt(self.scatter[i] / self.mass[i])
        if self.label[i] == label and (self.mass[i] == 1 or distance <= scale * radius):
            self.mass[i] += 1
            delta = point - self.center[i]
            self.center[i] += delta / self.mass[i]
            self.scatter[i] += np.dot(delta, point - self.center[i])
            self.last[i] = step
            self.prune(threshold)
            return False

        self.prune(threshold)
        if self.size < len(self.label):
            i = self.size
            self.size += 1
        else:
            weakest = np.flatnonzero(self.score == self.score.min())
            i = weakest[self.last[weakest].argmin()]
        self.center[i] = point
        self.label[i] = label
        self.mass[i], self.scatter[i], self.score[i], self.last[i] = 1, 0, 1, step
        return True

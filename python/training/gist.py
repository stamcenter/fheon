import os
from collections import Counter
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset


def load_cifar10_root():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(base_dir, '..', '..', 'datasets'))


def load_cifar10_subset(root, subset_size=1000, seed=42):
    train_dataset = torchvision.datasets.CIFAR10(
        root=root,
        train=True,
        download=True,
        transform=None,
    )

    rng = np.random.RandomState(seed)
    subset_indices = rng.choice(len(train_dataset), size=subset_size, replace=False)
    return train_dataset, subset_indices


def flatten_cifar_images(dataset, indices):
    data = np.array(dataset.data, dtype=np.float32)[indices] / 255.0
    n = data.shape[0]
    flat = data.reshape(n, -1)
    labels = np.array(dataset.targets, dtype=np.int64)[indices]
    return flat, labels


def compute_pairwise_distances(X):
    X = X.astype(np.float32)
    squared = np.sum(X * X, axis=1, keepdims=True)
    gram = X @ X.T
    dist2 = squared + squared.T - 2.0 * gram
    dist2 = np.maximum(dist2, 0.0)
    np.fill_diagonal(dist2, 0.0)
    return np.sqrt(dist2)


def make_thresholds(distance_matrix, quantiles=None):
    if quantiles is None:
        quantiles = np.linspace(0.1, 0.9, 9)
    n = distance_matrix.shape[0]
    upper = np.triu_indices(n, k=1)
    pairwise = distance_matrix[upper]
    thresholds = np.quantile(pairwise, quantiles)
    thresholds = np.unique(np.concatenate(([0.0], thresholds, [pairwise.max() + 1e-6])))
    return thresholds


def submodular_gain(counts, label):
    return np.sqrt(counts[label] + 1) - np.sqrt(counts[label])


def objective_value(counts, selected_indices, distance_matrix, lambd=0.25):
    utility = np.sum(np.sqrt(counts))
    if len(selected_indices) <= 1:
        diversity = 0.0
    else:
        submat = distance_matrix[np.ix_(selected_indices, selected_indices)]
        diversity = np.min(submat[np.triu_indices(len(selected_indices), k=1)])
    return utility + lambd * diversity, utility, diversity


def greedy_independent_set(threshold, distance_matrix, labels, k):
    n = len(labels)
    conflict = distance_matrix < threshold
    feasible = np.ones(n, dtype=bool)
    selected = []
    counts = np.zeros(int(labels.max() + 1), dtype=np.int64)

    while len(selected) < k:
        candidates = np.where(feasible)[0]
        if candidates.size == 0:
            break

        gains = np.array([submodular_gain(counts, labels[i]) for i in candidates], dtype=np.float32)
        best_idx = np.argmax(gains)
        best_item = candidates[best_idx]
        if gains[best_idx] <= 0.0:
            break

        selected.append(best_item)
        counts[labels[best_item]] += 1
        feasible &= ~conflict[best_item]

    return selected, counts


def gist_select(X, labels, k=100, lambd=0.25):
    n = len(labels)
    k = min(k, n)
    if k >= n:
        selected = list(range(n))
        counts = np.bincount(labels, minlength=int(labels.max() + 1))
        utility = np.sum(np.sqrt(counts))
        diversity = 0.0
        if n > 1:
            distance_matrix = compute_pairwise_distances(X)
            diversity = np.min(distance_matrix[np.triu_indices(n, k=1)])
        return {
            'selected': selected,
            'objective': utility + lambd * diversity,
            'utility': utility,
            'diversity': diversity,
            'threshold': 0.0,
        }

    distance_matrix = compute_pairwise_distances(X)
    thresholds = make_thresholds(distance_matrix)

    best_result = {
        'selected': [],
        'objective': -np.inf,
        'utility': 0.0,
        'diversity': 0.0,
        'threshold': 0.0,
    }

    for tau in thresholds:
        selected, counts = greedy_independent_set(tau, distance_matrix, labels, k)
        if len(selected) == 0:
            continue

        value, utility, diversity = objective_value(counts, selected, distance_matrix, lambd=lambd)
        if value > best_result['objective']:
            best_result.update({
                'selected': selected,
                'objective': value,
                'utility': utility,
                'diversity': diversity,
                'threshold': tau,
            })

    return best_result


def make_dataloader_from_indices(root, indices, transform, batch_size=64):
    dataset = torchvision.datasets.CIFAR10(root=root, train=True, download=False, transform=transform)
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=True), subset


def summarize_selection(selected_indices, labels):
    counts = Counter(labels[selected_indices])
    return {cls: counts[cls] for cls in sorted(counts)}


def main():
    root = load_cifar10_root()
    subset_size = 10000
    k = subset_size
    lambd = 0.25

    train_dataset, subset_indices = load_cifar10_subset(root, subset_size=subset_size, seed=42)
    X, y = flatten_cifar_images(train_dataset, subset_indices)

    print(f"Loaded CIFAR-10 training subset: {subset_size} examples")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Label distribution in subset: {Counter(y)}")

    result = gist_select(X, y, k=k, lambd=lambd)
    selected_local = np.array(result['selected'], dtype=np.int64)
    selected_global = np.array(subset_indices)[selected_local]

    print("\nGIST selection results:")
    print(f"  chosen threshold: {result['threshold']:.4f}")
    print(f"  selected examples: {len(selected_local)} / {subset_size}")
    print(f"  objective value: {result['objective']:.4f}")
    print(f"  submodular utility: {result['utility']:.4f}")
    print(f"  min pairwise distance: {result['diversity']:.4f}")
    print(f"  selected class counts: {summarize_selection(selected_local, y)}")

    loader_transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]),
    ])
    selected_loader, selected_subset = make_dataloader_from_indices(root, selected_global.tolist(), loader_transform, batch_size=64)
    print(f"\nCreated DataLoader for selected set: {len(selected_subset)} examples")
    print(f"First loader batch shape: {next(iter(selected_loader))[0].shape}")


if __name__ == '__main__':
    main()

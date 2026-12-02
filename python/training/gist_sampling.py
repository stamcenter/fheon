"""
GIST (Greedy Independent Set based submodular optimization) for dataset sampling.
Implements memory-efficient submodular optimization for diverse and balanced subset selection.
"""

import numpy as np


def estimate_thresholds(X, sample_size=1000):
    """
    Estimate distance thresholds from a random pairwise sample.
    Uses a small random subset of points to avoid computing a full O(n^2)
    distance matrix for large datasets.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        sample_size: Number of points used to estimate threshold quantiles
    
    Returns:
        1D array of sampled pairwise distances
    """
    X = X.astype(np.float32)
    n = X.shape[0]
    sample_size = min(sample_size, n)
    indices = np.random.choice(n, size=sample_size, replace=False)
    X_sample = X[indices]

    # Compute the sample distance matrix in a vectorized way
    norms = np.sum(X_sample * X_sample, axis=1, keepdims=True)
    gram = X_sample @ X_sample.T
    dist2 = norms + norms.T - 2.0 * gram
    dist2 = np.maximum(dist2, 0.0)
    upper = np.triu_indices(sample_size, k=1)
    return np.sqrt(dist2[upper])


def make_thresholds(distances_sample, quantiles=None):
    """
    Generate distance thresholds for greedy independent set algorithm.
    These thresholds partition the data into conflict groups.
    
    Args:
        distances_sample: Sample of pairwise distances
        quantiles: Quantile values for thresholds
        
    Returns:
        Array of threshold values to try
    """
    if quantiles is None:
        quantiles = np.linspace(0.1, 0.9, 9)
    
    thresholds = np.quantile(distances_sample, quantiles)
    thresholds = np.unique(np.concatenate(([0.0], thresholds, [distances_sample.max() + 1e-6])))
    return thresholds


def submodular_gain(counts, label):
    """
    Compute the submodular gain of adding a sample with a given label.
    Uses square root function for diminishing returns on class balance.
    
    Args:
        counts: Count array for each class
        label: Class label of the sample
        
    Returns:
        Gain value (scalar)
    """
    return np.sqrt(counts[label] + 1) - np.sqrt(counts[label])


def compute_distance(x1, x2, norm1, norm2):
    """
    Compute Euclidean distance between two vectors using precomputed norms.
    
    Args:
        x1, x2: Feature vectors
        norm1, norm2: Precomputed norms (sum of squares)
        
    Returns:
        Euclidean distance
    """
    return np.sqrt(np.maximum(norm1 + norm2 - 2.0 * np.dot(x1, x2), 0.0))


def objective_value(counts, selected_indices, X, norms, lambd=0.25):
    """
    Compute the objective function value combining utility and diversity.
    Utility: balanced class representation (sum of sqrt(counts))
    Diversity: minimum pairwise distance among selected samples
    
    Args:
        counts: Count array for each class
        selected_indices: Indices of selected samples
        X: Feature matrix
        norms: Precomputed norms
        lambd: Lambda parameter balancing utility and diversity
        
    Returns:
        Tuple of (objective_value, utility, diversity)
    """
    utility = np.sum(np.sqrt(counts))
    
    if len(selected_indices) <= 1:
        diversity = 0.0
    else:
        # Compute minimum pairwise distance among selected samples
        min_dist = np.inf
        for i in range(len(selected_indices)):
            for j in range(i+1, len(selected_indices)):
                idx_i, idx_j = selected_indices[i], selected_indices[j]
                dist = compute_distance(X[idx_i], X[idx_j], norms[idx_i], norms[idx_j])
                min_dist = min(min_dist, dist)
        diversity = min_dist if min_dist != np.inf else 0.0
    
    return utility + lambd * diversity, utility, diversity


def greedy_independent_set(threshold, X, norms, labels, k):
    """
    Greedy algorithm to select k samples that form an independent set under 
    the conflict relation (distance < threshold) while maximizing submodular utility.
    
    Args:
        threshold: Distance threshold for conflicts
        X: Feature matrix
        norms: Precomputed norms
        labels: Class labels for each sample
        k: Number of samples to select
        
    Returns:
        Tuple of (selected_indices, class_counts)
    """
    n = len(labels)
    feasible = np.ones(n, dtype=bool)
    selected = []
    counts = np.zeros(int(labels.max() + 1), dtype=np.int64)
    
    while len(selected) < k:
        candidates = np.where(feasible)[0]
        if candidates.size == 0:
            break
        
        # Compute gains for all feasible candidates
        gains = np.array([submodular_gain(counts, labels[i]) for i in candidates], dtype=np.float32)
        best_idx = np.argmax(gains)
        best_item = candidates[best_idx]
        
        if gains[best_idx] <= 0.0:
            break
        
        # Add selected item
        selected.append(best_item)
        counts[labels[best_item]] += 1
        
        # Mark conflicting items as infeasible using vectorized distance computation
        if threshold > 0.0:
            candidate_distances = np.sqrt(
                np.maximum(
                    norms[candidates] + norms[best_item] - 2.0 * (X[candidates] @ X[best_item]),
                    0.0
                )
            )
            feasible[candidates] &= candidate_distances >= threshold
        
        feasible[best_item] = False
    
    return selected, counts


def gist_select(X, labels, k=100, lambd=0.25):
    """
    GIST algorithm: Select k samples via submodular optimization.
    Tries multiple distance thresholds and returns the best solution.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        labels: Class labels for each sample
        k: Number of samples to select
        lambd: Lambda parameter for balancing utility and diversity
        
    Returns:
        Dictionary with selection results including selected indices and metrics
    """
    n = len(labels)
    k = min(k, n)
    
    # Precompute norms
    norms = np.sum(X * X, axis=1)
    
    if k >= n:
        selected = list(range(n))
        counts = np.bincount(labels, minlength=int(labels.max() + 1))
        utility = np.sum(np.sqrt(counts))
        diversity = 0.0
        return {
            'selected': selected,
            'objective': utility + lambd * diversity,
            'utility': utility,
            'diversity': diversity,
            'threshold': 0.0,
        }
    
    # Compute distance thresholds from a small random sample to avoid large O(n^2) cost
    distances_sample = estimate_thresholds(X, sample_size=min(1000, n))
    thresholds = make_thresholds(distances_sample)
    
    best_result = {
        'selected': [],
        'objective': -np.inf,
        'utility': 0.0,
        'diversity': 0.0,
        'threshold': 0.0,
    }
    
    # Try each threshold and keep the best solution
    for tau in thresholds:
        selected, counts = greedy_independent_set(tau, X, norms, labels, k)
        if len(selected) == 0:
            continue
        
        value, utility, diversity = objective_value(counts, selected, X, norms, lambd=lambd)
        if value > best_result['objective']:
            best_result.update({
                'selected': selected,
                'objective': value,
                'utility': utility,
                'diversity': diversity,
                'threshold': tau,
            })
    
    return best_result


def gist_sample(dataset, sample_size, lambd=0.25):
    """
    Extract and sample from a dataset using GIST algorithm.
    
    Args:
        dataset: PyTorch dataset with (image, label) pairs
        sample_size: Number of samples to select
        lambd: Lambda parameter for balancing utility and diversity
        
    Returns:
        List of selected indices
    """
    print("Extracting features from dataset...")
    
    n = len(dataset)
    global_indices = np.arange(n)

    # Map the entire dataset so the GIST selection considers all images.
    X = []
    y = []
    for img, label in dataset:
        img_array = np.array(img).astype(np.float32) / 255.0
        X.append(img_array.flatten())
        y.append(label)

    X = np.array(X)
    y = np.array(y)
    
    effective_sample_size = min(sample_size, n)
    print(f"Computing GIST selection on the full dataset ({n} samples) and selecting {effective_sample_size} images...")

    # Perform GIST selection
    result = gist_select(X, y, k=effective_sample_size, lambd=lambd)
    selected_local = np.array(result['selected'], dtype=np.int64)
    selected_global = global_indices[selected_local]
    
    print(f"GIST selection complete. Objective: {result['objective']:.4f}, "
          f"Utility: {result['utility']:.4f}, Diversity: {result['diversity']:.4f}")
    
    return selected_global.tolist()
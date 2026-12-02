import os
import numpy as np
import torchvision
from sklearn.model_selection import train_test_split


def export_cifar10_images_as_bin(output_dir,
                                 num_images=None,
                                 sample_indices=None,
                                 dataset_name='test',
                                 random_state=42,
                                 normalize=True,
                                 labels_csv_name='labels.csv'):
    """Export CIFAR-10 images to .bin files and write labels in order to labels.csv.

    By default this helper exports samples in original CIFAR-10 channel order
    (R, G, B with 1024 values per channel) and can optionally normalize the
    pixel values before writing.

    Args:
        output_dir (str): Directory where .bin files and labels.csv are written.
        num_images (int | None): Number of images to export. If None, all selected indices are exported.
        sample_indices (list[int] | None): Explicit sample indices. If provided, num_images is ignored.
        dataset_name (str): One of 'train', 'val', or 'test'.
        random_state (int): Seed for random sampling when sample_indices is None.
        normalize (bool): If True, normalize pixel values with CIFAR-10 mean/std and write float32.
        labels_csv_name (str): Name of the labels CSV file inside output_dir.

    Returns:
        tuple[list[str], list[int]]: List of written file paths and corresponding labels.
    """
    dataset_name = dataset_name.lower()
    if dataset_name not in {'train', 'val', 'test'}:
        raise ValueError("dataset_name must be one of 'train', 'val', or 'test'.")

    if dataset_name in {'train', 'val'}:
        dataset = torchvision.datasets.CIFAR10(
            root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'),
            train=True,
            download=False,
            transform=None,
        )
        if sample_indices is None:
            train_indices, val_indices = train_test_split(
                range(len(dataset)),
                train_size=0.8,
                test_size=0.2,
                shuffle=True,
                random_state=42,
            )
            sample_indices = val_indices if dataset_name == 'val' else train_indices
    else:
        dataset = torchvision.datasets.CIFAR10(
            root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets'),
            train=False,
            download=False,
            transform=None,
        )
        if sample_indices is None:
            sample_indices = list(range(len(dataset)))

    sample_indices = np.asarray(sample_indices, dtype=int).tolist()

    if num_images is not None:
        if num_images < 0:
            raise ValueError('num_images must be non-negative')
        if num_images > len(sample_indices):
            raise ValueError('num_images cannot be larger than the number of available samples.')

        rng = np.random.default_rng(random_state)
        selected = rng.choice(sample_indices, size=num_images, replace=False)
        sample_indices = selected.tolist()

    if len(sample_indices) == 0:
        raise ValueError('No sample indices were selected for export.')

    os.makedirs(output_dir, exist_ok=True)
    labels_csv_path = os.path.join(output_dir, labels_csv_name)

    width = max(3, len(str(len(sample_indices) - 1)))
    exported_paths = []
    exported_labels = []

    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

    with open(labels_csv_path, 'w', encoding='utf-8') as csv_file:
        for export_idx, sample_idx in enumerate(sample_indices):
            image, label = dataset[sample_idx]
            image_array = np.asarray(image, dtype=np.uint8)
            if image_array.ndim != 3 or image_array.shape[2] != 3:
                raise ValueError('Expected CIFAR image with 3 channels, got shape: {}'.format(image_array.shape))

            # Convert to channel-first order (C, H, W) to match the CIFAR-10 binary layout.
            image_chw = np.transpose(image_array, (2, 0, 1))

            if normalize:
                image_data = image_chw.astype(np.float32) / 255.0
                image_data = (image_data - mean[:, None, None]) / std[:, None, None]
                write_bytes = image_data.tobytes()
            else:
                write_bytes = image_chw.tobytes()

            filename = f"{export_idx:0{width}d}.bin"
            filepath = os.path.join(output_dir, filename)
            with open(filepath, 'wb') as bin_file:
                bin_file.write(write_bytes)

            exported_paths.append(filepath)
            exported_labels.append(int(label))
            csv_file.write(f"{label}\n")

    return exported_paths, exported_labels

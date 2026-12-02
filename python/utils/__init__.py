from .mnist_dataset import (
    mnist_load_data,
    mnist_create_data_loaders,
    mnist_get_features_and_labels,
    BATCH_SIZE as MNIST_BATCH_SIZE,
    N_FEAT,
    MNIST_DATA_ROOT,
)

from .mnist_training import (
    mnist_train_model,
    mnist_inference,
    DEVICE,
    NUM_EPOCHS as MNIST_NUM_EPOCHS,
    LEARNING_RATE as MNIST_LEARNING_RATE,
)

from .cifar10_dataset import (
    cifar10_load_data,
    cifar10_create_data_loaders,
    cifar10_get_features_and_labels,
    BATCH_SIZE as CIFAR10_BATCH_SIZE,
    NUM_CLASSES,
    CIFAR10_DATA_ROOT,
    TRAINING_TRANSFORM,
    VALIDATION_TRANSFORM,
)

from .cifar10_training import (
    cifar10_train_model,
    cifar10_inference,
    NUM_EPOCHS as CIFAR10_NUM_EPOCHS,
    LEARNING_RATE as CIFAR10_LEARNING_RATE,
)

from .cifar10_loader import (
    read_batch_cifar10_images,
    read_batched_cifar10_labels,
    convert_input_data,
)

__all__ = [
    # MNIST
    'mnist_load_data',
    'mnist_create_data_loaders',
    'mnist_get_features_and_labels',
    'mnist_train_model',
    'mnist_inference',
    'MNIST_BATCH_SIZE',
    'N_FEAT',
    'MNIST_DATA_ROOT',
    'MNIST_NUM_EPOCHS',
    'MNIST_LEARNING_RATE',
    
    # CIFAR10
    'cifar10_load_data',
    'cifar10_create_data_loaders',
    'cifar10_get_features_and_labels',
    'cifar10_train_model',
    'cifar10_inference',
    'CIFAR10_BATCH_SIZE',
    'NUM_CLASSES',
    'CIFAR10_DATA_ROOT',
    'TRAINING_TRANSFORM',
    'VALIDATION_TRANSFORM',
    'CIFAR10_NUM_EPOCHS',
    'CIFAR10_LEARNING_RATE',
    'read_batch_cifar10_images',
    'read_batched_cifar10_labels',
    'convert_input_data',
    
    # Common
    'DEVICE',
]


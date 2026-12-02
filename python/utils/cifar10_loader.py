import os
import struct
import numpy as np

def read_batch_cifar10_images(folder_path, start_index, batch_size, normalize=True):
    """
    Equivalent to utilsimages::readBatchCIFAR10Images in C++.
    Reads batch_size number of .bin files starting from start_index.
    
    Args:
        folder_path (str): Path to the directory containing .bin files.
        start_index (int): Index of the first image.
        batch_size (int): Number of images to read.
        normalize (bool): If True, reads as float32; otherwise reads as uint8.
        
    Returns:
        list[list[float]]: List of flattened image pixel lists of length 3072.
    """
    img_cols = 32
    img_size = 3 * img_cols * img_cols  # 3072
    mean_values = [0.4914, 0.4822, 0.4465]
    std_values = [0.2023, 0.1994, 0.2010]
    all_images = []

    for i in range(batch_size):
        file_index = start_index + i
        filename = f"{file_index:04d}.bin"
        filepath = os.path.join(folder_path, filename)
        print(f'Reading file: {filepath}')
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Error opening file: {filepath}")

        # Read the file
        if normalize:
            # Read as float32 (normalized data)
            with open(filepath, 'rb') as f:
                data = f.read(img_size * 4)
                float_pixels = struct.unpack(f'{img_size}f', data)
            all_pixels = list(float_pixels)
        else:
            # Read as uint8 (raw data)
            with open(filepath, 'rb') as f:
                data = f.read(img_size)
                uint8_pixels = list(data)
            all_pixels = [float(val) for val in uint8_pixels]

        # The C++ code reorders pixels to red, green, blue channels:
        red_channel = all_pixels[0 : img_cols * img_cols]
        green_channel = all_pixels[img_cols * img_cols : 2 * img_cols * img_cols]
        blue_channel = all_pixels[2 * img_cols * img_cols : 3 * img_cols * img_cols]

        reordered_pixels = red_channel + green_channel + blue_channel

        if normalize:
            # Already normalized in the file
            all_images.append(reordered_pixels)
        else:
            # Apply normalization
            for k in range(len(reordered_pixels)):
                channel = k // (img_cols * img_cols)
                val = reordered_pixels[k] / 255.0
                val = (val - mean_values[channel]) / std_values[channel]
                reordered_pixels[k] = val
            all_images.append(reordered_pixels)

    return all_images

def read_batched_cifar10_labels(folder_path, start_index, batch_size):
    """
    Equivalent to utilsimages::readBatchedCIFAR10Labels in C++.
    Reads labels from labels.csv starting from start_index.
    """
    label_file_path = os.path.join(folder_path, "labels.csv")
    if not os.path.exists(label_file_path):
        raise FileNotFoundError(f"Error opening label file: {label_file_path}")

    labels = []
    with open(label_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for i in range(batch_size):
        idx = start_index + i
        if idx < len(lines):
            try:
                labels.append(float(lines[idx].strip()))
            except ValueError:
                labels.append(0.0)
        else:
            labels.append(0.0)
    return labels

def convert_input_data(input_datas, batch_size, input_channels, input_size):
    """
    Equivalent to utilsbatchdata::convert_inputData in C++.
    Converts input data from [batch][inputChannels * inputSize] format
    into [inputChannels][batchSize * inputSize].
    
    Args:
        input_datas (list[list[float]] or numpy.ndarray): Input data shaped as [batch_size][input_channels * input_size].
        batch_size (int): Number of batches.
        input_channels (int): Number of input channels (e.g. 3).
        input_size (int): Size of one input channel (e.g. 1024).
        
    Returns:
        numpy.ndarray: Reshaped data of shape [input_channels][batch_size * input_size].
    """
    reshaped_data = np.zeros((input_channels, batch_size * input_size), dtype=np.float64)
    
    for ch in range(input_channels):
        for b in range(batch_size):
            input_offset = ch * input_size
            output_offset = b * input_size
            
            for i in range(input_size):
                cell_val = input_datas[b][input_offset + i]
                if abs(cell_val) < 1e-10:
                    cell_val = 0.0
                reshaped_data[ch, output_offset + i] = cell_val
                
    return reshaped_data

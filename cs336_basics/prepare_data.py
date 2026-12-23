

from os import mkdir
from pathlib import Path

import numpy as np

from cs336_basics import tokenizer


def split_dataset(input_path, train_path, valid_path, train_ratio=0.9):
    """
    Splits the dataset into training and validation sets based on the specified ratio.

    Args:
        input_path (str): Path to the input dataset file.
        train_path (str): Path to save the training dataset file.
        valid_path (str): Path to save the validation dataset file.
        train_ratio (float): Ratio of data to be used for training (default is 0.9).
    """
    # Load the entire dataset
    dataset = Path(input_path).read_text()
    split_index = int(len(dataset) * train_ratio)
    pos= dataset.find("<|endoftext|>",split_index)
    if pos == -1:
        raise ValueError("End-of-sequence token '<|endoftext|>' not found in the dataset.")
    split_index = pos + len("<|endoftext|>")
    train_data = dataset[:split_index]
    valid_data = dataset[split_index:]
    Path(train_path).write_text(train_data)
    Path(valid_path).write_text(valid_data)
def encode_dataset(input_path, output_path, tokenizer):
    """
    Encodes the dataset using the provided tokenizer and saves it as a binary file.

    Args:
        input_path (str): Path to the input dataset file.
        output_path (str): Path to save the encoded binary dataset file.
        tokenizer (Tokenizer): An instance of the Tokenizer class for encoding.
    """
    # Load the dataset
    dataset = Path(input_path).read_text()
    # Encode the dataset
    tokenizer = tokenizer.Tokenizer.from_files("results/tinystories/vocab.pkl", "results/tinystories/merges.pkl", special_tokens=["<|endoftext|>"])
    encoded_data = tokenizer.encode(dataset)
    # Save the encoded data as a binary file
    encoded_dataset = np.array(encoded_data, dtype=np.uint32)
    encoded_dataset.tofile(output_path)

def main():
    input_path = "tests/fixtures/tinystories_sample_5M.txt"
    Root = Path(__file__).resolve().parent.parent
    train_path = Root / "data" / "train.txt"
    valid_path = Root / "data" / "valid.txt"
    train_path.parent.mkdir(parents=True, exist_ok=True)
    valid_path.parent.mkdir(parents=True, exist_ok=True)
    split_dataset(input_path, train_path, valid_path)
    encode_dataset(train_path, Root / "train.bin", tokenizer)
    encode_dataset(valid_path, Root / "verify.bin", tokenizer)

if __name__ == "__main__":
    main()

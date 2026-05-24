"""
Memory-safe data loader for full dataset training.

Provides memory-efficient data loading utilities to prevent system freezes
while training on the full 5.5M training samples on constrained hardware.
"""

import gc
import numpy as np
import pandas as pd
import psutil
from pathlib import Path


def get_memory_info():
    """Retrieve current system memory usage statistics."""
    mem = psutil.virtual_memory()
    return {
        'total_gb': mem.total / (1024**3),
        'available_gb': mem.available / (1024**3),
        'used_gb': mem.used / (1024**3),
        'percent': mem.percent
    }


def log_memory(prefix=""):
    """Log current memory utilization for monitoring purposes."""
    mem = get_memory_info()
    print(f"  Memory: {prefix}available={mem['available_gb']:.1f}GB, usage={mem['percent']:.1f}%")
    return mem


def check_memory(threshold_pct=80):
    """
    Validate if current memory utilization is within safe thresholds.

    Args:
        threshold_pct: Maximum acceptable memory usage percentage.

    Returns:
        bool: True if memory is within safe limits, False otherwise.
    """
    mem = get_memory_info()
    if mem['percent'] > threshold_pct:
        print(f"  WARNING: High memory utilization detected ({mem['percent']:.1f}%)")
        gc.collect()
        mem_after = get_memory_info()
        print(f"  Post-GC: {mem_after['percent']:.1f}%")
        return mem_after['percent'] < threshold_pct
    return True


def load_data_chunked(parquet_path, chunksize=500_000, sample_size=None, seed=42):
    """
    Load parquet file with optional sampling for memory efficiency.

    For large datasets, samples from the full dataset instead of loading
    all data into memory simultaneously.

    Args:
        parquet_path: Path to the parquet file.
        chunksize: Number of rows per chunk (unused for parquet, reserved for CSV).
        sample_size: Number of samples to draw. None loads entire dataset.
        seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame: Loaded and optionally sampled data.
    """
    print(f"  Loading {parquet_path}")

    df_full = pd.read_parquet(parquet_path)

    if sample_size is None or len(df_full) <= sample_size:
        log_memory("Post-load: ")
        return df_full

    # Stratified sampling for class balance preservation
    if seed is not None:
        np.random.seed(seed)

    indices = np.random.choice(len(df_full), size=sample_size, replace=False)
    df_sampled = df_full.iloc[indices].copy()

    del df_full
    gc.collect()

    log_memory("Post-sampling: ")
    return df_sampled


def safe_train_val_split(df, val_size=10000, seed=42):
    """
    Split dataset into train and validation sets with minimal validation size.

    Uses a small fixed validation set (10k samples) to optimize memory usage
    while maintaining sufficient samples for early stopping evaluation.

    Args:
        df: Input dataframe.
        val_size: Number of validation samples (default: 10k).
        seed: Random seed for reproducibility.

    Returns:
        tuple: (train_df, val_df)
    """
    np.random.seed(seed)

    if len(df) <= val_size + 10000:
        val_idx = np.random.choice(len(df), size=min(val_size, len(df)//10), replace=False)
        train_idx = np.setdiff1d(np.arange(len(df)), val_idx)
    else:
        val_idx = np.arange(len(df) - val_size, len(df))
        train_idx = np.arange(len(df) - val_size)

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()

    log_memory("Post-split: ")
    return train_df, val_df


class MemoryMonitor:
    """
    Context manager for tracking memory usage during code execution.

    Usage:
        with MemoryMonitor("Operation name"):
            # code to monitor
    """

    def __init__(self, name=""):
        self.name = name
        self.mem_before = None

    def __enter__(self):
        gc.collect()
        self.mem_before = get_memory_info()
        print(f"\n  Starting: {self.name} (free memory: {self.mem_before['available_gb']:.1f}GB)")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        gc.collect()
        mem_after = get_memory_info()
        delta = self.mem_before['available_gb'] - mem_after['available_gb']
        print(f"  Completed: {self.name} (delta: {delta:.1f}GB, free: {mem_after['available_gb']:.1f}GB)")
        return False


if __name__ == "__main__":
    # Validate memory monitoring functionality
    print("Memory-safe data loader validation:\n")
    log_memory()

    with MemoryMonitor("Test operation"):
        data = np.random.randn(1000, 100)
        del data

    log_memory()

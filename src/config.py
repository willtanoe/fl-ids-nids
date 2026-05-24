"""FL-XGB: Configuration constants."""

from pathlib import Path
import gc

BASE_DIR    = Path(__file__).parent.parent
DATA_DIR    = BASE_DIR / "dataset-raw"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "results" / "logs"

TRAIN_CSV  = DATA_DIR / "train" / "train.csv"
VAL_CSV    = DATA_DIR / "validation" / "validation.csv"
TEST_CSV   = DATA_DIR / "test" / "test.csv"

# ═══════════════════════════════════════════════════════════════════════════════
# HARDWARE CONFIGURATION
# Resource allocation optimized for Ryzen 7 5700X (8 cores / 16 threads)
# Maintains sufficient resources for OS and background applications
# ═══════════════════════════════════════════════════════════════════════════════

CPU_THREADS    = 4          # Training thread pool size (4 cores reserved for training)
GPU_DEVICE     = "cuda"     # GPU acceleration for CNN/MLP baselines only
XGB_DEVICE     = "cpu"      # Tree-based models use CPU histogram method
LGB_DEVICE     = "cpu"      # Tree-based models use CPU histogram method

NUM_CLIENTS    = 5          # Federated learning client count
FL_ROUNDS      = 10         # FL training rounds (10 for testing, 50 for production)
LOCAL_EPOCHS   = 5          # Local training iterations per round
FRACTION_FIT   = 1.0        # Proportion of clients participating per round

DIRICHLET_ALPHA = 1.0        # Non-IID data distribution parameter

# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY OPTIMIZATION PARAMETERS
# Tuned for 16GB RAM systems with multi-tasking requirements
# ═══════════════════════════════════════════════════════════════════════════════
LOW_MEM_MODE          = True
TRAIN_SUBSAMPLE_RATIO = 1.0    # 1.0 = full dataset, 0.25 = quick iteration
VAL_SAMPLE_SIZE       = 10000  # Validation set size for early stopping
TEST_SAMPLE_SIZE      = None   # None = full test set
USE_FLOAT32           = True   # Reduce memory footprint by 50%

XGB_PARAMS = {
    "objective":          "multi:softprob",
    "num_class":          34,
    "tree_method":        "hist",
    "device":             "cpu",
    "max_depth":          8,
    "learning_rate":      0.1,
    "n_estimators":       200,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "min_child_weight":    1,
    "reg_alpha":          0.1,
    "reg_lambda":         1.0,
    "random_state":       42,
    "verbosity":          0,
    "n_jobs":             CPU_THREADS,
    "max_bin":            256,           # Smaller bins reduce memory usage
}

LGB_PARAMS = {
    "objective":          "multiclass",
    "num_class":          34,
    "boosting_type":      "gbdt",
    "device":             "cpu",
    "max_depth":          8,
    "num_leaves":         127,
    "learning_rate":      0.1,
    "n_estimators":       200,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "min_child_samples":  20,
    "reg_alpha":          0.1,
    "reg_lambda":         1.0,
    "random_state":       42,
    "verbose":            -1,
    "n_jobs":             CPU_THREADS,
    "force_col_wise":     True,          # Memory-efficient column-wise histogram
    "max_bin":            256,           # Smaller bins reduce memory usage
}

SEED = 42

# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY UTILITIES
# Helper functions for memory monitoring and management
# ═══════════════════════════════════════════════════════════════════════════════
import psutil

def get_memory_info():
    """Retrieve current system memory usage statistics."""
    mem = psutil.virtual_memory()
    return {
        'total_gb': mem.total / (1024**3),
        'available_gb': mem.available / (1024**3),
        'used_gb': mem.used / (1024**3),
        'percent': mem.percent
    }

def cleanup_memory():
    """Force garbage collection to free unreferenced memory."""
    gc.collect()

def check_memory_threshold(threshold_pct=80):
    """
    Validate if system memory usage is within safe thresholds.

    Args:
        threshold_pct: Maximum acceptable memory percentage.

    Returns:
        bool: True if memory is within safe limits.
    """
    mem = psutil.virtual_memory()
    if mem.percent > threshold_pct:
        print(f"Memory usage elevated: {mem.percent:.1f}%")
        cleanup_memory()
        return False
    return True

print(f"Memory: {get_memory_info()['available_gb']:.1f}GB available")

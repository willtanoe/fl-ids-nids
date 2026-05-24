"""Flower App configuration (FL-specific settings)."""

# ═══════════════════════════════════════════════════════════════════════════════
# HARDWARE CONFIGURATION
# Round-Robin strategy: only 1 client trains per round
# Therefore n_jobs=1 is sufficient (1 core per training operation)
# Remaining cores available for OS and background applications
# ═══════════════════════════════════════════════════════════════════════════════

CPU_THREADS = 1  # Single-threaded training (Round-Robin = 1 client at a time)

# ═══════════════════════════════════════════════════════════════════════════════
# FEDERATED LEARNING PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════
NUM_CLIENTS = 5
FL_ROUNDS = 10              # Training rounds (10 for testing, 50 for production)
TREES_PER_ROUND = 20       # Trees added per client per round (10 x 20 = 200 total)
FRACTION_FIT = 1.0
LOCAL_EPOCHS = 5

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL HYPERPARAMETERS
# XGBoost configuration for histogram-based gradient boosting
# ═══════════════════════════════════════════════════════════════════════════════
XGB_PARAMS = {
    "objective":          "multi:softprob",
    "num_class":          34,
    "tree_method":        "hist",
    "device":             "cpu",
    "max_depth":          8,
    "learning_rate":      0.1,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "min_child_weight":   1,
    "reg_alpha":          0.1,
    "reg_lambda":         1.0,
    "random_state":       42,
    "verbosity":          0,
    "n_jobs":             CPU_THREADS,
    "max_bin":            256,           # Reduced bin count for memory efficiency
}

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL HYPERPARAMETERS
# LightGBM configuration for histogram-based gradient boosting
# ═══════════════════════════════════════════════════════════════════════════════
LGB_PARAMS = {
    "objective":          "multiclass",
    "num_class":          34,
    "boosting_type":      "gbdt",
    "device":             "cpu",
    "max_depth":          8,
    "num_leaves":         127,
    "learning_rate":      0.1,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "min_child_samples":  20,
    "reg_alpha":          0.1,
    "reg_lambda":         1.0,
    "random_state":       42,
    "verbose":            -1,
    "n_jobs":             CPU_THREADS,
    "force_col_wise":     True,        # Memory-efficient column-wise histogram
    "max_bin":            256,        # Reduced bin count for memory efficiency
}

SEED = 42
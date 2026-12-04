import sys
import numpy as np

def get_size_deep(obj, seen=None):
    """Approximate deep size in bytes of nested dicts/lists/tuples/numpy arrays."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        size = obj.nbytes
    elif isinstance(obj, dict):
        size = sys.getsizeof(obj) + sum(get_size_deep(k, seen) + get_size_deep(v, seen)
                                        for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)):
        size = sys.getsizeof(obj) + sum(get_size_deep(item, seen) for item in obj)
    else:
        size = sys.getsizeof(obj)
    return size

def format_bytes(n_bytes):
    """Format a byte count as a human-readable string (KB, MB, GB)."""
    for unit in ["B", "KB", "MB", "GB"]:
        if n_bytes < 1024:
            break
        n_bytes /= 1024
    size_str = f"{n_bytes:.1f} {unit}"
    return size_str
import time

def select_features(method_name, X, y, time_limit=None, max_features=10, random_state=42):
    if method_name == "sfs":
        from src.feature_selection.sfs import sfs
        return sfs(X, y, time_limit=time_limit, max_features=max_features, random_state=random_state)
    else:
        raise ValueError(f"Unknown feature selection method: {method_name}")

def timed_out(time_limit, start_time) -> bool:
    if time_limit is None:
        return False
    elapsed = time.monotonic() - start_time
    if elapsed >= time_limit:
        return True
    return False

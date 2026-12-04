import time


def select_features(method_name, X, y, time_limit=None, max_features=10, random_state=42, **kwargs):
    """Dispatch to a feature selection method.

    * "sokolov"      - regularized SFS exactly like the MATLAB code (per-step mode)
    * "sokolov_fig2" - regularized SFS as drawn in paper Fig. 2 (mode of full sequences)
    * "sfs"          - legacy plain SFS with the AutoGluon proxy model
    """
    if method_name == "sokolov":
        from src.phase0.feature_selection.sfs import regularized_sfs
        return regularized_sfs(X, y, max_steps=max_features, random_state=random_state,
                               time_limit=time_limit, **kwargs)
    if method_name == "sokolov_fig2":
        from src.phase0.feature_selection.sfs import fig2_sfs
        return fig2_sfs(X, y, max_steps=max_features, random_state=random_state, **kwargs)
    if method_name == "sfs":
        from src.phase0.feature_selection.sfs import sfs
        return sfs(X, y, time_limit=time_limit, max_features=max_features, random_state=random_state)
    raise ValueError(f"Unknown feature selection method: {method_name}")


def timed_out(time_limit, start_time) -> bool:
    if time_limit is None:
        return False
    return (time.monotonic() - start_time) >= time_limit

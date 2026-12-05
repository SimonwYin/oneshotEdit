"""State-transition and Fisher-cache helpers for one-shot editing."""

import random


def participant_count(rho, active_count):
    """Return the bounded subsample size for an active-client population."""
    if active_count < 0:
        raise ValueError("active_count must be non-negative")
    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1]")
    if active_count == 0:
        return 0
    return min(active_count, max(1, int(rho * active_count)))


def _unique_client_ids(client_ids, field_name):
    result = []
    seen = set()
    for client_id in client_ids:
        client_id = int(client_id)
        if client_id in seen:
            raise ValueError(
                f"Duplicate client {client_id} in {field_name} request.")
        seen.add(client_id)
        result.append(client_id)
    return result


def apply_atomic_subsample_edit(active_clients, selected_clients, entered,
                                exited, rho, rng=None):
    """Apply one mixed edit request without exposing an intermediate model.

    Exits and entries are coupled sequentially to the existing uniform
    subsample, but the caller commits and aggregates only the final state.
    The transition preserves a uniform subsample for the current active set.
    """
    rng = rng or random
    active = _unique_client_ids(active_clients, "active-client")
    selected = _unique_client_ids(selected_clients, "selected-client")
    entered = _unique_client_ids(entered, "entered")
    exited = _unique_client_ids(exited, "exited")

    conflicts = set(entered).intersection(exited)
    if conflicts:
        raise ValueError(
            "The same client cannot enter and exit in one atomic request: "
            f"{sorted(conflicts)}")
    inactive_exits = [client_id for client_id in exited
                      if client_id not in active]
    if inactive_exits:
        raise ValueError(
            f"Cannot exit inactive clients: {inactive_exits}")
    duplicate_entries = [client_id for client_id in entered
                         if client_id in active]
    if duplicate_entries:
        raise ValueError(
            f"Cannot enter already-active clients: {duplicate_entries}")
    if not set(selected).issubset(active):
        raise ValueError("selected_clients must be a subset of active_clients")

    selected_before = set(selected)

    # Apply all removals to the coupled sample. For one removal, the target
    # size can fall by at most one because rho is bounded by one.
    for client_id in exited:
        active.remove(client_id)
        if client_id in selected:
            selected.remove(client_id)
        target = participant_count(rho, len(active))
        while len(selected) > target:
            selected.remove(rng.choice(selected))
        while len(selected) < target:
            candidates = [item for item in active if item not in selected]
            selected.append(rng.choice(candidates))

    # Couple each arrival to the current sample. This is the standard
    # reservoir-sampling replacement for an unchanged target size. When the
    # target grows, adding either the entrant or a uniformly chosen complement
    # gives the correct uniform sample of the larger size.
    for client_id in entered:
        old_size = len(selected)
        active.append(client_id)
        target = participant_count(rho, len(active))
        if target == old_size:
            if target and rng.random() < target / len(active):
                selected.remove(rng.choice(selected))
                selected.append(client_id)
        elif target == old_size + 1:
            if rng.random() < target / len(active):
                selected.append(client_id)
            else:
                candidates = [item for item in active
                              if item not in selected and item != client_id]
                selected.append(rng.choice(candidates))
        else:
            # Defensive fallback for a future nonstandard participant-count
            # policy. The current floor(rho*M) policy changes by at most one.
            while len(selected) > target:
                selected.remove(rng.choice(selected))
            while len(selected) < target:
                candidates = [item for item in active if item not in selected]
                selected.append(rng.choice(candidates))

    if not active:
        raise ValueError("An edit request cannot remove every active client.")
    target = participant_count(rho, len(active))
    if len(selected) != target or not set(selected).issubset(active):
        raise RuntimeError("Atomic edit produced an invalid participant set.")
    changed = set(selected) != selected_before
    return active, selected, target, changed


def scale_cached_fisher(fisher_kfac, fisher_diag, old_weight, new_weight):
    """Rescale a dense cached Fisher from one client weight to another.

    The repository stores Diag Fisher as ``p * F``. Its K-FAC convention
    stores ``p * A`` and ``p * G`` for two-factor blocks, and ``p**2 * D``
    for one-tensor diagonal fallbacks. This function preserves that convention
    while reusing a cached client artifact after the participant count changes.
    """
    old_weight = float(old_weight)
    new_weight = float(new_weight)
    if old_weight == 0 and new_weight == 0:
        return fisher_kfac, fisher_diag
    if old_weight <= 0:
        raise ValueError(
            "A Fisher cache with a non-positive old weight cannot be restored; "
            "recompute it from the client's data instead.")
    if new_weight <= 0:
        raise ValueError(
            "Selected clients must have a positive Fisher weight.")

    ratio = new_weight / old_weight
    if ratio == 1.0:
        return fisher_kfac, fisher_diag

    if not hasattr(fisher_diag, "mul_"):
        raise TypeError("The cached Diag Fisher must be a dense tensor.")
    normalized_blocks = {}
    for layer_id, values in fisher_kfac.data.items():
        if hasattr(values, "mul_"):
            normalized_blocks[layer_id] = values
            continue
        dense_values = list(values)
        if not dense_values or not all(
                hasattr(value, "mul_") for value in dense_values):
            raise TypeError(
                "Only dense, uncompressed Fisher caches can be rescaled.")
        normalized_blocks[layer_id] = dense_values

    # Mutate only after the whole representation has been validated, so an
    # unsupported block cannot leave the cache partially rescaled.
    fisher_diag.mul_(ratio)
    for layer_id, values in normalized_blocks.items():
        if hasattr(values, "mul_"):
            values.mul_(ratio * ratio)
            continue
        factor = ratio if len(values) > 1 else ratio * ratio
        for value in values:
            value.mul_(factor)
        fisher_kfac.data[layer_id] = values
    return fisher_kfac, fisher_diag

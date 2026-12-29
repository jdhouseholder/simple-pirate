import numpy as np

from .parameters import solve_system_parameters


def random_db(entries, bits_per_entry):
    params = solve_system_parameters(entries, bits_per_entry)
    return np.random.randint(
        0,
        1 << params.bits_per_entry,
        size=params.entries * params.db_entries_per_logical_entry,
        dtype=np.uint64,
    )

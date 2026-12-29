import math
from dataclasses import dataclass
from operator import index

from .config_table import _config_table


@dataclass
class Parameters:
    lwe_secret_dimension: int  # N

    entries: int
    bits_per_entry: int

    db_rows: int  # L
    db_cols: int  # M

    logq: int
    plaintext_modulus: int

    delta: int

    db_entries_per_zp_element: int  # if log(p) > bits_per_entry
    zp_elements_per_db_entry: int  # if bits_per_entry > log(p)
    db_entries_per_logical_entry: int

    communication_x: int

    compression_basis: int
    compression_squishing: int
    compression_columns: int

    @property
    def zp_elements_per_logical_entry(self):
        return self.zp_elements_per_db_entry * self.db_entries_per_logical_entry


@dataclass
class ElementConfig:
    zp_elements: int
    zp_elements_per_db_entry: int
    db_entries_per_zp_element: int
    zp_elements_per_logical_entry: int


def compute_required_zp_elements(
    entries, bits_per_entry, db_entries_per_logical_entry, mod_p
):
    entries = index(entries)
    bits_per_entry = index(bits_per_entry)
    db_entries_per_logical_entry = index(db_entries_per_logical_entry)
    mod_p = index(mod_p)
    if min(entries, bits_per_entry, db_entries_per_logical_entry) < 1 or mod_p < 2:
        raise ValueError("Record dimensions must be positive and mod_p at least 2")

    entries_per_element = (mod_p.bit_length() - 1) // bits_per_entry
    if entries_per_element:
        if db_entries_per_logical_entry != 1:
            raise ValueError("Cannot pack multi-word records into one element")
        return ElementConfig(
            zp_elements=(entries + entries_per_element - 1) // entries_per_element,
            zp_elements_per_db_entry=1,
            db_entries_per_zp_element=entries_per_element,
            zp_elements_per_logical_entry=1,
        )

    # Count the base-p digits needed for the largest possible word.
    digits = 1
    capacity = mod_p
    while capacity < 1 << bits_per_entry:
        digits += 1
        capacity *= mod_p
    per_record = digits * db_entries_per_logical_entry
    return ElementConfig(
        zp_elements=entries * per_record,
        zp_elements_per_db_entry=digits,
        db_entries_per_zp_element=0,
        zp_elements_per_logical_entry=per_record,
    )


def compute_database_shape(element_config):
    elements = index(element_config.zp_elements)
    stride = index(element_config.zp_elements_per_logical_entry)
    if elements <= 0 or stride <= 0:
        raise ValueError("Element count and record height must be positive")
    rows = math.isqrt(elements)
    rows += -rows % stride
    cols = (elements + rows - 1) // rows
    return rows, cols


def _configurations(lwe_secret_dimension, logq):
    rows = [
        row
        for row in _config_table
        if lwe_secret_dimension == 1 << row["logn"] and logq == row["logq"]
    ]
    if not rows:
        raise ValueError("Unsupported lwe_secret_dimension or logq")
    return rows


def pick_parameters(lwe_secret_dimension, logq, samples):
    if index(samples) <= 0:
        raise ValueError("samples must be positive")
    for row in _configurations(lwe_secret_dimension, logq):
        if samples <= 1 << row["logm"]:
            return row["sigma"], row["p_simple"]
    return None, None


def solve_system_parameters(
    entries,
    bits_per_entry,
    lwe_secret_dimension=1024,
    logq=32,
) -> Parameters:
    entries = index(entries)
    bits_per_entry = index(bits_per_entry)
    lwe_secret_dimension = index(lwe_secret_dimension)
    logq = index(logq)
    if entries < 1 or bits_per_entry < 1:
        raise ValueError("entries and bits_per_entry must be positive")
    if bits_per_entry > 64 and bits_per_entry % 64:
        raise ValueError("Records larger than 64 bits must be multiples of 64 bits")
    words = max(1, bits_per_entry // 64)
    bits_per_entry = min(bits_per_entry, 64)

    # Each table row has its own packing capacity and maximum column count.
    # A layout computed with a different modulus can be too wide or too small.
    for config in _configurations(lwe_secret_dimension, logq):
        mod_p = config["p_simple"]
        layout = compute_required_zp_elements(entries, bits_per_entry, words, mod_p)
        rows, cols = compute_database_shape(layout)
        if cols > 1 << config["logm"]:
            continue

        squishing = 3
        return Parameters(
            lwe_secret_dimension=lwe_secret_dimension,
            entries=entries,
            bits_per_entry=bits_per_entry,
            db_entries_per_logical_entry=words,
            db_rows=rows,
            db_cols=cols,
            logq=logq,
            plaintext_modulus=mod_p,
            delta=(1 << logq) // mod_p,
            db_entries_per_zp_element=layout.db_entries_per_zp_element,
            zp_elements_per_db_entry=layout.zp_elements_per_db_entry,
            communication_x=layout.zp_elements_per_db_entry,
            compression_basis=10,
            compression_squishing=squishing,
            compression_columns=(cols + squishing - 1) // squishing,
        )

    raise ValueError("Database exceeds the supported column count for all parameters")

import operator
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import lib, supa_fast
from .parameters import Parameters, solve_system_parameters

__all__ = [
    "OfflineData",
    "Parameters",
    "QueryState",
    "SimplePirClient",
    "SimplePirServer",
    "process_database",
    "solve_system_parameters",
]


@dataclass
class OfflineData:
    A_key: bytes
    hint: np.ndarray


def process_database(parameters: Parameters, og_db: np.ndarray):
    """Encode a flat sequence of unsigned words, keeping each record in one column."""
    words = parameters.db_entries_per_logical_entry
    bits = parameters.bits_per_entry
    values = np.asarray(og_db)
    if values.shape != (parameters.entries * words,):
        raise ValueError(
            f"Expected a flat database of {parameters.entries * words} words"
        )
    if values.dtype.kind not in "biu":
        raise ValueError("Database entries must be integers")
    if values.min() < 0 or int(values.max()) >= 1 << bits:
        raise ValueError(f"Database entries must fit in {bits} unsigned bits")

    cols = parameters.db_cols
    db = np.zeros((parameters.db_rows, cols), dtype=np.uint32)
    packed = parameters.db_entries_per_zp_element
    if packed:
        # Each successive field occupies higher bits in the same element.
        flat = db.ravel()
        for i in range(packed):
            field = values[i::packed].astype(np.uint32, copy=False)
            flat[: field.size] |= field << (i * bits)
    else:
        # Split each word vertically, least significant digit first. Work on
        # one row of records at a time so read-only mapped inputs stay intact.
        digits = parameters.zp_elements_per_db_entry
        grid = db.reshape(-1, words, digits, cols)
        records = values.reshape(-1, words)
        for row, start in enumerate(range(0, parameters.entries, cols)):
            block = records[start : start + cols].T.astype(np.uint64)
            for i in range(digits):
                grid[row, :, i, : block.shape[1]] = block % parameters.plaintext_modulus
                block //= parameters.plaintext_modulus
    return db


def _check_matrix(name, matrix, shape):
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.dtype != np.uint32
        or matrix.shape != shape
    ):
        raise ValueError(f"{name} must be a uint32 matrix of shape {shape}")


def _effective_index(parameters, index):
    if not 0 <= index < parameters.entries:
        raise IndexError("Record index out of range")
    return index // max(1, parameters.db_entries_per_zp_element)


def _record_rows(parameters, effective_index):
    stride = parameters.zp_elements_per_logical_entry
    start = (effective_index // parameters.db_cols) * stride
    return slice(start, start + stride)


def _partition_rows(parameters, count):
    """Split on whole records, with any remaining rows in the last partition."""
    stride = parameters.zp_elements_per_logical_entry
    groups = parameters.db_rows // stride
    if not 1 <= count <= groups:
        raise ValueError(f"Expected between 1 and {groups} partitions")
    size = (groups // count) * stride
    for i in range(count):
        stop = parameters.db_rows if i == count - 1 else (i + 1) * size
        yield slice(i * size, stop)


class SimplePirServer:
    def __init__(self, parameters: Parameters, db: np.ndarray, use_numba=True):
        self.parameters = parameters
        self.use_numba = use_numba

        if (
            parameters.plaintext_modulus > (1 << parameters.compression_basis)
            or parameters.logq
            < parameters.compression_basis * parameters.compression_squishing
        ):
            raise ValueError("Unable to squish db.")

        self.db = process_database(parameters, db)
        self.A_key = lib.random_key()
        self.A = lib.shake_rand_mat(
            key=self.A_key,
            rows=parameters.db_cols,
            lwe_secret_dim=parameters.lwe_secret_dimension,
        )

        self.db -= parameters.plaintext_modulus // 2
        if self.use_numba:
            self.hint = supa_fast.matmul_u32_tiled(self.db, self.A)
        else:
            self.hint = self.db @ self.A
        self.db += parameters.plaintext_modulus // 2

        self.db = lib.squish(
            self.db,
            basis=parameters.compression_basis,
            delta=parameters.compression_squishing,
        )

    def get_offline_data(self):
        return OfflineData(A_key=self.A_key, hint=self.hint)

    def _answer(self, db, query):
        compression = self.parameters.compression_squishing
        basis = self.parameters.compression_basis
        _check_matrix("query", query, (db.shape[1] * compression, 1))
        if self.use_numba:
            result = supa_fast.matvec_packed_fused(db, query, basis, compression)
        else:
            result = lib.matrix_mul_vec_packed(
                db, query, self.parameters.plaintext_modulus, basis, compression
            )
        return result.astype(np.uint32)

    def answer(self, queries: Sequence[np.ndarray]):
        """Answer each query independently, in the order supplied."""
        if len(queries) == 0:
            raise ValueError("At least one query is required")
        return [self._answer(self.db, query) for query in queries]

    def answer_partitioned(self, queries: Sequence[np.ndarray]):
        """Answer one query per disjoint row range in a single database scan."""
        partitions = _partition_rows(self.parameters, len(queries))
        return np.vstack(
            [
                self._answer(self.db[rows], query)
                for rows, query in zip(partitions, queries, strict=True)
            ]
        )


@dataclass(repr=False)
class QueryState:
    """Private client state. Only the separate query vector goes to the server."""

    index: int
    effective_index: int
    query: np.ndarray
    secret: np.ndarray


class SimplePirClient:
    def __init__(self, parameters: Parameters, offline_data: OfflineData):
        self.parameters = parameters
        _check_matrix(
            "hint",
            offline_data.hint,
            (parameters.db_rows, parameters.lwe_secret_dimension),
        )
        self.A = lib.shake_rand_mat(
            key=offline_data.A_key,
            rows=parameters.db_cols,
            lwe_secret_dim=parameters.lwe_secret_dimension,
        )
        self.hint = offline_data.hint

    def query(self, index: int):
        index = operator.index(index)
        params = self.parameters
        effective_index = _effective_index(params, index)
        secret = lib.rand_mat(params.lwe_secret_dimension, 1, params.logq)
        err = lib.gauss_mat(params.db_cols, 1)
        query = self.A @ secret
        query += err.astype(np.uint32)
        query[effective_index % params.db_cols] += params.delta

        padding = -params.db_cols % params.compression_squishing
        if padding:
            query = np.vstack([query, np.zeros((padding, 1), dtype=np.uint32)])

        return QueryState(
            index=index, effective_index=effective_index, query=query, secret=secret
        ), query

    def query_partitioned(self, indices: Sequence[int]):
        """Build one query per partition, in ascending partition order."""
        partitions = _partition_rows(self.parameters, len(indices))
        for rows, index in zip(partitions, indices, strict=True):
            effective = _effective_index(self.parameters, operator.index(index))
            target = _record_rows(self.parameters, effective)
            if target.start < rows.start or target.stop > rows.stop:
                raise ValueError(
                    "Each index must belong to its corresponding partition"
                )
        states, queries = zip(*(self.query(i) for i in indices))
        return states, queries

    def recover(self, query_state: QueryState, answer: np.ndarray):
        """Recover a single word or, for records wider than 64 bits, a list of words."""
        words = self.recover_large_record(query_state, answer)
        return words[0] if len(words) == 1 else words

    def recover_large_record(self, query_state: QueryState, answer: np.ndarray):
        """Recover a record as a list of words, including for one-word records."""
        params = self.parameters
        _check_matrix("answer", answer, (params.db_rows, 1))
        rows = _record_rows(params, query_state.effective_index)

        # The hint uses centered database entries, the packed answer uses
        # unsigned ones. Center the answer in Z_q before removing the hint.
        mod_p = params.plaintext_modulus
        center = mod_p // 2
        query_sum = int(query_state.query[: params.db_cols].sum(dtype=np.uint64))
        offset = (center * query_sum) % (1 << params.logq)
        residual = (
            answer[rows] - np.uint32(offset) - self.hint[rows] @ query_state.secret
        )

        # Read the centered representative before rounding. q need not be a
        # multiple of delta, so adding q before rounding can change a digit.
        centered = residual.view(np.int32).astype(np.int64)
        digits = (lib.round(centered, params.delta, mod_p) + center) % mod_p
        digits = digits.reshape(params.db_entries_per_logical_entry, -1)
        words = lib.reconstruct_elem(digits.T, query_state.index, params)
        return list(words)

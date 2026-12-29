import numpy as np
import pytest

from . import lib, simplepir
from .demo_utils import random_db
from .parameters import solve_system_parameters

SMALL_NUM_ENTRIES = 1_000
LARGE_NUM_ENTRIES = 1_000_000


def setup_server_and_client(entries, bits_per_entry):
    db = random_db(entries=entries, bits_per_entry=bits_per_entry)

    parameters = solve_system_parameters(
        entries=entries,
        bits_per_entry=bits_per_entry,
    )

    server = simplepir.SimplePirServer(parameters, db)

    offline_data = server.get_offline_data()

    client = simplepir.SimplePirClient(
        parameters,
        offline_data,
    )

    return db, parameters, server, client


def _test_small_records(entries, bits_per_entry):
    db, _, server, client = setup_server_and_client(entries, bits_per_entry)

    for index in range(entries):
        want = db[index]

        state, query = client.query(index)
        answer = server.answer([query])
        got = client.recover(state, answer[0])

        assert got == want, f"{index}: {got} != {want}"


def _test_large_records(entries, bits_per_entry):
    db, _, server, client = setup_server_and_client(
        entries,
        bits_per_entry,
    )

    db_entries_per_logical_entry = bits_per_entry // 64

    for index in range(entries):
        state, query = client.query(index)
        answer = server.answer([query])
        got = client.recover_large_record(state, answer[0])

        want = db[
            index * db_entries_per_logical_entry : (index + 1)
            * db_entries_per_logical_entry
        ]
        assert np.all(got == want), f"{index}: {got} != {want}"


def test_1_bit_entries():
    _test_small_records(entries=SMALL_NUM_ENTRIES, bits_per_entry=1)


def test_3_bit_entries():
    _test_small_records(entries=SMALL_NUM_ENTRIES, bits_per_entry=3)


def test_8_bit_entries():
    _test_small_records(entries=SMALL_NUM_ENTRIES, bits_per_entry=8)


def test_32_bit_entries():
    _test_small_records(entries=SMALL_NUM_ENTRIES, bits_per_entry=32)


def test_33_bit_entries():
    _test_small_records(entries=SMALL_NUM_ENTRIES, bits_per_entry=33)


def test_64_bit_entries():
    _test_small_records(entries=SMALL_NUM_ENTRIES, bits_per_entry=64)


def test_512_bit_entries():
    _test_large_records(entries=SMALL_NUM_ENTRIES, bits_per_entry=512)


@pytest.mark.parametrize("use_numba", [False, True])
def test_simplepir_equations(monkeypatch, use_numba):
    # Compare to exact Python integer arithmetic, including wraparound and padding.
    params = solve_system_parameters(entries=7, bits_per_entry=8)
    data = np.array([0, 1, 2, 255, 44, 45, 46], dtype=np.uint64)
    database = np.array([[0, 1, 2, 255], [44, 45, 46, 0]], dtype=object)
    server = simplepir.SimplePirServer(params, data, use_numba=use_numba)
    client = simplepir.SimplePirClient(params, server.get_offline_data())
    q = 1 << params.logq
    matrix = client.A.astype(object)
    centered = database - params.plaintext_modulus // 2
    np.testing.assert_array_equal(client.hint, (centered @ matrix) % q)

    error = np.array([[-1], [0], [3], [-4]], dtype=np.int32)
    monkeypatch.setattr(lib, "gauss_mat", lambda rows, cols: error)
    state, query = client.query(5)
    selector = np.array([[0], [1], [0], [0]], dtype=object)
    expected = (matrix @ state.secret + error + params.delta * selector) % q
    np.testing.assert_array_equal(query[:4], expected)
    np.testing.assert_array_equal(query[4:], np.zeros((2, 1), dtype=np.uint32))
    answer = server.answer([query])[0]
    np.testing.assert_array_equal(answer, (database @ expected) % q)
    assert client.recover(state, answer) == 45


def test_rounding_near_negative_digit_boundary(monkeypatch):
    params = solve_system_parameters(1, 9)
    # The stored value is -1 after centering. The largest correctable positive
    # rounding error still has to decode to that digit when q % delta != 0.
    word = params.plaintext_modulus // 2 - 1
    server = simplepir.SimplePirServer(params, np.array([word]), use_numba=False)
    client = simplepir.SimplePirClient(params, server.get_offline_data())
    monkeypatch.setattr(
        lib, "gauss_mat", lambda rows, cols: np.zeros((rows, cols), dtype=np.int32)
    )
    state, query = client.query(0)
    answer = server.answer([query])[0]
    answer += (params.delta - 1) // 2
    assert client.recover(state, answer) == word


@pytest.mark.parametrize("use_numba", [False, True])
@pytest.mark.parametrize("bits", [1, 3, 9, 10, 33, 64, 128, 512])
def test_batch_round_trip(bits, use_numba):
    entries = 37
    params = solve_system_parameters(entries, bits)
    words = params.db_entries_per_logical_entry
    db = np.arange(entries * words, dtype=np.uint64)
    db &= (1 << min(bits, 64)) - 1
    db[-1] = (1 << min(bits, 64)) - 1
    original = db.copy()
    db.flags.writeable = False
    server = simplepir.SimplePirServer(params, db, use_numba=use_numba)
    assert server.db.shape == (params.db_rows, params.compression_columns)
    client = simplepir.SimplePirClient(params, server.get_offline_data())
    indices = [np.int64(entries - 1), 0, 1, entries // 2, 1]
    states, queries = zip(*(client.query(i) for i in indices))
    answers = server.answer(queries)
    for i, state, answer in zip(indices, states, answers, strict=True):
        assert answer.shape == (params.db_rows, 1)
        expected = original[i * words : (i + 1) * words]
        got = client.recover(state, answer)
        np.testing.assert_array_equal(got, expected[0] if words == 1 else expected)
        if words > 1:
            np.testing.assert_array_equal(
                client.recover_large_record(state, answer), expected
            )
    np.testing.assert_array_equal(db, original)


@pytest.mark.parametrize("bits", [1, 8, 32, 128, 512])
def test_partitioned_batch_keeps_whole_records(bits):
    entries = 1001
    db, params, server, client = setup_server_and_client(entries, bits)
    words = params.db_entries_per_logical_entry
    states, queries = client.query_partitioned([0, entries - 1])
    answer = server.answer_partitioned(queries)
    assert answer.shape == (params.db_rows, 1)
    for state in states:
        start = state.index * words
        np.testing.assert_array_equal(
            client.recover_large_record(state, answer), db[start : start + words]
        )
    with pytest.raises(ValueError):
        client.query_partitioned([0, 1])


def test_signed_words_keep_low_bits():
    db = np.array([0, 2**53 + 1, 2**63 - 1], dtype=np.int64)
    params = solve_system_parameters(len(db), 64)
    server = simplepir.SimplePirServer(params, db, use_numba=False)
    client = simplepir.SimplePirClient(params, server.get_offline_data())
    for i, value in enumerate(db):
        state, query = client.query(i)
        assert int(client.recover(state, server.answer([query])[0])) == int(value)


@pytest.mark.parametrize(
    "db,bits",
    [
        ([0, 1], 3),
        ([0, 1, 2, 3], 3),
        ([0, -1, 0], 3),
        ([8, 0, 0], 3),
        ([2**32, 0, 0], 32),
        ([0, 1, 2], 128),
        ([[0, 1, 2]], 32),
        ([0.1, 0.2, 0.3], 8),
    ],
)
def test_invalid_database(db, bits):
    params = solve_system_parameters(3, bits)
    with pytest.raises(ValueError):
        simplepir.process_database(params, np.asarray(db))


@pytest.mark.parametrize("use_numba", [False, True])
def test_invalid_queries_and_responses(use_numba):
    params = solve_system_parameters(7, 3)
    server = simplepir.SimplePirServer(params, np.arange(7), use_numba=use_numba)
    client = simplepir.SimplePirClient(params, server.get_offline_data())
    for index in (-1, 7):
        with pytest.raises(IndexError):
            client.query(index)
    with pytest.raises(TypeError):
        client.query(1.5)
    state, query = client.query(0)
    with pytest.raises(ValueError):
        server.answer([])
    with pytest.raises(ValueError):
        server.answer_partitioned([])
    with pytest.raises(ValueError):
        client.query_partitioned([0, 1])
    for bad in [query[:-1], query.ravel(), query.astype(np.float32)]:
        with pytest.raises(ValueError):
            server.answer([bad])
    with pytest.raises(ValueError):
        client.recover(state, np.zeros((0, 1), dtype=np.uint32))
    offline = server.get_offline_data()
    offline.hint = offline.hint[:, :-1]
    with pytest.raises(ValueError):
        simplepir.SimplePirClient(params, offline)


@pytest.mark.slow
def test_1_bit_entries_large_db():
    _test_small_records(entries=LARGE_NUM_ENTRIES, bits_per_entry=1)


@pytest.mark.slow
def test_8_bit_entries_large_db():
    _test_small_records(entries=LARGE_NUM_ENTRIES, bits_per_entry=8)


@pytest.mark.slow
def test_32_bit_entries_large_db():
    _test_small_records(entries=LARGE_NUM_ENTRIES, bits_per_entry=32)


@pytest.mark.slow
def test_64_bit_entries_large_db():
    _test_small_records(entries=LARGE_NUM_ENTRIES, bits_per_entry=64)


@pytest.mark.slow
def test_512_bit_entries_large_db():
    _test_large_records(entries=LARGE_NUM_ENTRIES, bits_per_entry=512)

import numpy as np
import pytest

from . import lib, supa_fast


@pytest.mark.parametrize("logmod", [0, 1, 8, 31, 32])
def test_rand_mat_masks_read_only_bytes(monkeypatch, logmod):
    monkeypatch.setattr(lib.secrets, "token_bytes", lambda n: b"\xff" * n)
    matrix = lib.rand_mat(3, 2, logmod)
    assert matrix.dtype == np.uint32
    np.testing.assert_array_equal(matrix, np.full((3, 2), (1 << logmod) - 1))


def test_shake_matrix_can_be_generated_in_parts():
    key = bytes(range(32))
    full = lib.shake_rand_mat(key, 5, 7)
    assert full.shape == (5, 7)
    assert full.dtype == np.uint32
    np.testing.assert_array_equal(full[2:], lib.shake_rand_rows(key, 2, 5, 7))


def test_reconstruct_full_width_words_without_overflow():
    words = np.array([0, 1, 2**63 - 1, 2**64 - 1], dtype=np.uint64)
    digits = [lib.base_p(words, i, 991) for i in range(7)]
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(lib.reconstruct_from_base_p(digits, 991), words)
    assert lib.reconstruct_from_base_p(iter([1, 2, 3]), 10) == 321


@pytest.mark.parametrize("mod", [991, np.int64(991), np.uint64(991)])
def test_expand_contract(mod):
    data = np.array([[0, 990, 991], [2**53 + 1, 2**63, 2**64 - 1]], dtype=np.uint64)
    digits = lib.expand(data, mod, 7)
    assert digits.dtype == np.int64
    np.testing.assert_array_equal(lib.contract(digits, mod, 7), data, strict=True)


@pytest.mark.parametrize("cols", [1, 2, 3, 4, 17])
def test_packed_products_agree_with_numpy(cols):
    rng = np.random.default_rng(1337)
    a = rng.integers(0, 1024, size=(6, cols), dtype=np.uint32)
    b = rng.integers(0, 2**32, size=(cols, 1), dtype=np.uint32)
    compressed = lib.squish(a, basis=10, delta=3)
    np.testing.assert_array_equal(lib.unsquish(compressed, 10, 3, cols), a)
    padded = np.pad(b, ((0, -cols % 3), (0, 0)))
    product = a.astype(np.uint64) @ b
    np.testing.assert_array_equal(
        lib.matrix_mul_vec_packed(compressed, padded, 991, 10, 3), product
    )
    np.testing.assert_array_equal(
        supa_fast.matvec_packed_fused(compressed, padded, 10, 3), product
    )


def test_tiled_product_with_partial_tiles():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 2**32, size=(7, 23), dtype=np.uint32)
    b = rng.integers(0, 2**32, size=(23, 13), dtype=np.uint32)
    np.testing.assert_array_equal(
        supa_fast.matmul_u32_tiled(a, b, Tk=5, Tn=7), a @ b, strict=True
    )


def test_fast_products_check_bounds_before_indexing():
    a = np.ones((2, 3), dtype=np.uint32)
    b = np.ones((2, 1), dtype=np.uint32)
    with pytest.raises(ValueError):
        supa_fast.matmul_u32_tiled(a, b)
    with pytest.raises(ValueError):
        supa_fast.matmul_u32_tiled(a, a.T, Tk=0)
    with pytest.raises(ValueError):
        supa_fast.matvec_packed_fused(lib.squish(a, 10, 3), b, 10, 3)


def test_pack_full_width_word():
    a = np.array([[2**64 - 1, 2**63]], dtype=np.uint64)
    b = np.array([[1], [0]], dtype=np.uint32)
    packed = lib.squish(a, 64, 1)
    np.testing.assert_array_equal(lib.unsquish(packed, 64, 1, 2), a)
    np.testing.assert_array_equal(
        supa_fast.matvec_packed_fused(packed, b, 64, 1), a @ b
    )


@pytest.mark.parametrize("basis,delta", [(0, 1), (10, 0), (10, 7)])
def test_invalid_packing_dimensions(basis, delta):
    with pytest.raises(ValueError):
        lib.squish(np.array([[1]]), basis, delta)


def test_packing_rejects_values_that_overlap_the_next_field():
    with pytest.raises(ValueError):
        lib.squish(np.array([[1024, 0]]), 10, 3)

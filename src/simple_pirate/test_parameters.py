import pytest

from .parameters import compute_required_zp_elements, solve_system_parameters

NUM_ENTRIES = 1_048_576


def test_1_bit_entry():
    bits_per_entry = 1

    parameters = solve_system_parameters(
        entries=NUM_ENTRIES,
        bits_per_entry=bits_per_entry,
    )

    assert parameters.db_entries_per_zp_element == 9
    assert parameters.zp_elements_per_db_entry == 1


def test_u8_entry():
    bits_per_entry = 8

    parameters = solve_system_parameters(
        entries=NUM_ENTRIES,
        bits_per_entry=bits_per_entry,
    )

    assert parameters.db_entries_per_zp_element == 1
    assert parameters.zp_elements_per_db_entry == 1


def test_large_entry():
    bits_per_entry = 16

    parameters = solve_system_parameters(
        entries=NUM_ENTRIES,
        bits_per_entry=bits_per_entry,
    )

    assert parameters.db_entries_per_zp_element == 0
    assert parameters.zp_elements_per_db_entry == 2


def test_extra_large_entry():
    bits_per_entry = 512

    parameters = solve_system_parameters(
        entries=NUM_ENTRIES,
        bits_per_entry=bits_per_entry,
    )

    assert parameters.db_entries_per_zp_element == 0
    assert parameters.zp_elements_per_db_entry == 7
    assert parameters.db_entries_per_logical_entry == 8


@pytest.mark.parametrize("entries,bits", [(0, 8), (-1, 8), (8, 0), (8, -1), (8, 65)])
def test_invalid_dimensions(entries, bits):
    with pytest.raises(ValueError):
        solve_system_parameters(entries, bits)


@pytest.mark.parametrize("overrides", [{"logq": 16}, {"lwe_secret_dimension": 512}])
def test_unsupported_configuration(overrides):
    with pytest.raises(ValueError):
        solve_system_parameters(8, 8, **overrides)


def test_solver_checks_width_after_encoding():
    # In base 2 this exceeds every table row. In base 247 it fits.
    params = solve_system_parameters(200_000_000_000, 64)
    assert params.plaintext_modulus == 247
    assert params.zp_elements_per_db_entry == 9
    assert params.db_cols <= 2**21
    assert params.db_rows * params.db_cols >= 9 * params.entries


def test_solver_rejects_unrepresentable_database():
    with pytest.raises(ValueError):
        solve_system_parameters(2**43, 64)


@pytest.mark.parametrize("bits", [1, 8, 9, 10, 19, 31, 64, 512])
def test_layout_matches_selected_modulus(bits):
    params = solve_system_parameters(100_000_000, bits)
    layout = compute_required_zp_elements(
        params.entries,
        params.bits_per_entry,
        params.db_entries_per_logical_entry,
        params.plaintext_modulus,
    )
    assert params.db_entries_per_zp_element == layout.db_entries_per_zp_element
    assert params.zp_elements_per_db_entry == layout.zp_elements_per_db_entry
    assert params.db_rows % layout.zp_elements_per_logical_entry == 0
    assert params.db_rows * params.db_cols >= layout.zp_elements

import numpy as np
import pytest

from . import serde
from .examples import demo2


def test_bytes_preserve_trailing_zeros(tmp_path):
    data = b"\x01\x02\x00\x00\x00\x00\x00\x00" + b"\xff" * 8 + bytes(8)
    words = serde.bytes_to_uint64_list_no_pad(data)
    assert words.tolist() == [513, 2**64 - 1, 0]
    assert serde.uint64_list_to_bytes(words) == data
    path = tmp_path / "db"
    path.write_bytes(data)
    mapped = serde.mmap_to_uint64(path)
    assert not mapped.flags.writeable
    np.testing.assert_array_equal(mapped, words)


def test_text_requires_explicit_unpadding():
    message = "π\x00🏴‍☠️"
    words = serde.str_to_uint64_list(message, N=32)
    assert words.shape == (4,)
    assert serde.uint64_list_to_str(words).encode() == message.encode().ljust(
        32, b"\x00"
    )
    raw = serde.uint64_list_to_bytes(words)
    assert serde.unpad_zeros(raw, require_multiple=32).decode() == message


@pytest.mark.parametrize("size", [0, -1])
def test_invalid_padding(size):
    with pytest.raises(ValueError):
        serde.pad_zeros(b"test", size)
    with pytest.raises(ValueError):
        serde.unpad_zeros(b"test", require_multiple=size)


def test_bad_alignment():
    with pytest.raises(ValueError):
        serde.unpad_zeros(b"test", require_multiple=8)
    with pytest.raises(ValueError):
        serde.bytes_to_uint64_list_no_pad(b"test")


def test_string_demo():
    demo2.main()

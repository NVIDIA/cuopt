# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import pickle
import zlib

import msgpack
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response

from cuopt_server.utils.http_codec import (
    PickleForbidden,
    decode,
    deserialize,
    encode,
    encode_bytes,
    get_data,
    get_format,
    mime_json,
    mime_msgpack,
    mime_pickle,
    mime_wild,
    mime_zlib,
    safe_decompress,
)

body_mime_types = [mime_json, mime_msgpack, mime_zlib]

sample_data = {
    "cost_matrix_data": {"data": {"1": [[0, 1], [1, 0]]}},
    "task_data": {"task_locations": [1, 1]},
    "solver_config": {"time_limit": 1.0},
}


@pytest.mark.parametrize("mime_type", body_mime_types)
def test_round_trip(mime_type):
    d = encode_bytes(sample_data, mime_type)
    assert isinstance(d, bytes)
    assert decode(mime_type, d) == sample_data
    assert deserialize(mime_type, d) == sample_data


def test_encode_bytes_wire_format():
    assert json.loads(encode_bytes(sample_data, mime_json)) == sample_data
    assert (
        json.loads(zlib.decompress(encode_bytes(sample_data, mime_zlib)))
        == sample_data
    )
    assert (
        msgpack.loads(
            encode_bytes(sample_data, mime_msgpack), strict_map_key=False
        )
        == sample_data
    )


def test_decode_unknown_content_type_is_msgpack():
    # Anything that is not json, zlib, or pickle is decoded as msgpack
    assert decode("application/unknown", msgpack.dumps(sample_data)) == (
        sample_data
    )


def test_msgpack_numpy_round_trip():
    arrays = {
        "primal": np.array([1.5, 2.5]),
        "offsets": np.array([0, 2], dtype=np.int32),
    }
    result = decode(mime_msgpack, encode_bytes(arrays, mime_msgpack))
    for key, value in arrays.items():
        assert np.array_equal(result[key], value)
        assert result[key].dtype == value.dtype


@pytest.mark.parametrize("mime_type", body_mime_types)
def test_deserialize_bad_data(mime_type):
    with pytest.raises(HTTPException) as e:
        deserialize(mime_type, b"this is not valid in any format")
    assert e.value.status_code == 422
    assert "unable to load optimization data stream" in e.value.detail


def test_encode_json_returns_result():
    assert encode(sample_data, mime_json) == sample_data


def test_encode_unsupported_accept_returns_json():
    assert encode(sample_data, "application/unknown") == sample_data


@pytest.mark.parametrize("accept", [mime_msgpack, mime_zlib])
def test_encode_binary_accept(accept):
    r = encode(sample_data, accept)
    assert isinstance(r, Response)
    assert r.media_type == accept
    assert r.status_code == 200
    assert decode(accept, r.body) == sample_data


@pytest.mark.parametrize("accept", mime_wild)
def test_encode_wildcard_accept_is_msgpack(accept):
    # Callers resolve wildcards before encoding, an unresolved
    # wildcard falls through to msgpack
    r = encode(sample_data, accept)
    assert r.media_type == mime_msgpack
    assert decode(mime_msgpack, r.body) == sample_data


@pytest.mark.parametrize("accept", body_mime_types)
def test_encode_error_result(accept):
    expected = {"error": "something failed", "error_result": True}
    r = encode(JSONResponse({"error": "something failed"}, 500), accept, True)
    assert r.status_code == 500
    if accept == mime_json:
        assert isinstance(r, JSONResponse)
        assert json.loads(r.body) == expected
    else:
        assert r.media_type == accept
        assert decode(accept, r.body) == expected


def test_get_format():
    formats = [
        get_format(m)
        for m in [mime_json, mime_zlib, mime_msgpack, mime_pickle]
    ]
    assert formats == ["json", "zlib", "msgpack", "pickle"]


def test_pickle_round_trip():
    encoded = pickle.dumps(sample_data)
    assert decode(mime_pickle, encoded) == sample_data
    assert deserialize(mime_pickle, encoded) == sample_data


def test_get_data_streams_into_preallocated_buffer():
    class FakeRequest:
        async def stream(self):
            for chunk in (b"abc", b"def", b"g"):
                yield chunk

    buf = bytearray(7)
    asyncio.run(get_data(buf, FakeRequest()))
    assert bytes(buf) == b"abcdefg"


@pytest.mark.parametrize(
    "size, detail",
    [
        (6, "exceeds Content-Length"),
        (8, "shorter than Content-Length"),
    ],
)
def test_get_data_rejects_stream_length_mismatch(size, detail):
    class FakeRequest:
        async def stream(self):
            for chunk in (b"abc", b"def", b"g"):
                yield chunk

    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_data(bytearray(size), FakeRequest()))
    assert exc.value.status_code == 422
    assert detail in exc.value.detail


def test_get_data_propagates_stream_failure():
    class FakeRequest:
        async def stream(self):
            yield b"abc"
            raise ConnectionError("upload disconnected")

    with pytest.raises(ConnectionError, match="upload disconnected"):
        asyncio.run(get_data(bytearray(7), FakeRequest()))


def test_pickle_forbidden_class():
    encoded = pickle.dumps({"obj": object()})
    with pytest.raises(PickleForbidden):
        decode(mime_pickle, encoded)
    with pytest.raises(HTTPException) as e:
        deserialize(mime_pickle, encoded)
    assert e.value.status_code == 422


def test_safe_decompress_round_trip():
    raw = json.dumps(sample_data).encode()
    assert safe_decompress(zlib.compress(raw)) == raw


def test_safe_decompress_allows_output_equal_to_limit():
    raw = b"a" * 1000
    assert safe_decompress(zlib.compress(raw), max_size=1000) == raw


def test_safe_decompress_rejects_output_over_limit():
    # a few hundred bytes of input that expand to 10 MB
    bomb = zlib.compress(b"0" * (10 * 1024 * 1024))
    assert len(bomb) < 50 * 1024
    with pytest.raises(ValueError, match="exceeds the limit"):
        safe_decompress(bomb, max_size=1024 * 1024)


def test_safe_decompress_rejects_truncated_stream():
    raw = zlib.compress(json.dumps(sample_data).encode())
    with pytest.raises(ValueError, match="truncated"):
        safe_decompress(raw[:-4])


def test_safe_decompress_limit_from_environment(monkeypatch):
    raw = zlib.compress(b"0" * 5000)
    monkeypatch.setenv("CUOPT_MAX_DECOMPRESSED_SIZE", "1000")
    with pytest.raises(ValueError, match="exceeds the limit"):
        safe_decompress(raw)
    monkeypatch.setenv("CUOPT_MAX_DECOMPRESSED_SIZE", "5000")
    assert safe_decompress(raw) == b"0" * 5000


@pytest.mark.parametrize("bad", ["abc", "0", "-5"])
def test_safe_decompress_rejects_bad_environment_value(monkeypatch, bad):
    monkeypatch.setenv("CUOPT_MAX_DECOMPRESSED_SIZE", bad)
    with pytest.raises(ValueError, match="CUOPT_MAX_DECOMPRESSED_SIZE"):
        safe_decompress(zlib.compress(b"{}"))


def test_deserialize_zlib_over_limit_is_client_error(monkeypatch):
    monkeypatch.setenv("CUOPT_MAX_DECOMPRESSED_SIZE", "100")
    body = zlib.compress(json.dumps({"k": "x" * 1000}).encode())
    with pytest.raises(HTTPException) as e:
        deserialize(mime_zlib, body)
    assert e.value.status_code == 422


def test_deserialize_zlib_truncated_is_client_error():
    body = zlib.compress(json.dumps(sample_data).encode())[:-4]
    with pytest.raises(HTTPException) as e:
        deserialize(mime_zlib, body)
    assert e.value.status_code == 422

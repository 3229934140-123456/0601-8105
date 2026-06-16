"""Tests for chunked_parser — boundary splits, CRLF splits, malicious chunks."""

import pytest
from chunked_parser import ChunkedParser, ChunkedParseError, State


def _collect(feeds: list[bytes], **kw) -> bytearray:
    out = bytearray()
    p = ChunkedParser(on_data=out.extend, **kw)
    for frag in feeds:
        p.feed(frag)
    return out


class TestHappyPath:
    def test_single_chunk(self):
        result = _collect([b"5\r\nHello\r\n0\r\n\r\n"])
        assert result == bytearray(b"Hello")
        assert _parser([b"5\r\nHello\r\n0\r\n\r\n"]).done

    def test_multiple_chunks(self):
        result = _collect([b"5\r\nHello\r\n6\r\n World\r\n0\r\n\r\n"])
        assert result == bytearray(b"Hello World")

    def test_empty_chunk(self):
        result = _collect([b"0\r\n\r\n"])
        assert result == bytearray()

    def test_chunk_extension_ignored(self):
        result = _collect([b"5;ext=val\r\nHello\r\n0\r\n\r\n"])
        assert result == bytearray(b"Hello")

    def test_trailer_headers(self):
        result = _collect([b"5\r\nHello\r\n0\r\nX-Trailer: foo\r\n\r\n"])
        assert result == bytearray(b"Hello")


class TestBoundarySplits:
    def test_size_split_across_two_fragments(self):
        frags = [b"5", b"\r\nHello\r\n0\r\n\r\n"]
        assert _collect(frags) == bytearray(b"Hello")

    def test_size_crlf_split_between_cr_and_lf(self):
        frags = [b"5\r", b"\nHello\r\n0\r\n\r\n"]
        assert _collect(frags) == bytearray(b"Hello")

    def test_cr_and_lf_in_separate_fragments(self):
        frags = [b"5", b"\r", b"\n", b"H", b"e", b"llo", b"\r", b"\n", b"0\r\n\r\n"]
        assert _collect(frags) == bytearray(b"Hello")

    def test_hex_digits_split_at_every_byte(self):
        frags = [b"f", b"f", b"\r", b"\n", b"A" * 255, b"\r\n0\r\n\r\n"]
        assert _collect(frags) == bytearray(b"A" * 255)

    def test_data_crlf_split_after_cr(self):
        frags = [b"5\r\nHello\r", b"\n0\r\n\r\n"]
        assert _collect(frags) == bytearray(b"Hello")

    def test_data_crlf_split_between_cr_and_lf(self):
        frags = [b"5\r\nHello\r", b"\n0\r\n\r\n"]
        assert _collect(frags) == bytearray(b"Hello")

    def test_data_body_split_mid_payload(self):
        frags = [b"5\r\nHel", b"lo\r\n0\r\n\r\n"]
        assert _collect(frags) == bytearray(b"Hello")

    def test_zero_chunk_split(self):
        frags = [b"0\r", b"\n", b"\r", b"\n"]
        p = _parser(frags)
        assert p.done

    def test_trailer_termination_split(self):
        frags = [b"5\r\nHello\r\n0\r\n\r", b"\n"]
        p = _parser(frags)
        assert p.done

    def test_trailer_crlf_split_across_three_fragments(self):
        frags = [b"5\r\nHello\r\n0\r\nX-Foo: bar\r", b"\n\r", b"\n"]
        p = _parser(frags)
        assert p.done

    def test_size_line_cr_without_lf_then_more_hex(self):
        with pytest.raises(ChunkedParseError, match="invalid chunk size"):
            _parser([b"5\rZ", b"\r\nHello\r\n0\r\n\r\n"])

    def test_single_byte_feeds(self):
        raw = b"5\r\nHello\r\n0\r\n\r\n"
        frags = [bytes([b]) for b in raw]
        assert _collect(frags) == bytearray(b"Hello")

    def test_large_chunk_boundary_split(self):
        payload = b"X" * 1000
        raw = b"3e8\r\n" + payload + b"\r\n0\r\n\r\n"
        mid = len(raw) // 2
        frags = [raw[:mid], raw[mid:]]
        assert _collect(frags) == bytearray(payload)


class TestMaliciousDefense:
    def test_oversized_chunk_rejected(self):
        p = ChunkedParser(on_data=lambda _: None, MAX_CHUNK_SIZE=1024)
        with pytest.raises(ChunkedParseError, match="exceeds limit"):
            p.feed(b"401\r\n")

    def test_max_uint32_rejected(self):
        p = ChunkedParser(on_data=lambda _: None, MAX_CHUNK_SIZE=16 * 1024 * 1024)
        with pytest.raises(ChunkedParseError, match="exceeds limit"):
            p.feed(b"FFFFFFFF\r\n")

    def test_oversized_size_line_rejected(self):
        p = ChunkedParser(on_data=lambda _: None, MAX_SIZE_LINE=16)
        with pytest.raises(ChunkedParseError, match="size line length"):
            p.feed(b"1;" + b"A" * 200 + b"\r\n")

    def test_oversized_size_line_fragmented_rejected(self):
        p = ChunkedParser(on_data=lambda _: None, MAX_SIZE_LINE=16)
        with pytest.raises(ChunkedParseError, match="size line length"):
            for _ in range(200):
                p.feed(b"A")
            p.feed(b"\r\n")

    def test_invalid_hex_rejected(self):
        p = ChunkedParser(on_data=lambda _: None)
        with pytest.raises(ChunkedParseError, match="invalid chunk size"):
            p.feed(b"ZZZZ\r\n")

    def test_missing_cr_after_data(self):
        p = ChunkedParser(on_data=lambda _: None)
        with pytest.raises(ChunkedParseError, match="expected CR"):
            p.feed(b"1\r\nX\n0\r\n\r\n")

    def test_missing_lf_after_data_cr(self):
        p = ChunkedParser(on_data=lambda _: None)
        with pytest.raises(ChunkedParseError, match="expected LF"):
            p.feed(b"1\r\nX\rZ0\r\n\r\n")


class TestStateTransitions:
    def test_parser_starts_in_size_state(self):
        p = ChunkedParser()
        assert p.state == State.SIZE

    def test_after_data_chunk_returns_to_size(self):
        p = _parser([b"1\r\nA\r\n"])
        assert p.state == State.SIZE
        assert not p.done

    def test_after_zero_chunk_enters_done(self):
        p = _parser([b"0\r\n\r\n"])
        assert p.state == State.DONE
        assert p.done


def _parser(feeds: list[bytes], **kw) -> ChunkedParser:
    p = ChunkedParser(on_data=lambda _: None, **kw)
    for frag in feeds:
        p.feed(frag)
    return p

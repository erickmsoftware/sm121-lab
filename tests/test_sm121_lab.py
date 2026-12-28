from benchmarks.determinism_check import compare_sequences_ulp
from benchmarks.nvme_stall_probe import compute_delta, parse_diskstats


def test_parse_diskstats_and_delta():
    before_txt = (
        " 259       0 nvme0n1 100 0 8000 500 20 0 1600 100 0 400 600 0 0 0 0\n"
        " 259       1 nvme0n1p1 100 0 8000 500 20 0 1600 100 0 400 600 0 0 0 0\n"
    )
    after_txt = (
        " 259       0 nvme0n1 150 0 16192 650 30 0 3648 140 0 580 790 0 0 0 0\n"
        " 259       1 nvme0n1p1 150 0 16192 650 30 0 3648 140 0 580 790 0 0 0 0\n"
    )
    b = parse_diskstats(before_txt)["nvme0n1"]
    a = parse_diskstats(after_txt)["nvme0n1"]
    d = compute_delta(b, a, elapsed_s=2.0)

    assert d["reads_completed"] == 50
    assert d["writes_completed"] == 10
    assert d["read_iops"] == 25.0
    assert d["write_iops"] == 5.0
    assert d["read_mib"] == 4.0  # 8192 * 512 bytes
    assert d["write_mib"] == 1.0  # 2048 * 512 bytes
    assert d["read_wait_ms"] == 150
    assert d["avg_read_ms"] == 3.0
    assert d["busy_ms"] == 180


def test_compare_sequences_ulp_exact_and_1ulp():
    assert compare_sequences_ulp([1.0, -2.5, 0.0], [1.0, -2.5, 0.0])["bit_exact"] is True

    import struct

    one_ulp_up = struct.unpack(
        "<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", 1.0))[0] + 1)
    )[0]
    res = compare_sequences_ulp([one_ulp_up], [1.0])
    assert res["bit_exact"] is False
    assert res["max_ulp"] == 1
    assert res["mismatches"] == 1


def test_compare_sequences_ulp_nonfinite():
    res_nan = compare_sequences_ulp([float("nan"), 1.0], [1.0, 1.0])
    assert res_nan["bit_exact"] is False
    assert res_nan["nonfinite_mismatches"] == 1

    res_both_nan = compare_sequences_ulp([float("nan")], [float("nan")])
    assert res_both_nan["bit_exact"] is True

    res_inf = compare_sequences_ulp([float("inf")], [float("-inf")])
    assert res_inf["bit_exact"] is False
    assert res_inf["nonfinite_mismatches"] == 1

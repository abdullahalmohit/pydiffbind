"""Read-counting rules: fragment overlap, paired-end handling, filters."""
import numpy as np
import pysam
from pydiffbind.count import _count_intervals

HEADER = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 100000}]}


def _read(name, start, flag, mapq=60, tlen=0, mate_start=0, length=50):
    a = pysam.AlignedSegment()
    a.query_name = name; a.query_sequence = "A" * length
    a.flag = flag; a.reference_id = 0; a.reference_start = start
    a.mapping_quality = mapq; a.cigartuples = [(0, length)]
    a.next_reference_id = 0; a.next_reference_start = mate_start; a.template_length = tlen
    a.query_qualities = pysam.qualitystring_to_array("I" * length)
    return a


def _write(path, reads):
    reads = sorted(reads, key=lambda r: r.reference_start)
    with pysam.AlignmentFile(path, "wb", header=HEADER) as f:
        for r in reads:
            f.write(r)
    pysam.index(path)


def _pair(name, left, frag, extra_flag=0, mapq=60, proper=True):
    """Properly oriented pair; mate1 forward at `left`, mate2 reverse ending at left+frag."""
    p = 0x2 if proper else 0
    r1 = _read(name, left, 0x1 | p | 0x20 | 0x40 | extra_flag, mapq, frag, left + frag - 50)
    r2 = _read(name, left + frag - 50, 0x1 | p | 0x10 | 0x80 | extra_flag, mapq, -frag, left)
    return [r1, r2]


def test_paired_end_counts_fragments_once(tmp_path):
    reads = []
    reads += _pair("in", 1100, 300)                  # fragment 1100-1400 inside region -> 1
    reads += _pair("edge", 1900, 300)                # fragment 1900-2200 overlaps region end by 100 bp -> 1
    reads += _pair("gap", 1400, 300)                 # reads at 1400-1450 and 1650-1700: both OUTSIDE ends? fragment overlaps
    reads += _pair("out", 5000, 300)                 # elsewhere -> 0
    reads += _pair("improper", 1200, 300, proper=False)        # not a proper pair -> 0
    reads += _pair("dup", 1300, 300, extra_flag=0x400)         # duplicate -> 0
    reads += _pair("lowq", 1350, 300, mapq=3)                  # MAPQ < 10 -> 0
    bam = str(tmp_path / "pe.bam"); _write(bam, reads)
    counts, total = _count_intervals(bam, np.array(["chr1"]), np.array([1000]), np.array([2000]),
                                     min_mapq=10, fragment_size=200, remove_dups=True)
    assert counts[0] == 3            # in, edge, gap (each pair counted once, not twice)
    assert total == len(reads)       # index-based mapped total, before filtering


def test_paired_end_fragment_overlap_without_read_overlap(tmp_path):
    # mates at 900-950 and 1150-1200: neither read lies in [1000,1100), but the fragment spans it
    bam = str(tmp_path / "span.bam"); _write(bam, _pair("span", 900, 300))
    c, _ = _count_intervals(bam, np.array(["chr1"]), np.array([1000]), np.array([1100]), 10, 200, True)
    assert c[0] == 1


def test_single_end_reads_extended_by_fragment_size(tmp_path):
    reads = [_read("f", 800, 0),            # forward: extended 800-1000 (fs=200) -> no overlap with [1000,1100)
             _read("f2", 900, 0),           # forward: extended 900-1100 -> overlaps
             _read("r", 1250, 16)]          # reverse: ends 1300, extended 1100-1300 -> no overlap with [1000,1100)
    bam = str(tmp_path / "se.bam"); _write(bam, reads)
    c, _ = _count_intervals(bam, np.array(["chr1"]), np.array([1000]), np.array([1100]), 10, 200, True)
    assert c[0] == 1

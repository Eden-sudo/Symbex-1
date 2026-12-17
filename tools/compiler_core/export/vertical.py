"""
vertical.py -- the vertical engine's sizes and limits, as lib_symbex computes them (symbex_bool_vertical.c): the
exporter of method "boolean" writes its buffers into the header with these, and validate_c checks them against the
library's own numbers.

    vertical_problem(convs, levels, in_size)        None if the engine runs these layers, else why not
    vertical_work_bytes(...)                        bytes of its work block
    vertical_low_ram_bytes(...)                     bytes of its low-RAM work block (tiles in groups)
    vertical_prepared_bytes(convs, compact=False)   bytes of its prepared lists and thresholds
An int8 stem (a conv with int8=True, first in convs) runs as in the standard engine, its output turned into planes;
a pooled int8 classifier (pool_planes > 0) runs on the final map in HWC, its count planes after it.
"""
import numpy as np


def _vplane_words(ch, h, w):
    """words of a channel-plane map of the vertical engine (symbex_bool_vertical.h: plane stride + 4 zero words)"""
    return ch * ((((h * w + 31) // 32 + 3) & ~3) + 4) + 4


def _divides32(w):
    return 1 <= w <= 32 and 32 % w == 0


def _width_ok(w):
    """an output map width the vertical engine's shifts run (width_ok in the C): at most 127, the column pattern
    repeating within 32 words (w / gcd(w, 32) <= 32: every width up to 32, and e.g. 48, 96)"""
    return 1 <= w <= 127 and w // min(w & -w, 32) <= 32


def _hwc_words(ch, h, w):
    """words of an HWC map in the vertical engine's hwc buffer, rounded up to 4 (hwc_words in the C)"""
    return (h * w * ((ch + 31) // 32) + 3) & ~3


def vertical_problem(convs, levels, in_size):
    """None if the vertical engine runs these layers, else why not (symbex_bool_vertical_check, the same rules)"""
    if convs and convs[0].get("int8"):             # the int8 stem: only its output must suit the planes
        oh = convs[0]["oh"]
        if 32 % oh or oh * oh % 32:
            return "int8 stem output size (width must divide 32, h * w a multiple of 32)"
        convs = convs[1:]
    else:
        if 3 * levels > 32:
            return "thermometer with more than 32 bits per pixel"
    for c in convs:
        k, s, h, oh, K = c["k"], c["s"], c["h"], c["oh"], c["k"] * c["k"] * c["cin"]
        if k not in (1, 3):
            return "kernel other than 1 x 1 or 3 x 3"
        if (s == 1 and oh != h) or (s == 2 and (k != 3 or h != 2 * oh)) or s not in (1, 2):
            return f"stride {s} with kernel {k} ({h} -> {oh})"
        if not _width_ok(oh):
            return f"map size {h} -> {oh} (output width above 127, or its columns repeat over more than 32 words)"
        if oh * oh > 256 * 128:
            return f"output map {oh} x {oh} above 32768 pixels (more than 256 tiles of 128)"
        if K % 8 or K >= 2048:
            return f"k * k * in_ch = {K}: not a multiple of 8 or not below 2048"
    return None


def vertical_work_bytes(convs, blocks, levels, in_size, fc_rw, pool_planes=0, xq_tiles=0):
    """bytes of the vertical engine's work block: symbex_bool_vertical_work_bytes (net_sizes + carve), the same sums.
    pool_planes: the pooled int8 classifier's count planes (n_planes * its row words), 0 without it.
    xq_tiles: 0 = every tile at once; T > 0 = tiles in groups of T (carve(net, ..., T) in the C: the windows of T
    tiles at a time, the phases in bytes of their own)"""
    # every map buffer sized by what it holds (net_sizes in the C): m[0] the thermometer, then the outputs of blocks
    # 0, 2, 4...; m[1] the stem's output, then blocks 1, 3, 5...; m[2] the pooled shortcut inputs; m[3] the shortcut
    # outputs
    sz = dict(phases=0, xq=0, ap=0, km=0, bt=0, ba=0, list=0, tiles=0)
    m = [0, 0, 0, 0]
    hwc = 0
    st = convs[0]
    m[1] = _vplane_words(st["cout"], st["oh"], st["oh"])
    if st.get("int8"):                             # its output planes, its HWC output and the 32-byte window
        hwc = _hwc_words(st["cout"], st["oh"], st["oh"]) + 8
    else:
        m[0] = _vplane_words(3 * levels, in_size, in_size)
    for c in (convs[1:] if st.get("int8") else convs):
        nwo = (c["oh"] * c["oh"] + 31) // 32
        TL, K = (nwo + 3) // 4, c["k"] * c["k"] * c["cin"]
        K8 = (K + 8) // 8 * 8
        for key, v in (("phases", 4 * _vplane_words(c["cin"], c["oh"], c["oh"]) if c["s"] == 2 else 0),
                       ("xq", (xq_tiles if 0 < xq_tiles < TL else TL) * K8), ("ap", TL * 12), ("km", TL * 9), ("bt", TL * 12),
                       ("ba", ((K8 // 8 + 7) & ~7) + 8), ("list", K + 18), ("tiles", TL)):
            sz[key] = max(sz[key], v)
    for i, (ci, si, pool) in enumerate(blocks):
        c = convs[ci]
        m[i & 1] = max(m[i & 1], _vplane_words(c["cout"], c["oh"], c["oh"]))
        if si is not None:
            if pool:
                m[2] = max(m[2], _vplane_words(c["cin"], c["h"] // 2, c["h"] // 2))
            m[3] = max(m[3], _vplane_words(convs[si]["cout"], convs[si]["oh"], convs[si]["oh"]))
    last = convs[blocks[-1][0]] if blocks else convs[0]
    hwc = max(hwc, last["oh"] * last["oh"] * ((last["cout"] + 31) // 32) + fc_rw + 4)
    if pool_planes:
        hwc = max(hwc, _hwc_words(last["cout"], last["oh"], last["oh"]) + pool_planes)
    r16 = lambda b: (b + 15) & ~15
    shared = r16(sz["km"] * 16) + r16(sz["bt"] * 16)
    if xq_tiles:                                   # in groups each group reads the phases again: bytes of their own
        shared += r16(sz["phases"] * 4)
    else:                                          # the phases share km and bt
        shared = max(shared, r16(sz["phases"] * 4))
    return (sum(r16(x * 4) for x in m) + shared + r16(sz["xq"] * 16) + r16(sz["ap"] * 16) + 2 * r16(sz["ba"] * 16) + r16(16 * 16) + r16(15 * 16)
            + r16(sz["list"] * 2 + 4) + 3 * r16(sz["tiles"]) + r16(sz["tiles"] * 9) + r16(256 * 20) + r16(hwc * 4))


def vertical_low_ram_bytes(convs, blocks, levels, in_size, fc_rw, pool_planes=0, tiles=4):
    """symbex_bool_vertical_low_ram_bytes: the smaller of the full block and the block with tiles in groups of
    SYMBEX_BOOL_VERTICAL_LOW_RAM_TILES (4)"""
    args = (convs, blocks, levels, in_size, fc_rw, pool_planes)
    return min(vertical_work_bytes(*args), vertical_work_bytes(*args, xq_tiles=tiles))


def _vertical_tile_types(c, with_kinds=False):
    """tile types of a conv in the vertical engine: border_kinds in symbex_bool_vertical.c (the tiles of 128 output
    pixels with the same border-kind masks), the same steps; with_kinds: (tile types, border kinds)"""
    k, s, H, OH = c["k"], c["s"], c["h"], c["oh"]
    pad, OW, W = k // 2, OH, H
    nwo = (OH * OW + 31) // 32
    TL = (nwo + 3) // 4

    def valid(o, n):
        return sum(1 << i for i in range(k) if 0 <= o * s - pad + i < n)

    def kinds(n_out, n_in):
        vals, cnt = [], []
        for o in range(n_out):
            m = valid(o, n_in)
            if m not in vals:
                vals.append(m)
                cnt.append(0)
            cnt[vals.index(m)] += 1
        return vals, cnt
    cv, cc = kinds(OW, W)
    rv, rc = kinds(OH, H)
    cmask = [0] * len(cv)
    for ox in range(OW):
        for j in range(ox, 32, OW):
            cmask[cv.index(valid(ox, W))] |= 1 << j
    nc, NK = len(cv), len(rv) * len(cv)
    kbase = cc.index(max(cc)) + rc.index(max(rc)) * nc       # the first commonest, as the C
    km = [[[0] * 4 for _ in range(NK)] for _ in range(TL)]
    if not _divides32(OW) or OH * OW % 32:              # lane by lane (rows across words, a part word at the end)
        n = OH * OW
        for p in range(128 * TL):
            kd = (rv.index(valid(p // OW, H)) * nc + cv.index(valid(p % OW, W))) if p < n else kbase
            km[p >> 7][kd][(p >> 5) & 3] |= 1 << (p & 31)
        ntt = len({tuple(tuple(m) for m in tile) for tile in km})
        return (ntt, NK) if with_kinds else ntt
    rows_per_word, rowbits = 32 // OW, (1 << OW) - 1
    for wd in range(4 * TL):
        t, j = divmod(wd, 4)
        if wd >= nwo:
            km[t][kbase][j] = 0xFFFFFFFF
            continue
        rbits = [0] * len(rv)
        for r in range(rows_per_word):
            rbits[rv.index(valid(wd * rows_per_word + r, H))] |= rowbits << (r * OW)
        for a in range(len(rv)):
            for b in range(nc):
                km[t][a * nc + b][j] = rbits[a] & cmask[b]
    ntt = len({tuple(tuple(m) for m in tile) for tile in km})
    return (ntt, NK) if with_kinds else ntt


def vertical_prepared_bytes(convs, compact=False):
    """bytes of the vertical engine's prepared lists and thresholds: symbex_bool_vertical_prepared_bytes (compact:
    symbex_bool_vertical_prepared_compact_bytes), the same sums (convs in the network's order: stem, then every
    block's conv and shortcut)"""
    r16 = lambda b: (b + 15) & ~15
    total = r16(12 * len(convs))
    for c in convs:
        if c.get("int8"):                          # the int8 stem has no lists (its directory entry stays 0)
            continue
        ntt, nk = _vertical_tile_types(c, with_kinds=True)
        if compact:                          # header, kind masks per tile type, their kinds, the values per channel
            total += 16 + ntt * nk * 16 + r16(ntt * 10) + r16(c["cout"] * nk * 2)
        else:
            total += c["cout"] * ntt * 12 * 16
        ones = [sum(bin(int(w)).count("1") for w in row) for row in np.asarray(c["rows"]).reshape(c["cout"], -1)]
        total += r16(sum(2 * (2 + (n + 7) // 8 * 8) for n in ones))
        total += r16(1 + ((c["oh"] * c["oh"] + 31) // 32 + 3) // 4)     # NTT and the type of every tile
    return total

"""Deterministic N/C-terminal cloning tag, protease site, linker, and secretion-leader stripper.

Pure Python stdlib only so any isolated environment can import it without torch/sklearn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class ConstructStripResult:
    raw_seq: str
    cleaned_seq: str
    stripped_n_len: int
    stripped_c_len: int
    stripped_n_tags: Tuple[str, ...]
    stripped_c_tags: Tuple[str, ...]

    @property
    def was_stripped(self) -> bool:
        return self.stripped_n_len > 0 or self.stripped_c_len > 0


_SPECIAL_TOKEN_RE = re.compile(r"<[^>]*>")
_NON_CANONICAL_AA_RE = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]+")


def sanitize_aa_seq(seq: str) -> str:
    """Strip special tokens (<eos>, <mask>, ...), whitespace, '*', '-', '.', digits, and
    non-canonical IUPAC codes (X, B, Z, J, U, O), returning strictly uppercase 20-AA characters."""
    if not seq:
        return ""
    if "<" in seq:
        seq = _SPECIAL_TOKEN_RE.sub("", seq)
    if not seq.isupper():
        seq = seq.upper()
    if _NON_CANONICAL_AA_RE.search(seq):
        seq = _NON_CANONICAL_AA_RE.sub("", seq)
    return seq


# ---------------------------------------------------------------------------
# Terminal Construct Grammar Definitions
# ---------------------------------------------------------------------------

# N-terminal plasmid secretion leaders (strictly anchored at pos == 0)
_NTERM_LEADERS: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat))
    for name, pat in [
        ("PelB", r"MKYLLPTAAAGLLLLAAQPAMA"),
        ("OmpA", r"MKKTAIAIAVALAGFATVAQA"),
        ("DsbA", r"MKKIWLALAGLVLAFSASA"),
        ("MalE", r"MKIKTGARILALSALTTMMFSASALA"),
        ("PhoA", r"MKQSTIALALLPLLFTPVTKA"),
        ("IgK", r"METDTLLLWVLLLWVPGSTGD?"),
        ("IL2_leader", r"MYRMQLLSCIALSLALVTNS"),
        ("IgH_leader", r"MEFGLSWVFLVALFRGVQC|MGWSCIILFLVATATGVHS"),
        ("gp67", r"(?:MLLVNQSHQGFNKEHTSK)?MVSAIVLYVLLAAAAHSAFA"),
        ("HBM", r"MKFLVNVALVFMVVYISYIYA"),
        (
            "AlphaFactor",
            r"MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKR(?:EA){0,3}",
        ),
    ]
)

# Leading N-terminal vector caps (longest-first; ONLY allowed immediately before a matched tag/protease)
_NTERM_VECTOR_CAPS: Tuple[str, ...] = (
    "MGSDKI",
    "MGSS",
    "MRGS",
    "MSYY",
    "MKKG",
    "MGGS",
    "GSHM",
    "MGS",
    "MAS",
    "MSY",
    "MKK",
    "GSS",
    "GGS",
    "GSH",
    "MG",
    "MA",
    "MS",
    "MK",
    "MD",
    "GS",
    "M",
    "G",
)

_CANONICAL_N_HIS5_PREFIXES = frozenset({"MRGS", "MGSS", "MGS", "MSYY", "MGSDKI", "GSS", "GGS", "GSHM", "GSH"})
_CANONICAL_C_HIS5_PREFIXES: Tuple[str, ...] = ("KLAAALE", "AAALE", "LE", "GS", "KL")

# Affinity / Epitope tags (ordered longest/most-specific first within families)
_AFFINITY_TAGS: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat))
    for name, pat in [
        ("HAT_tag", r"KDHLIHNVHKEEHAHAHNK"),
        ("HN_tag", r"(?:HNH){6}|(?:HN){6}"),
        ("3xFLAG", r"DYKDHDGDYKDHDIDYKDDDDK"),
        ("2xFLAG", r"DYKDHDGDYKDDDDK"),
        ("FLAG", r"DYKDDDDK"),
        ("TwinStrep", r"WSHPQFEK(?:GGGS){2,3}GG?(?:SA)?WSHPQFEK"),
        ("StrepII", r"(?:SAWSHPQFEK|NWSHPQFEK|WSHPQFEK)"),
        ("HA", r"YPYDVPDYA"),
        ("Myc", r"EQKLISEEDL"),
        ("V5", r"GKPIPNPLLGLDST|IPNPLLGLD"),
        ("AviTag", r"GLNDIFEAQKIEWHE"),
        ("S_tag", r"KETAAAKFERQHMDS"),
        ("T7_tag", r"M?ASMTGGQQMG(?:RGS)?"),
        ("E_tag", r"GAPVPYPDPLEPR"),
        ("Spot_tag", r"PDRVRAVSHWSS"),
        ("ALFA_tag", r"P?SRLEEELRRRLTEP?"),
        ("SpyTag", r"RGVPHIVMVDAYKRYK|VPTIVMVDAYKRYK|AHIVMVDAYKPTK"),
        ("HiBiT", r"VSGWRLFKKIS"),
        ("His_tag", r"H{6,14}"),
    ]
)

_HIS5_RE = re.compile(r"H{5}(?!H)")

# Protease cleavage sites
_LONG_PROTEASE_SITES: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat))
    for name, pat in [
        ("TEV", r"ENLYFQ[GSA]?"),
        ("HRV_3C", r"LEVLFQ(?:GP|[GSA])?"),
        ("Thrombin", r"LVPRGSH?"),
    ]
)

_ENTEROKINASE_RE = re.compile(r"DDDDK")
_CONDITIONAL_SHORT_PROTEASES: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat))
    for name, pat in [
        ("Factor_Xa", r"I[ED]GR"),
        ("WELQut", r"WELQ"),
    ]
)

_CTERM_SORTASE_RE = re.compile(r"LPETG{1,2}$")
_CTERM_CTAG_RE = re.compile(r"EPEA$")

# Spacers / linkers
_NTERM_INTER_SPACER_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"SSGVDLGT",
        r"SSGL",
        r"SSG",
        r"VDLGT",
        r"DYDIPTT",
        r"PDLGT",
        r"(?:G{1,4}S){1,6}",
        r"(?:SG{1,4}){1,4}",
        r"GM",
        r"HM",
        r"GS",
        r"AS",
        r"EF",
        r"LE",
        r"KL",
        r"GT",
        r"VD",
        r"PR",
        r"[GS]{1,12}",
    )
)
_NTERM_TRAILING_LINKER_RE = re.compile(r"(?:G{3,4}S){1,6}")
_TANDEM_FLEX_LINKER_RE = re.compile(r"(?:GGGGS){2,6}")

_CTERM_INTER_SPACER_SUFFIX_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"KLAAALE$",
        r"AAALE$",
        r"GGSSA$",
        r"ALE$",
        r"(?:G{1,4}S){1,6}$",
        r"LE$",
        r"EF$",
        r"KL$",
        r"GS$",
        r"AS$",
        r"GT$",
        r"VD$",
        r"PR$",
        r"SA$",
        r"[GS]{1,12}$",
    )
)
_CTERM_INNERMOST_SCAR_SUFFIX_RE = re.compile(
    r"(?:KLAAALE|AAALE|GGSSA|ALE|(?:G{3,4}S){1,6}|(?:G{1,2}S){2,6}|LE|GS|SA)$"
)
_CTERM_EXPLICIT_GS_LINKER_SUFFIX_RE = re.compile(r"(?:G{1,4}S){1,4}$")

# Precompile C-term anchored regexes for affinity tags & proteases
_CTERM_AFFINITY_TAGS: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(f"(?:{pat.pattern})$")) for name, pat in _AFFINITY_TAGS
)
_CTERM_LONG_PROTEASES: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(f"(?:{pat.pattern})$")) for name, pat in _LONG_PROTEASE_SITES
)
_CTERM_CONDITIONAL_SHORT_PROTEASES: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(f"(?:{pat.pattern})$")) for name, pat in _CONDITIONAL_SHORT_PROTEASES
)
_CTERM_ENTEROKINASE_RE = re.compile(r"DDDDK$")
_CTERM_TANDEM_LINKER_RE = re.compile(r"(?:GGGGS){2,6}$")
_CTERM_HIS5_RE = re.compile(r"H{5}$")


def _match_at(seq: str, pos: int, patterns: Tuple[Tuple[str, re.Pattern[str]], ...]) -> Optional[Tuple[str, int]]:
    for name, pat in patterns:
        m = pat.match(seq, pos)
        if m:
            return name, m.end()
    return None


def _match_nterm_next_element(
    seq: str,
    pos: int,
    *,
    has_tag_or_leader: bool,
    has_unambiguous_cassette: bool,
    allow_his5_prefix: Optional[str] = None,
) -> Optional[Tuple[str, int, bool]]:
    """Try matching an N-terminal cassette element at `pos`.

    Returns `(tag_name, end_pos, is_tag_or_leader)` or None.
    """
    hit = _match_at(seq, pos, _AFFINITY_TAGS)
    if hit:
        return hit[0], hit[1], True

    if allow_his5_prefix in _CANONICAL_N_HIS5_PREFIXES:
        m = _HIS5_RE.match(seq, pos)
        if m:
            return "His_tag", m.end(), True

    hit = _match_at(seq, pos, _LONG_PROTEASE_SITES)
    if hit:
        return hit[0], hit[1], False

    if has_unambiguous_cassette or allow_his5_prefix == "M":
        m = _ENTEROKINASE_RE.match(seq, pos)
        if m:
            end_pos = m.end()
            if seq.startswith("AMADIGSEF", end_pos):
                end_pos += len("AMADIGSEF")
            return "Enterokinase", end_pos, False

    if has_tag_or_leader:
        hit = _match_at(seq, pos, _CONDITIONAL_SHORT_PROTEASES)
        if hit:
            return hit[0], hit[1], False

    m = _TANDEM_FLEX_LINKER_RE.match(seq, pos)
    if m:
        return "Tandem_GGGGS", m.end(), False

    return None


def _consume_nterm_spacers_for_next(
    seq: str,
    pos: int,
    *,
    has_tag_or_leader: bool,
    has_unambiguous_cassette: bool,
    depth: int = 0,
) -> Optional[Tuple[str, int, bool]]:
    """Consume 0+ inter-element spacers ONLY if followed by a valid next cassette element."""
    # Try direct match first (0 spacers)
    direct = _match_nterm_next_element(
        seq,
        pos,
        has_tag_or_leader=has_tag_or_leader,
        has_unambiguous_cassette=has_unambiguous_cassette,
    )
    if direct is not None:
        return direct

    if depth >= 3:
        return None

    # Try each matching spacer pattern (backtracking variable-length G/S runs so adjacent
    # G/S-starting tags like V5, AviTag, or StrepII SAWSHPQFEK are never swallowed).
    tried_ends = set()
    for sp_pat in _NTERM_INTER_SPACER_PATTERNS:
        m_sp = sp_pat.match(seq, pos)
        if not m_sp or m_sp.end() == pos:
            continue
        sp_str = m_sp.group(0)
        cand_ends = (
            range(m_sp.end(), pos, -1)
            if set(sp_str) <= {"G", "S"} and len(sp_str) > 1
            else (m_sp.end(),)
        )
        for nxt_pos in cand_ends:
            if nxt_pos in tried_ends:
                continue
            tried_ends.add(nxt_pos)
            nxt = _match_nterm_next_element(
                seq,
                nxt_pos,
                has_tag_or_leader=has_tag_or_leader,
                has_unambiguous_cassette=has_unambiguous_cassette,
            )
            if nxt is not None:
                return nxt
            # Recurse for chained spacers (e.g. SSG + VDLGT)
            rec = _consume_nterm_spacers_for_next(
                seq,
                nxt_pos,
                has_tag_or_leader=has_tag_or_leader,
                has_unambiguous_cassette=has_unambiguous_cassette,
                depth=depth + 1,
            )
            if rec is not None:
                return rec
    return None


def _strip_nterm_once(seq: str) -> Tuple[int, Tuple[str, ...]]:
    """Find the longest valid N-terminal construct cassette at pos == 0."""
    best_end = 0
    best_tags: Tuple[str, ...] = ()

    # Branch A: starts with a canonical plasmid secretion leader at pos == 0
    leader_hit = _match_at(seq, 0, _NTERM_LEADERS)
    if leader_hit is not None:
        pos = leader_hit[1]
        tags: List[str] = [leader_hit[0]]
        has_tag_or_leader = True
        has_unambiguous = True
        while True:
            nxt = _consume_nterm_spacers_for_next(
                seq,
                pos,
                has_tag_or_leader=has_tag_or_leader,
                has_unambiguous_cassette=has_unambiguous,
            )
            if nxt is None:
                break
            tname, pos, is_tl = nxt
            tags.append(tname)
            has_tag_or_leader = has_tag_or_leader or is_tl
        # Optional trailing N-term linker after matched cassette
        m_tr = _NTERM_TRAILING_LINKER_RE.match(seq, pos)
        if m_tr:
            pos = m_tr.end()
        if pos > best_end:
            best_end = pos
            best_tags = tuple(tags)

    # Branch B: starts with optional N-term vector cap (or empty cap "") followed by tag/protease
    cap_candidates: List[str] = [""] + [c for c in _NTERM_VECTOR_CAPS if seq.startswith(c)]
    for cap in cap_candidates:
        pos0 = len(cap)
        first = _match_nterm_next_element(
            seq,
            pos0,
            has_tag_or_leader=False,
            has_unambiguous_cassette=False,
            allow_his5_prefix=cap if cap else None,
        )
        if first is None:
            continue
        tname, pos, is_tl = first
        tags = [tname]
        has_tag_or_leader = is_tl
        has_unambiguous = True
        while True:
            nxt = _consume_nterm_spacers_for_next(
                seq,
                pos,
                has_tag_or_leader=has_tag_or_leader,
                has_unambiguous_cassette=has_unambiguous,
            )
            if nxt is None:
                break
            tname2, pos, is_tl2 = nxt
            tags.append(tname2)
            has_tag_or_leader = has_tag_or_leader or is_tl2
        # Optional trailing N-term linker after matched cassette
        m_tr = _NTERM_TRAILING_LINKER_RE.match(seq, pos)
        if m_tr:
            pos = m_tr.end()
        if pos > best_end:
            best_end = pos
            best_tags = tuple(tags)

    return best_end, best_tags


def _match_cterm_element(
    sub: str,
    *,
    has_downstream_affinity_tag: bool,
    has_downstream_cassette: bool,
) -> Optional[Tuple[str, int, bool, bool]]:
    """Try matching a C-terminal cassette element anchored at the end of `sub`.

    Returns `(tag_name, start_idx_in_sub, is_affinity_tag, requires_leading_gs_if_alone)` or None.
    """
    for name, pat in _CTERM_AFFINITY_TAGS:
        m = pat.search(sub)
        if m:
            return name, m.start(), True, False

    m_h5 = _CTERM_HIS5_RE.search(sub)
    if m_h5:
        prefix_part = sub[: m_h5.start()]
        for p in _CANONICAL_C_HIS5_PREFIXES:
            if prefix_part.endswith(p):
                start_h5 = m_h5.start() - len(p) if p == "KL" else m_h5.start()
                return "His_tag", start_h5, True, False

    for name, pat in _CTERM_LONG_PROTEASES:
        m = pat.search(sub)
        if m:
            return name, m.start(), False, False

    if has_downstream_cassette:
        m_ek = _CTERM_ENTEROKINASE_RE.search(sub)
        if m_ek:
            return "Enterokinase", m_ek.start(), False, False

    if has_downstream_affinity_tag:
        for name, pat in _CTERM_CONDITIONAL_SHORT_PROTEASES:
            m = pat.search(sub)
            if m:
                return name, m.start(), False, False

    m_sort = _CTERM_SORTASE_RE.search(sub)
    if m_sort:
        if has_downstream_affinity_tag:
            return "Sortase_LPETG", m_sort.start(), False, False
        if _CTERM_EXPLICIT_GS_LINKER_SUFFIX_RE.search(sub[: m_sort.start()]):
            return "Sortase_LPETG", m_sort.start(), False, True

    m_ctag = _CTERM_CTAG_RE.search(sub)
    if m_ctag:
        if has_downstream_affinity_tag:
            return "C_tag", m_ctag.start(), False, False
        if _CTERM_EXPLICIT_GS_LINKER_SUFFIX_RE.search(sub[: m_ctag.start()]):
            return "C_tag", m_ctag.start(), False, True

    m_tl = _CTERM_TANDEM_LINKER_RE.search(sub)
    if m_tl:
        return "Tandem_GGGGS", m_tl.start(), False, False

    return None


def _consume_cterm_spacers_for_prev(
    seq: str,
    end: int,
    *,
    has_downstream_affinity_tag: bool,
    has_downstream_cassette: bool,
    depth: int = 0,
) -> Optional[Tuple[str, int, bool, bool]]:
    """Consume 0+ inter-element C-term spacers ONLY if preceded on the left by another cassette element."""
    sub = seq[:end]
    direct = _match_cterm_element(
        sub,
        has_downstream_affinity_tag=has_downstream_affinity_tag,
        has_downstream_cassette=has_downstream_cassette,
    )
    if direct is not None:
        return direct

    if depth >= 2 or not has_downstream_cassette:
        return None

    tried_starts = set()
    for sp_pat in _CTERM_INTER_SPACER_SUFFIX_PATTERNS:
        m_sp = sp_pat.search(sub)
        if not m_sp or m_sp.start() == end:
            continue
        sp_str = m_sp.group(0)
        cand_starts = (
            range(m_sp.start(), end)
            if set(sp_str) <= {"G", "S"} and len(sp_str) > 1
            else (m_sp.start(),)
        )
        for prev_end in cand_starts:
            if prev_end in tried_starts or prev_end == 0:
                continue
            tried_starts.add(prev_end)
            hit = _match_cterm_element(
                seq[:prev_end],
                has_downstream_affinity_tag=has_downstream_affinity_tag,
                has_downstream_cassette=has_downstream_cassette,
            )
            if hit is not None:
                return hit
            rec = _consume_cterm_spacers_for_prev(
                seq,
                prev_end,
                has_downstream_affinity_tag=has_downstream_affinity_tag,
                has_downstream_cassette=has_downstream_cassette,
                depth=depth + 1,
            )
            if rec is not None:
                return rec
    return None


def _strip_cterm_once(seq: str) -> Tuple[int, Tuple[str, ...]]:
    """Find valid C-terminal construct cassette anchored at len(seq).

    Returns `(new_end_pos, tags_in_left_to_right_order)`.
    """
    end = len(seq)
    tags_rev: List[str] = []
    has_affinity = False
    has_cassette = False
    last_req_gs = False

    while end > 0:
        hit = _consume_cterm_spacers_for_prev(
            seq,
            end,
            has_downstream_affinity_tag=has_affinity,
            has_downstream_cassette=has_cassette,
        )
        if hit is None:
            break
        tname, start_idx, is_aff, req_gs = hit
        tags_rev.append(tname)
        has_affinity = has_affinity or is_aff
        has_cassette = True
        last_req_gs = req_gs
        end = start_idx

    if not has_cassette:
        return len(seq), ()

    # At the innermost (protein-facing) boundary, consume at most ONE canonical C-term linker/scar.
    sub = seq[:end]
    if last_req_gs:
        m_gs = _CTERM_EXPLICIT_GS_LINKER_SUFFIX_RE.search(sub)
        if m_gs:
            end = m_gs.start()
    else:
        m_in = _CTERM_INNERMOST_SCAR_SUFFIX_RE.search(sub)
        if m_in:
            end = m_in.start()

    return end, tuple(reversed(tags_rev))


def strip_construct_tags(
    seq: str,
    min_remaining_len: int = 30,
    sanitize: bool = True,
) -> ConstructStripResult:
    """Sanitize sequence to canonical uppercase 20-AA characters (when `sanitize=True`) and
    deterministically strip N- and C-terminal recombinant construct tags, protease cleavage
    sites, linkers, and plasmid secretion leaders.

    Never strips internal motifs or bare cloning scars without an anchored
    tag/leader/long-protease/tandem-linker cassette. Returns the sanitized sequence
    unchanged if stripping would leave fewer than `min_remaining_len` residues.
    """
    base = sanitize_aa_seq(seq) if sanitize else seq
    if not base:
        return ConstructStripResult(seq, "", 0, 0, (), ())

    cur = base
    n_len = 0
    c_len = 0
    n_tags_all: List[str] = []
    c_tags_all_rev: List[Tuple[str, ...]] = []

    # Iteratively strip N- and C-terminal cassettes until fixed point
    while True:
        n_end, n_tags = _strip_nterm_once(cur)
        if n_end > 0:
            n_tags_all.extend(n_tags)
            n_len += n_end
            cur = cur[n_end:]
        c_end, c_tags = _strip_cterm_once(cur)
        if c_end < len(cur):
            c_tags_all_rev.append(c_tags)
            c_len += len(cur) - c_end
            cur = cur[:c_end]
        if n_end == 0 and c_end == len(cur):
            break

    if len(cur) < min_remaining_len:
        return ConstructStripResult(seq, base, 0, 0, (), ())

    c_tags_flat: List[str] = []
    for grp in reversed(c_tags_all_rev):
        c_tags_flat.extend(grp)

    return ConstructStripResult(
        raw_seq=seq,
        cleaned_seq=cur,
        stripped_n_len=n_len,
        stripped_c_len=c_len,
        stripped_n_tags=tuple(n_tags_all),
        stripped_c_tags=tuple(c_tags_flat),
    )


def normalize_construct_seq(seq: str, min_remaining_len: int = 30, sanitize: bool = True) -> str:
    """Return the sanitized, construct-tag-stripped canonical 20-AA sequence."""
    return strip_construct_tags(seq, min_remaining_len=min_remaining_len, sanitize=sanitize).cleaned_seq


"""Unit tests and empirical Swiss-Prot / natural / synthetic audit for construct_normalizer.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROUND2_DIR = Path(__file__).resolve().parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

from construct_normalizer import (
    ConstructStripResult,
    normalize_construct_seq,
    sanitize_aa_seq,
    strip_construct_tags,
)


CORE_A = "AKLVFFAEDVGSNKGAIIGLMVGGVVIAKLVFFAEDVGSNKGAIIGLMVGGVVI"  # 54 aa
CORE_M = "M" + CORE_A  # 55 aa starting with Met1


class TestConstructNormalizer(unittest.TestCase):
    def test_pet28a_ndei_preserves_met1(self):
        # pET28a NdeI: MGSSHHHHHHSSGLVPRGSH + M... -> strips 20 aa, preserves Met1
        seq = "MGSSHHHHHHSSGLVPRGSH" + CORE_M
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.stripped_n_len, 20)
        self.assertEqual(res.stripped_c_len, 0)
        self.assertEqual(res.cleaned_seq, CORE_M)
        self.assertEqual(res.stripped_n_tags, ("His_tag", "Thrombin"))

    def test_pet28a_bamhi_strips_34aa(self):
        # pET28a BamHI: MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGS + core -> strips all 34 aa
        seq = "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGS" + CORE_A
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.stripped_n_len, 34)
        self.assertEqual(res.cleaned_seq, CORE_A)
        self.assertEqual(res.stripped_n_tags, ("His_tag", "Thrombin", "T7_tag"))

    def test_pet15b(self):
        seq = "MGSSHHHHHHSSGLVPRGSH" + CORE_M
        self.assertEqual(normalize_construct_seq(seq), CORE_M)

    def test_pet21b_cterm(self):
        seq = CORE_M + "KLAAALEHHHHHH"
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.stripped_n_len, 0)
        self.assertEqual(res.stripped_c_len, 13)
        self.assertEqual(res.cleaned_seq, CORE_M)
        self.assertEqual(res.stripped_c_tags, ("His_tag",))

    def test_pet22b_pelb_and_cterm(self):
        pelb = "MKYLLPTAAAGLLLLAAQPAMA"
        seq = pelb + CORE_A + "LEHHHHHH"
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.stripped_n_len, len(pelb))
        self.assertEqual(res.stripped_c_len, 8)
        self.assertEqual(res.cleaned_seq, CORE_A)
        self.assertEqual(res.stripped_n_tags, ("PelB",))
        self.assertEqual(res.stripped_c_tags, ("His_tag",))

    def test_pet30a_52aa_leader(self):
        leader = "MHHHHHHSSGLVPRGSGMKETAAAKFERQHMDSPDLGTDDDDKAMADIGSEF"
        self.assertEqual(len(leader), 52)
        seq = leader + CORE_A
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.stripped_n_len, 52)
        self.assertEqual(res.cleaned_seq, CORE_A)
        self.assertEqual(res.stripped_n_tags, ("His_tag", "Thrombin", "S_tag", "Enterokinase"))

    def test_sgc_tev_vector(self):
        seq = "MHHHHHHSSGVDLGTENLYFQS" + CORE_A
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.cleaned_seq, CORE_A)
        self.assertEqual(res.stripped_n_tags, ("His_tag", "TEV"))

    def test_pproex_tev_vector(self):
        seq = "MSYYHHHHHHDYDIPTTENLYFQG" + CORE_A
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.cleaned_seq, CORE_A)
        self.assertEqual(res.stripped_n_tags, ("His_tag", "TEV"))

    def test_tev_preserves_native_met1(self):
        seq = "MHHHHHHSSGVDLGTENLYFQ" + CORE_M
        res = strip_construct_tags(seq)
        self.assertEqual(res.cleaned_seq, CORE_M)

    def test_3xflag_ggggs_levlfqgp(self):
        tag = "DYKDHDGDYKDHDIDYKDDDDKGGGGSLEVLFQGP"
        seq = tag + CORE_A
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.stripped_n_len, len(tag))
        self.assertEqual(res.cleaned_seq, CORE_A)
        self.assertEqual(res.stripped_n_tags, ("3xFLAG", "HRV_3C"))

    def test_igk_ha_ggggs(self):
        tag = "METDTLLLWVLLLWVPGSTGDYPYDVPDYAGGGG" + "S"
        seq = tag + CORE_A
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.cleaned_seq, CORE_A)
        self.assertEqual(res.stripped_n_tags, ("IgK", "HA"))

    def test_twinstrep_nterm_and_cterm(self):
        twinstrep = "WSHPQFEKGGGSGGGSGGSAWSHPQFEK"
        self.assertEqual(normalize_construct_seq(twinstrep + CORE_A), CORE_A)
        self.assertEqual(normalize_construct_seq(CORE_A + twinstrep), CORE_A)

    def test_strep_ii_variants(self):
        for tag in ("WSHPQFEK", "SAWSHPQFEK", "NWSHPQFEK"):
            self.assertEqual(normalize_construct_seq(tag + CORE_A), CORE_A)
            self.assertEqual(normalize_construct_seq(CORE_A + tag), CORE_A)

    def test_cterm_ggggs_enlyfqg_his6(self):
        seq = CORE_M + "GGGGSENLYFQGHHHHHH"
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.cleaned_seq, CORE_M)
        self.assertEqual(res.stripped_c_tags, ("TEV", "His_tag"))

        # Protein ending in native restriction-like residues (KL, GS, G) must NOT lose native tail!
        for native_tail in ("KL", "GS", "G", "S", "PR", "GT"):
            core_t = CORE_M + native_tail
            self.assertEqual(normalize_construct_seq(core_t + "LEHHHHHH"), core_t)
            self.assertEqual(normalize_construct_seq(core_t + "GGGGSENLYFQGLEHHHHHH"), core_t)

    def test_cterm_sortase_lpetgg_his6(self):
        seq = CORE_M + "LPETGGHHHHHH"
        res = strip_construct_tags(seq)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.cleaned_seq, CORE_M)
        self.assertEqual(res.stripped_c_tags, ("Sortase_LPETG", "His_tag"))

    def test_cterm_ctag_epea_rules(self):
        # Bare EPEA is NOT stripped
        bare = CORE_M + "EPEA"
        self.assertFalse(strip_construct_tags(bare).was_stripped)
        # GGGGS + EPEA IS stripped
        with_gs = CORE_M + "GGGGSEPEA"
        res = strip_construct_tags(with_gs)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.cleaned_seq, CORE_M)
        self.assertEqual(res.stripped_c_tags, ("C_tag",))

    def test_cterm_sortase_bare_not_stripped(self):
        self.assertFalse(strip_construct_tags(CORE_M + "LPETG").was_stripped)
        self.assertFalse(strip_construct_tags(CORE_M + "LPETGG").was_stripped)

    def test_secretion_leaders_all(self):
        leaders = [
            "MKYLLPTAAAGLLLLAAQPAMA",
            "MKKTAIAIAVALAGFATVAQA",
            "MKKIWLALAGLVLAFSASA",
            "MKIKTGARILALSALTTMMFSASALA",
            "MKQSTIALALLPLLFTPVTKA",
            "METDTLLLWVLLLWVPGSTGD",
            "METDTLLLWVLLLWVPGSTG",
            "MYRMQLLSCIALSLALVTNS",
            "MEFGLSWVFLVALFRGVQC",
            "MGWSCIILFLVATATGVHS",
            "MVSAIVLYVLLAAAAHSAFA",
            "MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA",
            "MKFLVNVALVFMVVYISYIYA",
            "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA",
        ]
        for ldr in leaders:
            res = strip_construct_tags(ldr + CORE_A)
            self.assertTrue(res.was_stripped, f"Failed for leader {ldr}")
            self.assertEqual(res.cleaned_seq, CORE_A)

    def test_epitope_tags_all(self):
        tags = [
            "KDHLIHNVHKEEHAHAHNK",  # HAT
            "HNH" * 6,  # HN
            "HN" * 6,  # HN
            "DYKDDDDK",  # FLAG
            "YPYDVPDYA",  # HA
            "EQKLISEEDL",  # Myc
            "GKPIPNPLLGLDST",  # V5
            "IPNPLLGLD",  # V5 short
            "GLNDIFEAQKIEWHE",  # AviTag
            "KETAAAKFERQHMDS",  # S-tag
            "ASMTGGQQMG",  # T7-tag
            "GAPVPYPDPLEPR",  # E-tag
            "PDRVRAVSHWSS",  # Spot-tag
            "SRLEEELRRRLTE",  # ALFA-tag
            "PSRLEEELRRRLTEP",  # ALFA-tag padded
            "RGVPHIVMVDAYKRYK",  # SpyTag
            "VPTIVMVDAYKRYK",  # SpyTag002
            "AHIVMVDAYKPTK",  # SpyTag001
            "VSGWRLFKKIS",  # HiBiT
        ]
        for t in tags:
            self.assertEqual(normalize_construct_seq(t + CORE_A), CORE_A, f"N-term failed for {t}")
            self.assertEqual(normalize_construct_seq(CORE_A + t), CORE_A, f"C-term failed for {t}")

    def test_his5_rules(self):
        # His5 with canonical N-term prefix -> stripped
        self.assertEqual(normalize_construct_seq("MRGSHHHHH" + CORE_A), CORE_A)
        self.assertEqual(normalize_construct_seq("MGSSHHHHH" + CORE_A), CORE_A)
        # Bare M + His5 -> NOT stripped
        self.assertFalse(strip_construct_tags("MHHHHH" + CORE_A).was_stripped)
        # His5 with canonical C-term prefix -> stripped (including KLHHHHH)
        self.assertEqual(normalize_construct_seq(CORE_M + "KLAAALEHHHHH"), CORE_M)
        self.assertEqual(normalize_construct_seq(CORE_M + "LEHHHHH"), CORE_M)
        self.assertEqual(normalize_construct_seq(CORE_M + "KLHHHHH"), CORE_M)
        # Native ...KL before His6 is preserved
        self.assertEqual(normalize_construct_seq(CORE_M + "KL" + "HHHHHH"), CORE_M + "KL")
        # Bare His5 at C-term -> NOT stripped
        self.assertFalse(strip_construct_tags(CORE_M + "HHHHH").was_stripped)

    def test_gs_spacer_backtracking_adjacent_gs_tags(self):
        # N-term tags starting with G/S after G/S spacer
        self.assertEqual(normalize_construct_seq("MHHHHHHGGGKPIPNPLLGLDST" + CORE_A), CORE_A)
        self.assertEqual(normalize_construct_seq("MHHHHHHSSGLNDIFEAQKIEWHE" + CORE_A), CORE_A)
        self.assertEqual(normalize_construct_seq("MHHHHHHGGSAWSHPQFEK" + CORE_A), CORE_A)
        # C-term tags/proteases ending with G/S before G/S spacer
        self.assertEqual(normalize_construct_seq(CORE_M + "LVPRGSGGHHHHHH"), CORE_M)
        self.assertEqual(normalize_construct_seq(CORE_M + "VSGWRLFKKISGGHHHHHH"), CORE_M)
        self.assertEqual(normalize_construct_seq(CORE_M + "PDRVRAVSHWSSGGHHHHHH"), CORE_M)
        self.assertEqual(normalize_construct_seq(CORE_M + "ASMTGGQQMGGGHHHHHH"), CORE_M)

    def test_special_char_and_case_sanitization(self):
        # Trailing '*', whitespace, gaps, digits, lowercase, non-canonical AAs, and <eos>/<mask> tokens
        dirty = "  mgsshhhhhhssglvprgsh\n" + CORE_M[:20].lower() + "-.123*XBUZJO<mask><eos> " + CORE_M[20:] + "lehhhhhh*\r\n"
        res = strip_construct_tags(dirty)
        self.assertTrue(res.was_stripped)
        self.assertEqual(res.cleaned_seq, CORE_M)
        self.assertEqual(res.stripped_n_tags, ("His_tag", "Thrombin"))
        self.assertEqual(res.stripped_c_tags, ("His_tag",))
        # Short sequence hitting min_remaining_len still returns sanitized 20-AA string
        short_dirty = "mgsshhhhhh" + "aklvffaedvgsnkgaiig*"
        self.assertEqual(normalize_construct_seq(short_dirty, min_remaining_len=30), "MGSSHHHHHHAKLVFFAEDVGSNKGAIIG")
        self.assertEqual(sanitize_aa_seq("<cls>ac*d-ef<eos>"), "ACDEF")

    def test_zero_false_positive_bare_scars_and_short_proteases(self):
        scars = ["MGS", "MGSS", "LE", "KLAAALE", "GGGGS", "GSHM", "IEGR", "IDGR", "WELQ", "DDDDK"]
        for sc in scars:
            self.assertFalse(strip_construct_tags(sc + CORE_A).was_stripped, f"False N-strip on {sc}")
            self.assertFalse(strip_construct_tags(CORE_M + sc).was_stripped, f"False C-strip on {sc}")

        # Factor Xa / WELQut ARE stripped when paired with an affinity tag
        self.assertEqual(normalize_construct_seq("MHHHHHHIEGR" + CORE_A), CORE_A)
        self.assertEqual(normalize_construct_seq("MHHHHHHWELQ" + CORE_A), CORE_A)
        self.assertEqual(normalize_construct_seq(CORE_M + "IEGRHHHHHH"), CORE_M)
        self.assertEqual(normalize_construct_seq(CORE_M + "WELQHHHHHH"), CORE_M)

    def test_tandem_ggggs_linker_only_ge_2(self):
        self.assertFalse(strip_construct_tags("GGGGS" + CORE_A).was_stripped)
        self.assertFalse(strip_construct_tags("MGGGGS" + CORE_A).was_stripped)
        self.assertFalse(strip_construct_tags(CORE_M + "GGGGS").was_stripped)
        self.assertEqual(normalize_construct_seq("GGGGSGGGGS" + CORE_A), CORE_A)
        self.assertEqual(normalize_construct_seq("MGGGGSGGGGS" + CORE_A), CORE_A)
        self.assertEqual(normalize_construct_seq(CORE_M + "GGGGSGGGGS"), CORE_M)

    def test_internal_motifs_untouched(self):
        seq = CORE_A[:20] + "HHHHHHGGGGSENLYFQGDYKDDDDK" + CORE_A[20:]
        res = strip_construct_tags(seq)
        self.assertFalse(res.was_stripped)
        self.assertEqual(res.cleaned_seq, seq)

    def test_min_remaining_len_safety_floor(self):
        short_core = "AKLVFFAEDVGSNKGAIIGLMVGGV"  # 25 aa < 30
        seq = "MGSSHHHHHHSSGLVPRGSH" + short_core
        res = strip_construct_tags(seq, min_remaining_len=30)
        self.assertFalse(res.was_stripped)
        self.assertEqual(res.cleaned_seq, seq)

    def test_idempotence(self):
        vectors = [
            "MGSSHHHHHHSSGLVPRGSH" + CORE_M,
            "MKYLLPTAAAGLLLLAAQPAMA" + CORE_A + "KLAAALEHHHHHH",
            "MHHHHHHSSGLVPRGSGMKETAAAKFERQHMDSPDLGTDDDDKAMADIGSEF" + CORE_A + "GGGGSENLYFQGHHHHHH",
            "DYKDHDGDYKDHDIDYKDDDDKGGGGSLEVLFQGP" + CORE_A + "LPETGGHHHHHH",
            ("MGSSHHHHHH" * 10) + CORE_M + ("LEHHHHHH" * 10),
        ]
        for v in vectors:
            once = strip_construct_tags(v)
            twice = strip_construct_tags(once.cleaned_seq)
            self.assertFalse(twice.was_stripped, f"Not idempotent on {v}")
            self.assertEqual(twice.cleaned_seq, once.cleaned_seq)


if __name__ == "__main__":
    unittest.main(verbosity=2)

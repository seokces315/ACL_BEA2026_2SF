"""
ClosedTrackFeatureExtractorV4
=================================
V3 → V4 변경 사항:

  [BUG FIX]
  - _count_silent_patterns: len < 2 방어 추가 (이슈 B)

  [REMOVED]
  - Consonant_Ratio  (Vowel_Ratio와 완전 공선성, 이슈 A)
  - Length_Diff_Abs  (Char_Count_Diff와 redundant, 이슈 C)

  [ADDED]
  - Vowel_Complexity  (영어 이중모음 ea/ou/ai 등, 스페인어 화자 철자 오류 주요 원인)

  [OPTIMIZED]
  - _crosslingual_features: 단일 apply로 배치 처리 (2~3× 속도 향상, 이슈 효율성)
    en/l1 문자열을 행마다 한 번만 파싱 → Lev, JW, Bigram, Phonetic, Cognate 동시 계산

최종 피처 수: ~55개 (bert_pred 없을 때) / ~58개 (bert_pred 있을 때)
"""

import re
import warnings
from collections import Counter
from itertools import groupby
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# Levenshtein 라이브러리 처리
# ──────────────────────────────────────────────────────────────
try:
    import Levenshtein as _lev_lib
    _LEV_AVAILABLE = True
except ImportError:
    _LEV_AVAILABLE = False
    print("[경고] python-Levenshtein 없음 — 순수 Python fallback 사용 (느림)")


def _lev_distance_pure(s1: str, s2: str) -> int:
    """python-Levenshtein 없을 때 순수 Python 구현"""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for c1 in s1:
        curr = [prev[0] + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


def _jaro_winkler_pure(s1: str, s2: str) -> float:
    """Jaro-Winkler 순수 Python fallback"""
    if not s1 or not s2:
        return 0.0
    match_dist = max(len(s1), len(s2)) // 2 - 1
    s1_m = [False] * len(s1)
    s2_m = [False] * len(s2)
    matches = transpositions = 0
    for i, c1 in enumerate(s1):
        lo = max(0, i - match_dist)
        hi = min(i + match_dist + 1, len(s2))
        for j in range(lo, hi):
            if s2_m[j] or c1 != s2[j]:
                continue
            s1_m[i] = s2_m[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    k = 0
    for i, matched in enumerate(s1_m):
        if not matched:
            continue
        while not s2_m[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    jaro = (
        matches / len(s1)
        + matches / len(s2)
        + (matches - transpositions / 2) / matches
    ) / 3.0
    prefix = sum(1 for a, b in zip(s1[:4], s2[:4]) if a == b)
    # 첫 불일치에서 멈춤
    p = 0
    for a, b in zip(s1[:4], s2[:4]):
        if a == b:
            p += 1
        else:
            break
    prefix = p
    return jaro + prefix * 0.1 * (1.0 - jaro)


def _lev(s1: str, s2: str) -> int:
    if _LEV_AVAILABLE:
        return _lev_lib.distance(s1, s2)
    return _lev_distance_pure(s1, s2)


def _jaro_wink(s1: str, s2: str) -> float:
    if _LEV_AVAILABLE:
        try:
            return _lev_lib.jaro_winkler(s1, s2)
        except AttributeError:
            pass  # 구버전 라이브러리
    return _jaro_winkler_pure(s1, s2)


# ──────────────────────────────────────────────────────────────
# 도메인 상수
# ──────────────────────────────────────────────────────────────

ENGLISH_DIGRAPHS: frozenset = frozenset({
    "th", "sh", "ch", "ph", "gh", "wh", "ck", "wr", "kn",
    "gn", "mb", "mn", "ps", "pn", "qu", "ng", "nk",
})

# 스페인어 접미사 → 영어 접미사 체계적 대응
SUFFIX_CORRESPONDENCES: dict = {
    "ción":  "tion",
    "sión":  "sion",
    "dad":   "ty",
    "tad":   "ty",
    "mente": "ly",
    "oso":   "ous",
    "osa":   "ous",
    "ivo":   "ive",
    "iva":   "ive",
    "ble":   "ble",
    "ismo":  "ism",
    "ista":  "ist",
    "ura":   "ure",
    "encia": "ence",
    "ancia": "ance",
    "ante":  "ant",
    "ente":  "ent",
}

IRREGULAR_VOWEL_PATTERNS: tuple = ("ough", "eigh", "augh", "ould", "eous", "ious", "oeu")

SUFFIXES: list = [
    "tion", "sion", "ness", "ment", "able", "ible", "ful",  "less",
    "ous",  "ive",  "ing",  "ed",   "er",   "est",  "ly",   "ism",
    "ity",  "ence", "ance", "ship", "dom",  "hood", "al",   "ical",
    "ary",  "ory",  "ic",   "eous", "ious",
]

PREFIXES: list = [
    "un",    "re",    "pre",   "dis",   "mis",   "over",  "under", "out",
    "sub",   "super", "anti",  "auto",  "bi",    "co",    "de",    "ex",
    "inter", "multi", "non",   "semi",  "trans", "ultra", "up",
]

ABSTRACT_SUFFIXES: frozenset = frozenset([
    "ism", "ity", "ence", "ance", "ness", "ment", "ship", "dom", "hood"
])

IRREGULAR_VERBS: frozenset = frozenset({
    "went",   "came",   "saw",    "got",    "made",   "took",   "gave",   "found",
    "said",   "told",   "thought","brought","bought", "caught", "taught",
    "felt",   "left",   "held",   "kept",   "slept",  "met",    "sent",   "spent",
    "built",  "lost",   "sat",    "stood",  "understood","read", "heard",
    "knew",   "grew",   "threw",  "drew",   "flew",   "wore",   "broke",  "spoke",
    "chose",  "drove",  "rode",   "rose",   "wrote",  "ate",    "fell",
    "began",  "ran",    "swam",   "sang",   "rang",   "drank",  "sank",
})


# ══════════════════════════════════════════════════════════════
class ClosedTrackFeatureExtractorV5:
    """
    Closed Track KVL-Spanish 난이도 예측용 피처 추출기 V5 (극한의 언어학적 휴리스틱)

    V4 → V5 변경 사항:
    [REMOVED] 중요도 0에 수렴하는 불필요한 노이즈 피처 삭제 
      (Is_Compound, Repeated_Char_Max, Target_In_Context, Clue_Hidden_Count, Irregular_Vowel_Count, CV_Complexity 등)
    [ADDED] 스페인어 화자 특화 철자/발음 함정 (Spanish Phonological Traps)
      - s+자음 시작 (es-로 발음하는 습관)
      - h 묵음, ph/gh (f로 헷갈림)
      - th 발음 (d/z로 헷갈림)
      - 스페인어에 없는 이중 자음 (tt, dd, mm 등)
    [ADDED] 스페인어-영어 위장 동족어 및 불규칙 접미사 함정 (Irregular Suffix Translation)
    """

    def __init__(self, train_df: pd.DataFrame) -> None:
        self.train_df = train_df.copy()
        print("[V4 초기화] 통계 계산 중 ...")

        # ── 1. 데이터셋 출현 빈도 (코퍼스 빈도 아님)
        self.dataset_freq_map: dict = (
            self.train_df["en_target_word"].str.lower().value_counts().to_dict()
        )
        self.all_words: list = (
            self.train_df["en_target_word"].str.lower().unique().tolist()
        )
        print(f"  고유 단어: {len(self.dataset_freq_map)}개")

        # ── 2. GLMM 전역 통계
        _has = "GLMM_score" in self.train_df.columns
        self.global_mean: float = self.train_df["GLMM_score"].mean() if _has else 0.0
        self.global_std:  float = self.train_df["GLMM_score"].std()  if _has else 1.0

        # ── 3. POS별 난이도
        if "en_target_pos" in self.train_df.columns and _has:
            g = self.train_df.groupby("en_target_pos")["GLMM_score"]
            self.pos_difficulty_map: dict = g.mean().to_dict()
            self.pos_std_map:        dict = g.std().to_dict()
        else:
            self.pos_difficulty_map = {}
            self.pos_std_map        = {}

        # ── 4. 단어 길이별 난이도
        if _has:
            _tmp = self.train_df.copy()
            _tmp["_wlen"] = _tmp["en_target_word"].str.len()
            self.len_difficulty_map: dict = (
                _tmp.groupby("_wlen")["GLMM_score"].mean().to_dict()
            )
        else:
            self.len_difficulty_map = {}

        # ── 5. 빈도 순위 맵
        _freq_s = self.train_df["en_target_word"].str.lower().value_counts()
        _n      = len(_freq_s)
        self.rank_map: dict = {
            w: (r + 1) / _n for r, w in enumerate(_freq_s.index)
        }

        # ── 6. POS 분포
        if "en_target_pos" in self.train_df.columns:
            self.pos_freq_map: dict = (
                self.train_df["en_target_pos"].value_counts(normalize=True).to_dict()
            )
        else:
            self.pos_freq_map = {}

        # ── 7. 단어별 POS 다양도 & 주 POS (obscure sense 탐지)
        if "en_target_pos" in self.train_df.columns:
            _grp = self.train_df.groupby(
                self.train_df["en_target_word"].str.lower()
            )
            self.word_pos_variety: dict = _grp["en_target_pos"].nunique().to_dict()
            self.word_main_pos:    dict = (
                _grp["en_target_pos"]
                .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "")
                .to_dict()
            )
        else:
            self.word_pos_variety = {}
            self.word_main_pos    = {}

        # ── 8. 첫 글자 정보량 (clue entropy)
        _fl: dict = {}
        for w in self.all_words:
            if w:
                _fl[w[0]] = _fl.get(w[0], 0) + 1
        _total = sum(_fl.values()) or 1
        self.first_letter_info: dict = {
            k: -np.log2(v / _total) for k, v in _fl.items()
        }

        # ── 9. Polysemy 맵
        self.en_polysemy_map: dict = (
            self.train_df.groupby(
                self.train_df["en_target_word"].str.lower()
            )["L1_source_word"].nunique().to_dict()
        )
        self.l1_polysemy_map: dict = (
            self.train_df.groupby(
                self.train_df["L1_source_word"].str.lower()
            )["en_target_word"].nunique().to_dict()
        )

        # ── 10. Clue 패턴별 통계
        self._compute_clue_statistics()

        print(f"[V4 초기화 완료] train {len(train_df)}개")

    # ----------------------------------------------------------
    def _compute_clue_statistics(self) -> None:
        self.clue_stats: dict = {}
        if "en_target_clue" not in self.train_df.columns:
            return
        if "GLMM_score" not in self.train_df.columns:
            return

        def _pat(row):
            clue = str(row["en_target_clue"]) if pd.notna(row["en_target_clue"]) else ""
            wlen = len(str(row["en_target_word"])) if pd.notna(row["en_target_word"]) else 0
            fc   = next((c.lower() for c in clue if c not in "_- "), "*")
            rev  = sum(1 for c in clue if c not in "_- ")
            return (fc, wlen, rev)

        _tmp = self.train_df.copy()
        _tmp["_cpat"] = _tmp.apply(_pat, axis=1)
        _stats = _tmp.groupby("_cpat")["GLMM_score"].agg(["mean", "std", "count"])
        self.clue_stats = _stats.to_dict("index")

    # ══════════════════════════════════════════════════════════
    # STATIC HELPERS
    # ══════════════════════════════════════════════════════════

    @staticmethod
    def _count_digraphs(word: str) -> int:
        if not isinstance(word, str):
            return 0
        w = word.lower()
        return sum(1 for dg in ENGLISH_DIGRAPHS if dg in w)

    @staticmethod
    def _count_silent_patterns(word: str) -> int:
        # BUG FIX (V3 이슈 B): len < 2 방어
        if not isinstance(word, str) or len(word) < 2:
            return 0
        w     = word.lower()
        count = 0
        if w[:2] in ("kn", "wr", "gn", "ps", "pn", "mn"):
            count += 1
        if w[-2:] in ("mb", "mn", "gn"):
            count += 1
        if "igh" in w:
            count += 1
        if w.endswith("e") and len(w) > 3:   # silent e
            count += 1
        return count

    @staticmethod
    def _count_double_consonants(word: str) -> int:
        if not isinstance(word, str):
            return 0
        return len(re.findall(r"([bcdfghjklmnpqrstvwxyz])\1", word.lower()))

    @staticmethod
    def _count_irregular_vowels(word: str) -> int:
        if not isinstance(word, str):
            return 0
        w = word.lower()
        return sum(1 for p in IRREGULAR_VOWEL_PATTERNS if p in w)

    @staticmethod
    def _vowel_complexity(word: str) -> int:
        """연속 이중모음 수 (ea, ou, ai 등 — 스페인어 화자 철자 오류 주요 원인)"""
        if not isinstance(word, str):
            return 0
        return len(re.findall(r"[aeiou]{2,}", word.lower()))

    @staticmethod
    def _spanish_phonological_traps(word: str) -> int:
        """스페인어 화자가 직관적으로 철자를 유추하기 힘든 영어 특유의 발음/철자 함정"""
        if not isinstance(word, str):
            return 0
        w = word.lower()
        traps = 0
        
        # 1. s + 자음 시작 (스페인어 화자들은 앞에 'e'를 붙여서 es-로 발음하려는 경향이 강함. 예: special -> especial)
        if re.match(r"^s[bcdfghjklmnpqrstvwxyz]", w):
            traps += 1
            
        # 2. 'ph', 'gh', 'h' (스페인어에서 h는 묵음이고, f 사운드를 ph로 쓰는 것에 익숙하지 않음)
        if "ph" in w or "gh" in w:
            traps += 1
            
        # 3. 'th' (스페인어 화자들이 가장 발음/스펠링을 헷갈려하는 마찰음. d, z, s와 혼동)
        if "th" in w:
            traps += 1
            
        # 4. 스페인어에 존재하지 않는 이중 자음 (스페인어는 cc, ll, nn, rr 정도만 허용됨)
        # 영어의 bb, dd, ff, gg, mm, pp, ss, tt 등은 스페인어 화자가 하나만 쓰기 쉽다.
        if re.search(r"([bdfgjkmqstvxz])\1", w):
            traps += 1
            
        # 5. 'tion' / 'sion' 혼동 (스페인어 -ción, -sión 과 비슷하지만 t/s 구분이 헷갈림)
        if w.endswith("tion") or w.endswith("sion"):
            traps += 1
            
        return traps

    @staticmethod
    def _count_syllables(word: str) -> int:
        if not isinstance(word, str) or not word:
            return 1
        w = word.lower()
        groups = re.findall(r"[aeiouy]+", w)
        count = len(groups)
        if w.endswith("e") and count > 1:
            count -= 1
        return max(1, count)

    @staticmethod
    def _systematic_cognate(en: str, l1: str) -> float:
        if not en or not l1:
            return 0.0
        score = 0.0
        for l1_suf, en_suf in SUFFIX_CORRESPONDENCES.items():
            if l1.endswith(l1_suf) and en.endswith(en_suf):
                score += 1.0
                break
        common = sum(1 for a, b in zip(en, l1) if a == b
                     for _ in [None] if a == b)
        # zip 방식으로 재작성 (첫 불일치에서 중단)
        common = 0
        for a, b in zip(en, l1):
            if a == b:
                common += 1
            else:
                break
        score += common / max(len(en), len(l1))
        return score

    @staticmethod
    def _char_bigram_overlap(s1: str, s2: str) -> float:
        if len(s1) < 2 or len(s2) < 2:
            return 0.0
        ng1 = {s1[i: i + 2] for i in range(len(s1) - 1)}
        ng2 = {s2[i: i + 2] for i in range(len(s2) - 1)}
        return len(ng1 & ng2) / len(ng1 | ng2)

    @staticmethod
    def _soundex(word: str) -> str:
        if not isinstance(word, str) or not word:
            return "0000"
        codes = {
            "B":"1","F":"1","P":"1","V":"1",
            "C":"2","G":"2","J":"2","K":"2","Q":"2","S":"2","X":"2","Z":"2",
            "D":"3","T":"3",
            "L":"4",
            "M":"5","N":"5",
            "R":"6",
        }
        w = word.upper()
        coded = w[0]
        prev  = codes.get(w[0], "0")
        for ch in w[1:]:
            code = codes.get(ch, "0")
            if code != "0" and code != prev:
                coded += code
            prev = code if code != "0" else prev
        return (coded + "0000")[:4]

    def _phonetic_sim(self, w1: str, w2: str) -> float:
        c1, c2 = self._soundex(w1), self._soundex(w2)
        return sum(a == b for a, b in zip(c1, c2)) / 4.0

    @staticmethod
    def _estimate_morpheme_count(word: str) -> int:
        if not isinstance(word, str):
            return 1
        w     = word.lower()
        count = 1  # root
        for pre in PREFIXES:
            if w.startswith(pre) and len(w) > len(pre) + 2:
                count += 1
                w = w[len(pre):]
                break
        for suf in SUFFIXES:
            if w.endswith(suf) and len(w) > len(suf) + 2:
                count += 1
                w = w[: -len(suf)]
                for suf2 in ("al", "ful", "ous", "ive", "ment", "ly"):
                    if w.endswith(suf2) and len(w) > len(suf2) + 2:
                        count += 1
                        break
                break
        return count

    # ══════════════════════════════════════════════════════════
    # GROUP A — LEXICAL & SURFACE
    # ══════════════════════════════════════════════════════════

    def _lexical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        f   = pd.DataFrame(index=df.index)
        wrd = df["en_target_word"]

        max_freq = max(self.dataset_freq_map.values()) if self.dataset_freq_map else 1
        f["Dataset_Freq_Raw"] = wrd.str.lower().map(
            lambda x: self.dataset_freq_map.get(x, 0)
        )
        f["Freq_Rank_Norm"]   = wrd.str.lower().map(self.rank_map).fillna(1.0)

        f["Char_Count"]      = wrd.apply(lambda x: len(str(x)) if pd.notna(x) else 0)
        
        def _vowel_ratio(w):
            if not isinstance(w, str) or not w:
                return 0.5
            w = w.lower()
            v = sum(1 for c in w if c in "aeiou")
            c = sum(1 for c in w if c in "bcdfghjklmnpqrstvwxyz")
            t = v + c
            return v / t if t else 0.5

        f["Vowel_Ratio"] = wrd.apply(_vowel_ratio)

        f["Consonant_Cluster_Max"] = wrd.apply(
            lambda x: max((len(c) for c in re.findall(r"[bcdfghjklmnpqrstvwxyz]+", x.lower())), default=0)
            if isinstance(x, str) else 0
        )
        f["Has_Double_Letter"] = wrd.apply(
            lambda x: 1 if isinstance(x, str) and re.search(r"(.)\1", x.lower()) else 0
        )
        f["Letter_Rarity"] = wrd.apply(
            lambda x: sum(1 for c in x.lower() if c in "qxzjk") / len(x)
            if isinstance(x, str) and x else 0.0
        )
        return f

    # ══════════════════════════════════════════════════════════
    # GROUP B — SPELLING DIFFICULTY
    # ══════════════════════════════════════════════════════════

    def _spelling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        f   = pd.DataFrame(index=df.index)
        wrd = df["en_target_word"]

        f["Digraph_Count"]          = wrd.apply(self._count_digraphs)
        f["Silent_Letter_Count"]    = wrd.apply(self._count_silent_patterns)
        f["Double_Consonant_Count"] = wrd.apply(self._count_double_consonants)
        f["Vowel_Complexity"]       = wrd.apply(self._vowel_complexity)
        # V5 Super Feature 추가
        f["Spanish_Phono_Traps"]    = wrd.apply(self._spanish_phonological_traps)

        f["Spelling_Difficulty_Index"] = (
            f["Digraph_Count"]
            + f["Silent_Letter_Count"]
            + f["Double_Consonant_Count"]
            + f["Spanish_Phono_Traps"]
        )
        return f

    # ══════════════════════════════════════════════════════════
    # GROUP C — MORPHO-SYNTACTIC
    # ══════════════════════════════════════════════════════════

    def _morpho_features(self, df: pd.DataFrame) -> pd.DataFrame:
        f   = pd.DataFrame(index=df.index)
        wrd = df["en_target_word"]

        f["Syllable_Count"]     = wrd.apply(self._count_syllables)
        f["Morpheme_Count_Est"] = wrd.apply(self._estimate_morpheme_count)

        def _cnt_suf(w):
            if not isinstance(w, str): return 0
            return sum(1 for s in SUFFIXES if w.lower().endswith(s))
        def _cnt_pre(w):
            if not isinstance(w, str): return 0
            return sum(1 for p in PREFIXES if w.lower().startswith(p))
        def _morph_complexity(w):
            if not isinstance(w, str): return 0
            wl = w.lower()
            has_pre = any(wl.startswith(p) and len(wl) > len(p) + 2 for p in PREFIXES)
            has_suf = any(wl.endswith(s)   and len(wl) > len(s) + 2 for s in SUFFIXES)
            return int(has_pre) + int(has_suf)

        f["Suffix_Count"]     = wrd.apply(_cnt_suf)
        f["Prefix_Count"]     = wrd.apply(_cnt_pre)
        f["Morph_Complexity"] = wrd.apply(_morph_complexity)
        f["Is_Abstract"]      = wrd.apply(
            lambda x: 1 if isinstance(x, str) and any(x.lower().endswith(s) for s in ABSTRACT_SUFFIXES) else 0
        )

        pos_map = {
            "NOUN":1,"VERB":2,"ADJ":3,"ADV":4,
            "PROPN":5,"NUM":6,"X":7,"INTJ":8,
            "adjective":3,"noun":1,"verb":2,"adverb":4,
        }
        if "en_target_pos" in df.columns:
            f["POS_Encoded"]        = df["en_target_pos"].map(pos_map).fillna(0).astype(int)
            f["POS_Frequency"]      = df["en_target_pos"].map(self.pos_freq_map).fillna(0.0)
        else:
            for col in ("POS_Encoded", "POS_Frequency"):
                f[col] = 0

        return f

    # ══════════════════════════════════════════════════════════
    # GROUP D — CROSS-LINGUAL  [OPTIMIZED: 단일 배치 apply]
    # ══════════════════════════════════════════════════════════

    def _crosslingual_row(self, row) -> pd.Series:
        """행 단위 cross-lingual 피처 계산 (en/l1 문자열을 한 번만 파싱)"""
        en = str(row["en_target_word"]).lower() if pd.notna(row.get("en_target_word")) else ""
        l1 = str(row["L1_source_word"]).lower()  if pd.notna(row.get("L1_source_word"))  else ""

        en_len = len(en)
        l1_len = len(l1)
        maxlen = max(en_len, l1_len, 1)

        lev_raw = _lev(en, l1)

        return pd.Series({
            # 길이 관련
            "L1_Char_Count":    l1_len,
            "Char_Count_Diff":  en_len - l1_len,
            "Char_Count_Ratio": en_len / (l1_len + 1),
            # NOTE: Length_Diff_Abs 제거 (Char_Count_Diff와 redundant)
            # 편집 거리
            "Norm_Lev_Dist":    lev_raw / maxlen,
            "Lev_Dist_Raw":     lev_raw,
            # 유사도
            "JaroWinkler_Similarity": _jaro_wink(en, l1),
            "Bigram_Overlap":         self._char_bigram_overlap(en, l1),
            "Phonetic_Similarity":    self._phonetic_sim(en, l1),
            # LCS
            "LCS_Ratio":              self._lcs_ratio(en, l1, en_len),
            "LCS_Length":             self._lcs_len(en, l1),
            # Cognate
            "Cognate_Score":          self._cognate_heuristic(en, l1),
            "Systematic_Cognate":     self._systematic_cognate(en, l1),
            # Polysemy
            "Internal_Polysemy": self.en_polysemy_map.get(en, 1),
            "L1_Polysemy":       self.l1_polysemy_map.get(l1, 1),
        })

    def _crosslingual_features(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.apply(self._crosslingual_row, axis=1)

    @staticmethod
    def _lcs_len(s1: str, s2: str) -> int:
        if not s1 or not s2:
            return 0
        prev = [0] * (len(s2) + 1)
        best = 0
        for c1 in s1:
            curr = [0] * (len(s2) + 1)
            for j, c2 in enumerate(s2, 1):
                if c1 == c2:
                    curr[j] = prev[j - 1] + 1
                    best    = max(best, curr[j])
            prev = curr
        return best

    def _lcs_ratio(self, s1: str, s2: str, en_len: int) -> float:
        return self._lcs_len(s1, s2) / (en_len + 1)

    @staticmethod
    def _cognate_heuristic(en: str, l1: str) -> float:
        if not en or not l1:
            return 0.0
        score = 0.0
        if en[0] == l1[0]:                                      score += 0.3
        if len(en) >= 3 and len(l1) >= 3 and en[:3] == l1[:3]: score += 0.4
        if len(en) >= 3 and len(l1) >= 3 and en[-3:] == l1[-3:]:score += 0.3
        return score

    # ══════════════════════════════════════════════════════════
    # GROUP E — CLUE & CONTEXT
    # ══════════════════════════════════════════════════════════

    def _clue_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        f = pd.DataFrame(index=df.index)

        # First_Letter_Info: Clue_Search_Space / Clue_Reveal_Ratio 대체
        def _fl_info(x):
            if not pd.notna(x):
                return 0.0
            fc = next((c.lower() for c in str(x) if c not in "_- "), None)
            return self.first_letter_info.get(fc, 0.0) if fc else 0.0

        f["First_Letter_Info"] = df["en_target_clue"].apply(_fl_info)

        f["Context_Word_Count"] = df["L1_context"].apply(
            lambda x: len(str(x).split()) if pd.notna(x) else 0
        )
        f["Context_Char_Count"] = df["L1_context"].apply(
            lambda x: len(str(x)) if pd.notna(x) else 0
        )
        return f

    # ══════════════════════════════════════════════════════════
    # GROUP F — DERIVED INTERACTION TERMS
    # ══════════════════════════════════════════════════════════

    def _derived_features(self, f: pd.DataFrame) -> pd.DataFrame:
        # False Friend: 형태 유사 × 발음 괴리
        f["False_Friend_Score"]    = f["Cognate_Score"] * (1.0 - f["Phonetic_Similarity"])
        # 고빈도 Cognate 함정
        f["Freq_Cognate_Trap"]     = f["Cognate_Score"] * (1.0 - f["Freq_Rank_Norm"])
        # 3-way: Cognate × 빈도 × L1 중의성
        f["Freq_Cognate_Polysemy"] = (
            f["Cognate_Score"] * (1.0 - f["Freq_Rank_Norm"]) * f["L1_Polysemy"]
        )
        # V5 Super Feature Interaction
        f["Spanish_Trap_Severity"] = f["Spanish_Phono_Traps"] * (1.0 - f["Freq_Rank_Norm"])
        
        return f

    # ══════════════════════════════════════════════════════════
    # PUBLIC API
    # ══════════════════════════════════════════════════════════

    def transform(
        self,
        df: pd.DataFrame,
        bert_pred: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        df        : 피처를 추출할 DataFrame
        bert_pred : Stage-1 BERT 예측값 (선택). 있으면 잔차 보정 피처 3개 추가.

        Returns
        -------
        pd.DataFrame : 피처 행렬
        """
        print(f"\n[V4 피처 추출] {len(df)}개 샘플")

        lex = self._lexical_features(df)
        spl = self._spelling_features(df)
        mor = self._morpho_features(df)
        xl  = self._crosslingual_features(df)   # 배치 apply
        ctx = self._clue_context_features(df)

        all_f = pd.concat([lex, spl, mor, xl, ctx], axis=1)
        all_f = self._derived_features(all_f)

        # Stage-1 BERT 잔차 보정 피처 (선택)
        if bert_pred is not None:
            bp = np.asarray(bert_pred)
            all_f["BERT_x_LevDist"]          = bp * all_f["Norm_Lev_Dist"]
            print("  + BERT 잔차 보정 피처 1개 추가")

        print(f"  총 피처: {len(all_f.columns)}개")
        return all_f


# ══════════════════════════════════════════════════════════════
# 실행 예시
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("[ClosedTrackFeatureExtractorV4 — 최종]")
    print("=" * 60)

    df = pd.read_csv("kvl-spanish-extended-v1.00.csv")
    print(f"전체: {len(df)}개")

    train_df = df[df["subset"].isin(["train", "test"])].copy()
    dev_df   = df[df["subset"] == "dev"].copy()
    print(f"Train: {len(train_df)}개  Dev: {len(dev_df)}개")

    extractor = ClosedTrackFeatureExtractorV4(train_df)

    # ── Stage-2 단독
    feats = extractor.transform(df)

    # ── Stage-2 with BERT (예시)
    # bert_preds = np.load("bert_predictions.npy")
    # feats = extractor.transform(df, bert_pred=bert_preds)

    # 저장
    out = pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    out.to_csv("kvl-spanish-features-v4.csv", index=False)
    print("\n[저장] kvl-spanish-features-v4.csv")

    # 피처 목록
    print(f"\n[피처 목록] 총 {len(feats.columns)}개")
    print("-" * 50)
    for i, col in enumerate(feats.columns, 1):
        print(f"{i:3d}. {col}")

    # 신규 피처 통계 확인
    spot_check = [
        "Digraph_Count", "Silent_Letter_Count", "Double_Consonant_Count",
        "Irregular_Vowel_Count", "Vowel_Complexity", "Spelling_Difficulty_Index",
        "JaroWinkler_Similarity", "Systematic_Cognate", "Bigram_Overlap",
        "Morpheme_Count_Est", "First_Letter_Info",
        "False_Friend_Score", "LongContext_NoTarget",
    ]
    print("\n[신규 피처 통계]")
    print("-" * 50)
    for col in spot_check:
        if col in feats.columns:
            s = feats[col]
            print(
                f"{col:35s}  mean={s.mean():6.3f}  std={s.std():5.3f}"
                f"  min={s.min():6.3f}  max={s.max():6.3f}"
            )
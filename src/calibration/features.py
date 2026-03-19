import pandas as pd
import numpy as np
import re
from itertools import groupby
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

levenshtein_lib = None

try:
    import Levenshtein as levenshtein_lib
except ImportError:
    print("pip install python-Levenshtein 실행 필요")

    def levenshtein_distance(s1, s2):
        if len(s1) < len(s2):
            return levenshtein_distance(s2, s1)
        if len(s2) == 0:
            return len(s1)
        prev_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            curr_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = prev_row[j + 1] + 1
                deletions = curr_row[j] + 1
                substitutions = prev_row[j] + (c1 != c2)
                curr_row.append(min(insertions, deletions, substitutions))
            prev_row = curr_row
        return prev_row[-1]



def compute_levenshtein_distance(s1, s2):
    if levenshtein_lib is not None:
        return levenshtein_lib.distance(s1, s2)
    return levenshtein_distance(s1, s2)


def fit_feature_extractor(train_frame):
    return ClosedTrackFeatureExtractorV2(train_frame.copy())


def extract_handcrafted_features(extractor, frame, feature_set):
    feature_set = feature_set.lower()
    if feature_set == "white":
        features = extractor.extract_white_features(frame.copy())
    elif feature_set == "gray":
        features = extractor.extract_gray_features(frame.copy())
    elif feature_set == "all":
        features = extractor.transform(frame.copy())
    else:
        raise ValueError("feature_set must be one of: all, white, gray")

    features = features.replace([np.inf, -np.inf], np.nan)
    return features.add_prefix("fx_")


class ClosedTrackFeatureExtractorV2:
    """
    수정된 Closed Track용 피처 추출기
    - 데이터 특성을 고려한 개선된 피처 계산
    - 버그 수정 및 새로운 피처 추가
    """

    def __init__(self, train_df):
        """
        Args:
            train_df: 훈련 데이터 (피처 통계 계산용)
        """
        self.train_df = train_df.copy()

        print("[초기화] 통계 계산 중...")

        self.word_freq_map = (
            self.train_df["en_target_word"].str.lower().value_counts().to_dict()
        )
        print(f"  - 고유 단어: {len(self.word_freq_map)}개")

        self.all_words = self.train_df["en_target_word"].str.lower().unique().tolist()

        self.global_mean_score = (
            self.train_df["GLMM_score"].mean()
            if "GLMM_score" in self.train_df.columns
            else 0
        )
        self.global_std_score = (
            self.train_df["GLMM_score"].std()
            if "GLMM_score" in self.train_df.columns
            else 1
        )

        if "en_target_pos" in self.train_df.columns and "GLMM_score" in self.train_df.columns:
            self.pos_difficulty_map = (
                self.train_df.groupby("en_target_pos")["GLMM_score"].mean().to_dict()
            )
            self.pos_std_map = (
                self.train_df.groupby("en_target_pos")["GLMM_score"].std().to_dict()
            )
        else:
            self.pos_difficulty_map = {}
            self.pos_std_map = {}

        if "GLMM_score" in self.train_df.columns:
            self.train_df["_word_len"] = self.train_df["en_target_word"].str.len()
            self.len_difficulty_map = (
                self.train_df.groupby("_word_len")["GLMM_score"].mean().to_dict()
            )
        else:
            self.len_difficulty_map = {}

        freq_series = self.train_df["en_target_word"].str.lower().value_counts()
        total_words = len(freq_series)
        self.rank_map = {
            word: (rank + 1) / total_words for rank, word in enumerate(freq_series.index)
        }

        all_text = "".join(self.train_df["en_target_word"].str.lower().tolist())
        self.char_freq_map = {
            char: count / len(all_text)
            for char, count in Counter(all_text).items()
            if char.isalpha()
        }

        self._compute_clue_statistics()
        self._compute_context_statistics()
        self._define_affixes()

        print(f"[초기화 완료] 훈련 데이터 {len(train_df)}개")

    def _define_affixes(self):
        self.suffixes = [
            "tion",
            "sion",
            "ness",
            "ment",
            "able",
            "ible",
            "ful",
            "less",
            "ous",
            "ive",
            "ing",
            "ed",
            "er",
            "est",
            "ly",
            "ism",
            "ity",
            "ence",
            "ance",
            "ship",
            "dom",
            "hood",
            "al",
            "ical",
            "ary",
            "ory",
            "ic",
            "ive",
            "ous",
            "eous",
            "ious",
        ]
        self.prefixes = [
            "un",
            "re",
            "pre",
            "dis",
            "mis",
            "over",
            "under",
            "out",
            "sub",
            "super",
            "anti",
            "auto",
            "bi",
            "co",
            "de",
            "ex",
            "inter",
            "multi",
            "non",
            "semi",
            "trans",
            "ultra",
            "up",
        ]
        self.abstract_suffixes = [
            "ism",
            "ity",
            "ence",
            "ance",
            "ness",
            "ment",
            "ship",
            "dom",
            "hood",
        ]

    def _compute_clue_statistics(self):
        self.clue_stats = {}

        if "en_target_clue" not in self.train_df.columns:
            return

        def get_clue_pattern(row):
            clue = str(row["en_target_clue"]) if pd.notna(row["en_target_clue"]) else ""
            word_len = len(str(row["en_target_word"])) if pd.notna(row["en_target_word"]) else 0
            first_char = clue[0].lower() if clue and clue[0] != "_" else "*"
            revealed = len(clue.replace("_", "").replace(" ", ""))
            return (first_char, word_len, revealed)

        self.train_df["_clue_pattern"] = self.train_df.apply(get_clue_pattern, axis=1)

        if "GLMM_score" in self.train_df.columns:
            pattern_stats = self.train_df.groupby("_clue_pattern")["GLMM_score"].agg(
                ["mean", "std", "count"]
            )
            self.clue_stats = pattern_stats.to_dict("index")

    def _compute_context_statistics(self):
        self.context_word_freq = Counter()

        if "L1_context" in self.train_df.columns:
            for context in self.train_df["L1_context"].dropna():
                words = str(context).lower().split()
                self.context_word_freq.update(words)

        self.cooccurrence = Counter()
        for _, row in self.train_df.iterrows():
            target = str(row.get("en_target_word", "")).lower()
            context = str(row.get("L1_context", "")).lower()
            for word in context.split():
                self.cooccurrence[(target, word)] += 1

    def extract_white_features(self, df):
        feats = pd.DataFrame(index=df.index)

        max_freq = max(self.word_freq_map.values()) if self.word_freq_map else 1
        feats["Internal_Freq"] = df["en_target_word"].str.lower().map(
            lambda x: np.log1p(self.word_freq_map.get(x, 0)) / np.log1p(max_freq)
        )
        feats["Internal_Freq_Raw"] = df["en_target_word"].str.lower().map(
            lambda x: self.word_freq_map.get(x, 0)
        )

        feats["Char_Count"] = df["en_target_word"].apply(
            lambda x: len(str(x)) if pd.notna(x) else 0
        )
        feats["Char_Count_Norm"] = (feats["Char_Count"] - 7) / 3

        def calc_reveal_ratio(row):
            clue = str(row["en_target_clue"]) if pd.notna(row["en_target_clue"]) else ""
            word = str(row["en_target_word"]) if pd.notna(row["en_target_word"]) else ""
            if len(word) == 0:
                return 0.0
            revealed = sum(1 for c in clue if c not in "_- ")
            return revealed / len(word)

        feats["Clue_Reveal_Ratio"] = df.apply(calc_reveal_ratio, axis=1)
        feats["Clue_Hidden_Count"] = df.apply(
            lambda row: str(row["en_target_clue"]).count("_")
            if pd.notna(row["en_target_clue"])
            else 0,
            axis=1,
        )

        def calc_norm_lev(row):
            en = str(row["en_target_word"]).lower() if pd.notna(row["en_target_word"]) else ""
            l1 = str(row["L1_source_word"]).lower() if pd.notna(row["L1_source_word"]) else ""

            if not en or not l1:
                return 1.0

            max_len = max(len(en), len(l1))
            if max_len == 0:
                return 0.0

            try:
                dist = compute_levenshtein_distance(en, l1)
            except Exception:
                dist = compute_levenshtein_distance(en, l1)

            return dist / max_len

        feats["Norm_Lev_Dist"] = df.apply(calc_norm_lev, axis=1)
        feats["Lev_Dist_Raw"] = df.apply(
            lambda row: compute_levenshtein_distance(
                str(row["en_target_word"]).lower() if pd.notna(row["en_target_word"]) else "",
                str(row["L1_source_word"]).lower() if pd.notna(row["L1_source_word"]) else "",
            )
            if pd.notna(row["en_target_word"]) and pd.notna(row["L1_source_word"])
            else 0,
            axis=1,
        )

        def calc_vowel_ratio(word):
            if not isinstance(word, str) or len(word) == 0:
                return 0.5
            word = word.lower()
            vowels = sum(1 for c in word if c in "aeiou")
            consonants = sum(1 for c in word if c in "bcdfghjklmnpqrstvwxyz")
            total = vowels + consonants
            if total == 0:
                return 0.5
            return vowels / total

        feats["Vowel_Ratio"] = df["en_target_word"].apply(calc_vowel_ratio)
        feats["Consonant_Ratio"] = 1 - feats["Vowel_Ratio"]

        feats["Context_Word_Count"] = df["L1_context"].apply(
            lambda x: len(str(x).split()) if pd.notna(x) else 0
        )
        feats["Context_Char_Count"] = df["L1_context"].apply(
            lambda x: len(str(x)) if pd.notna(x) else 0
        )

        def count_suffixes(word):
            if not isinstance(word, str):
                return 0
            word = word.lower()
            return sum(1 for suf in self.suffixes if word.endswith(suf))

        feats["Suffix_Count"] = df["en_target_word"].apply(count_suffixes)
        feats["Has_Suffix"] = (feats["Suffix_Count"] > 0).astype(int)

        def count_prefixes(word):
            if not isinstance(word, str):
                return 0
            word = word.lower()
            return sum(1 for pre in self.prefixes if word.startswith(pre))

        feats["Prefix_Count"] = df["en_target_word"].apply(count_prefixes)
        feats["Has_Prefix"] = (feats["Prefix_Count"] > 0).astype(int)

        if "en_target_pos" in df.columns:
            feats["POS_Difficulty_Avg"] = df["en_target_pos"].map(
                self.pos_difficulty_map
            ).fillna(self.global_mean_score)
            feats["POS_Difficulty_Std"] = df["en_target_pos"].map(
                self.pos_std_map
            ).fillna(self.global_std_score)
        else:
            feats["POS_Difficulty_Avg"] = self.global_mean_score
            feats["POS_Difficulty_Std"] = self.global_std_score

        feats["Len_Difficulty_Avg"] = df["en_target_word"].apply(
            lambda x: self.len_difficulty_map.get(
                len(str(x)) if pd.notna(x) else 0, self.global_mean_score
            )
        )

        def calc_search_space(row):
            clue = str(row["en_target_clue"]) if pd.notna(row["en_target_clue"]) else ""
            word = str(row["en_target_word"]) if pd.notna(row["en_target_word"]) else ""

            if not clue or not word:
                return len(self.all_words)

            word_len = len(word)
            first_char = None
            for c in clue:
                if c not in "_- ":
                    first_char = c.lower()
                    break

            count = 0
            for word_item in self.all_words:
                if len(word_item) != word_len:
                    continue
                if first_char and not word_item.startswith(first_char):
                    continue
                count += 1

            return count

        feats["Clue_Search_Space"] = df.apply(calc_search_space, axis=1)
        feats["Clue_Search_Space_Log"] = np.log1p(feats["Clue_Search_Space"])

        feats["Is_Proper_Noun"] = df["en_target_word"].apply(
            lambda x: 1 if isinstance(x, str) and x[0].isupper() else 0
        )

        def calc_punct_density(context):
            if not isinstance(context, str) or len(context) == 0:
                return 0.0
            punct = len(re.findall(r"[.,;:!?¿¡()\"'\-]", context))
            return punct / len(context)

        feats["Punctuation_Density"] = df["L1_context"].apply(calc_punct_density)

        def calc_mean_word_len(context):
            if not isinstance(context, str):
                return 0.0
            words = [word for word in context.split() if word]
            if not words:
                return 0.0
            return np.mean([len(word) for word in words])

        feats["Mean_Word_Len_Context"] = df["L1_context"].apply(calc_mean_word_len)

        pos_map = {
            "NOUN": 1,
            "VERB": 2,
            "ADJ": 3,
            "ADV": 4,
            "PROPN": 5,
            "NUM": 6,
            "X": 7,
            "INTJ": 8,
            "adjective": 3,
            "noun": 1,
            "verb": 2,
            "adverb": 4,
        }
        if "en_target_pos" in df.columns:
            feats["POS_Encoded"] = df["en_target_pos"].map(pos_map).fillna(0).astype(int)
        else:
            feats["POS_Encoded"] = 0

        def max_repeat(word):
            if not isinstance(word, str) or not word:
                return 1
            return max(len(list(group)) for _, group in groupby(word.lower()))

        feats["Repeated_Char_Max"] = df["en_target_word"].apply(max_repeat)
        feats["Has_Double_Letter"] = df["en_target_word"].apply(
            lambda x: 1 if isinstance(x, str) and re.search(r"(.)\1", x.lower()) else 0
        )

        feats["Is_Compound"] = df["en_target_word"].apply(
            lambda x: 1 if isinstance(x, str) and ("-" in x or " " in x) else 0
        )

        feats["L1_Char_Count"] = df["L1_source_word"].apply(
            lambda x: len(str(x)) if pd.notna(x) else 0
        )
        feats["Char_Count_Diff"] = feats["Char_Count"] - feats["L1_Char_Count"]
        feats["Char_Count_Ratio"] = feats["Char_Count"] / (feats["L1_Char_Count"] + 1)

        feats["Is_Question"] = df["L1_context"].apply(
            lambda x: 1 if isinstance(x, str) and ("?" in x or "¿" in x) else 0
        )
        feats["Is_Exclamation"] = df["L1_context"].apply(
            lambda x: 1 if isinstance(x, str) and ("!" in x or "¡" in x) else 0
        )

        def max_consonant_cluster(word):
            if not isinstance(word, str) or not word:
                return 0
            clusters = re.findall(r"[bcdfghjklmnpqrstvwxyz]+", word.lower())
            return max(len(cluster) for cluster in clusters) if clusters else 0

        feats["Consonant_Cluster_Max"] = df["en_target_word"].apply(
            max_consonant_cluster
        )

        def target_in_context(row):
            target = str(row["en_target_word"]).lower() if pd.notna(row["en_target_word"]) else ""
            context = str(row["L1_context"]).lower() if pd.notna(row["L1_context"]) else ""
            return 1 if target and target in context else 0

        feats["Target_In_Context"] = df.apply(target_in_context, axis=1)

        return feats

    def extract_gray_features(self, df):
        feats = pd.DataFrame(index=df.index)

        def count_syllables(word):
            if not isinstance(word, str) or not word:
                return 1
            word = word.lower()
            vowels = re.findall(r"[aeiouy]+", word)
            count = len(vowels)
            if word.endswith("e") and count > 1:
                count -= 1
            return max(1, count)

        feats["Syllable_Count"] = df["en_target_word"].apply(count_syllables)

        polysemy_map = self.train_df.groupby(
            self.train_df["en_target_word"].str.lower()
        )["L1_source_word"].nunique().to_dict()
        feats["Internal_Polysemy"] = (
            df["en_target_word"].str.lower().map(polysemy_map).fillna(1)
        )

        reverse_polysemy = self.train_df.groupby(
            self.train_df["L1_source_word"].str.lower()
        )["en_target_word"].nunique().to_dict()
        feats["L1_Polysemy"] = (
            df["L1_source_word"].str.lower().map(reverse_polysemy).fillna(1)
        )

        feats["Freq_Rank_Norm"] = (
            df["en_target_word"].str.lower().map(self.rank_map).fillna(1.0)
        )

        def soundex(word):
            if not isinstance(word, str) or not word:
                return "0000"

            word = word.upper()
            codes = {
                "B": "1",
                "F": "1",
                "P": "1",
                "V": "1",
                "C": "2",
                "G": "2",
                "J": "2",
                "K": "2",
                "Q": "2",
                "S": "2",
                "X": "2",
                "Z": "2",
                "D": "3",
                "T": "3",
                "L": "4",
                "M": "5",
                "N": "5",
                "R": "6",
            }

            first = word[0]
            coded = first
            prev = codes.get(first, "0")

            for char in word[1:]:
                code = codes.get(char, "0")
                if code != "0" and code != prev:
                    coded += code
                prev = code if code != "0" else prev

            return (coded + "0000")[:4]

        def phonetic_similarity(en_word, l1_word):
            if not en_word or not l1_word:
                return 0.0

            en_code = soundex(en_word)
            l1_code = soundex(l1_word)
            same = sum(1 for left, right in zip(en_code, l1_code) if left == right)
            return same / 4

        feats["Phonetic_Similarity"] = df.apply(
            lambda row: phonetic_similarity(
                str(row["en_target_word"]) if pd.notna(row["en_target_word"]) else "",
                str(row["L1_source_word"]) if pd.notna(row["L1_source_word"]) else "",
            ),
            axis=1,
        )

        def morph_complexity(word):
            if not isinstance(word, str):
                return 0
            word = word.lower()
            score = 0
            for prefix in self.prefixes:
                if word.startswith(prefix) and len(word) > len(prefix) + 2:
                    score += 1
                    break
            for suffix in self.suffixes:
                if word.endswith(suffix) and len(word) > len(suffix) + 2:
                    score += 1
                    break
            return score

        feats["Morph_Complexity"] = df["en_target_word"].apply(morph_complexity)

        def calc_ttr(context):
            if not isinstance(context, str) or not context:
                return 0.0
            words = context.lower().split()
            if not words:
                return 0.0
            return len(set(words)) / len(words)

        feats["Context_TTR"] = df["L1_context"].apply(calc_ttr)

        def lcs_length(s1, s2):
            if not s1 or not s2:
                return 0
            s1, s2 = s1.lower(), s2.lower()
            m, n = len(s1), len(s2)
            prev = [0] * (n + 1)
            max_len = 0
            for i in range(1, m + 1):
                curr = [0] * (n + 1)
                for j in range(1, n + 1):
                    if s1[i - 1] == s2[j - 1]:
                        curr[j] = prev[j - 1] + 1
                        max_len = max(max_len, curr[j])
                prev = curr
            return max_len

        feats["LCS_Length"] = df.apply(
            lambda row: lcs_length(
                str(row["en_target_word"]) if pd.notna(row["en_target_word"]) else "",
                str(row["L1_source_word"]) if pd.notna(row["L1_source_word"]) else "",
            ),
            axis=1,
        )
        feats["LCS_Ratio"] = feats["LCS_Length"] / (df["en_target_word"].str.len() + 1)

        feats["Is_Abstract"] = df["en_target_word"].apply(
            lambda x: 1
            if isinstance(x, str)
            and any(x.lower().endswith(suffix) for suffix in self.abstract_suffixes)
            else 0
        )

        def get_clue_stats(row):
            clue = str(row["en_target_clue"]) if pd.notna(row["en_target_clue"]) else ""
            word = str(row["en_target_word"]) if pd.notna(row["en_target_word"]) else ""

            first_char = "*"
            for char in clue:
                if char not in "_- ":
                    first_char = char.lower()
                    break

            revealed = len([char for char in clue if char not in "_- "])
            pattern = (first_char, len(word), revealed)

            if pattern in self.clue_stats:
                return self.clue_stats[pattern].get("std", 0.0)
            return 0.0

        feats["Clue_Pattern_Std"] = df.apply(get_clue_stats, axis=1)

        feats["Context_Stopword_Ratio"] = df["L1_context"].apply(
            lambda x: sum(1 for word in str(x).split() if len(word) <= 3)
            / max(len(str(x).split()), 1)
            if pd.notna(x)
            else 0.0
        )

        def cooccur_score(row):
            target = str(row["en_target_word"]).lower() if pd.notna(row["en_target_word"]) else ""
            context = str(row["L1_context"]).lower() if pd.notna(row["L1_context"]) else ""

            if not target or not context:
                return 0

            score = sum(self.cooccurrence.get((target, word), 0) for word in context.split())
            return score

        feats["Cooccurrence_Score"] = df.apply(cooccur_score, axis=1)
        feats["Cooccurrence_Score_Log"] = np.log1p(feats["Cooccurrence_Score"])

        def letter_rarity(word):
            if not isinstance(word, str) or not word:
                return 0.0
            word = word.lower()
            rare_chars = set("qxzjk")
            rare_count = sum(1 for char in word if char in rare_chars)
            return rare_count / len(word)

        feats["Letter_Rarity"] = df["en_target_word"].apply(letter_rarity)

        unusual_endings = set("qjzxv")
        feats["Unusual_Ending"] = df["en_target_word"].apply(
            lambda x: 1 if isinstance(x, str) and x[-1].lower() in unusual_endings else 0
        )

        def cognate_score(row):
            en = str(row["en_target_word"]).lower() if pd.notna(row["en_target_word"]) else ""
            l1 = str(row["L1_source_word"]).lower() if pd.notna(row["L1_source_word"]) else ""

            if not en or not l1:
                return 0.0

            score = 0
            if en[0] == l1[0]:
                score += 0.3
            if len(en) >= 3 and len(l1) >= 3 and en[:3] == l1[:3]:
                score += 0.4
            if len(en) >= 3 and len(l1) >= 3 and en[-3:] == l1[-3:]:
                score += 0.3

            return score

        feats["Cognate_Score"] = df.apply(cognate_score, axis=1)

        positive = {
            "bueno",
            "bien",
            "excelente",
            "feliz",
            "amor",
            "alegría",
            "bonito",
            "hermoso",
            "perfecto",
            "genial",
            "maravilloso",
            "importante",
            "mejor",
            "grande",
            "nuevo",
        }
        negative = {
            "malo",
            "mal",
            "terrible",
            "triste",
            "odio",
            "dolor",
            "feo",
            "horrible",
            "peor",
            "miedo",
            "problema",
            "difícil",
            "tarde",
            "enfermo",
            "pequeño",
        }

        def sentiment_score(context):
            if not isinstance(context, str):
                return 0
            words = set(context.lower().split())
            pos = len(words & positive)
            neg = len(words & negative)
            return pos - neg

        feats["Context_Sentiment"] = df["L1_context"].apply(sentiment_score)

        def vowel_complexity(word):
            if not isinstance(word, str):
                return 0
            diphthongs = re.findall(r"[aeiou]{2,}", word.lower())
            return len(diphthongs)

        feats["Vowel_Complexity"] = df["en_target_word"].apply(vowel_complexity)

        feats["Length_Diff_Abs"] = df.apply(
            lambda row: abs(
                len(str(row["en_target_word"])) if pd.notna(row["en_target_word"]) else 0
                - (len(str(row["L1_source_word"])) if pd.notna(row["L1_source_word"]) else 0)
            ),
            axis=1,
        )

        if "en_target_pos" in df.columns:
            pos_freq = self.train_df["en_target_pos"].value_counts(normalize=True).to_dict()
            feats["POS_Frequency"] = df["en_target_pos"].map(pos_freq).fillna(0.0)
        else:
            feats["POS_Frequency"] = 0.0

        def get_cv_pattern(word):
            if not isinstance(word, str):
                return ""
            pattern = ""
            for char in word.lower():
                if char in "aeiou":
                    pattern += "V"
                elif char.isalpha():
                    pattern += "C"
            return pattern

        def cv_complexity(word):
            pattern = get_cv_pattern(word)
            if not pattern:
                return 0
            consonant_runs = re.findall(r"C+", pattern)
            return max(len(run) for run in consonant_runs) if consonant_runs else 0

        feats["CV_Complexity"] = df["en_target_word"].apply(cv_complexity)

        irregular_verbs = {
            "went",
            "came",
            "saw",
            "got",
            "made",
            "took",
            "gave",
            "found",
            "said",
            "told",
            "thought",
            "brought",
            "bought",
            "caught",
            "taught",
            "felt",
            "left",
            "held",
            "kept",
            "slept",
            "met",
            "sent",
            "spent",
            "built",
            "lost",
            "sat",
            "stood",
            "understood",
            "read",
            "heard",
            "knew",
            "grew",
            "threw",
            "drew",
            "flew",
            "wore",
            "broke",
            "spoke",
            "chose",
            "drove",
            "rode",
            "rose",
            "wrote",
            "ate",
            "fell",
            "began",
            "ran",
            "swam",
            "sang",
            "rang",
            "drank",
            "sank",
        }
        feats["Is_Irregular"] = df["en_target_word"].apply(
            lambda x: 1 if isinstance(x, str) and x.lower() in irregular_verbs else 0
        )

        feats["False_Friend_Score"] = feats["Cognate_Score"] * (
            1.0 - feats["Phonetic_Similarity"]
        )
        feats["Freq_Cognate_Trap"] = feats["Cognate_Score"] * (
            1.0 - feats["Freq_Rank_Norm"]
        )

        return feats

    def transform(self, df):
        print(f"\n[피처 추출] {len(df)}개 샘플")

        white_feats = self.extract_white_features(df)
        print(f"  - White 피처: {len(white_feats.columns)}개")

        gray_feats = self.extract_gray_features(df)
        print(f"  - Gray 피처: {len(gray_feats.columns)}개")

        all_feats = pd.concat([white_feats, gray_feats], axis=1)

        if {"False_Friend_Score", "L1_Polysemy"}.issubset(all_feats.columns):
            all_feats["Polysemy_FalseFriend_Trap"] = (
                all_feats["False_Friend_Score"] * all_feats["L1_Polysemy"]
            )

        if {"Freq_Rank_Norm", "Len_Difficulty_Avg"}.issubset(all_feats.columns):
            len_diff_z = (all_feats["Len_Difficulty_Avg"] - self.global_mean_score) / (
                self.global_std_score + 1e-8
            )
            all_feats["Freq_Length_Difficulty_Gap"] = (
                1.0 - all_feats["Freq_Rank_Norm"]
            ) - len_diff_z

        if {"Target_In_Context", "Context_Word_Count"}.issubset(all_feats.columns):
            all_feats["Context_Exposure_Gap"] = all_feats["Target_In_Context"] / (
                1.0 + all_feats["Context_Word_Count"]
            )
            all_feats["LongContext_NoTarget"] = (
                (1.0 - all_feats["Target_In_Context"])
                * np.log1p(all_feats["Context_Word_Count"])
            )

        if {"Cognate_Score", "Freq_Rank_Norm", "L1_Polysemy"}.issubset(all_feats.columns):
            all_feats["Freq_Cognate_Polysemy"] = (
                all_feats["Cognate_Score"]
                * (1.0 - all_feats["Freq_Rank_Norm"])
                * all_feats["L1_Polysemy"]
            )

        if {"Clue_Reveal_Ratio", "Char_Count"}.issubset(all_feats.columns):
            all_feats["Clue_Length_Tension"] = all_feats["Clue_Reveal_Ratio"] / (
                1.0 + all_feats["Char_Count"]
            )

        print(f"  - 총 피처: {len(all_feats.columns)}개")

        return all_feats


def main():
    print("=" * 60)
    print("[피처 추출 V2 - 버그 수정 버전]")
    print("=" * 60)

    df = pd.read_csv("kvl-spanish-extended-v1.00.csv")
    print(f"전체 데이터: {len(df)}개")

    train_df = df[df["subset"].isin(["train", "test"])].copy()
    dev_df = df[df["subset"] == "dev"].copy()
    print(f"Train: {len(train_df)}개, Dev: {len(dev_df)}개")

    extractor = ClosedTrackFeatureExtractorV2(train_df)
    all_features = extractor.transform(df)

    print("\n[피처 통계 요약]")
    print("-" * 50)

    check_features = [
        "Internal_Freq",
        "Internal_Freq_Raw",
        "POS_Difficulty_Avg",
        "Len_Difficulty_Avg",
        "Internal_Polysemy",
        "L1_Polysemy",
        "Clue_Pattern_Std",
        "Cognate_Score",
    ]

    for feature_name in check_features:
        if feature_name in all_features.columns:
            print(f"\n{feature_name}:")
            print(
                f"  min={all_features[feature_name].min():.4f}, max={all_features[feature_name].max():.4f}"
            )
            print(
                f"  mean={all_features[feature_name].mean():.4f}, std={all_features[feature_name].std():.4f}"
            )
            print(f"  unique values: {all_features[feature_name].nunique()}")

    df_reset = df.reset_index(drop=True)
    features_reset = all_features.reset_index(drop=True)
    df_with_features = pd.concat([df_reset, features_reset], axis=1)

    output_path = "kvl-spanish-features-v2.csv"
    df_with_features.to_csv(output_path, index=False)
    print(f"\n[저장 완료] {output_path}")

    print("\n[생성된 피처 목록]")
    print("-" * 50)
    for index, column_name in enumerate(all_features.columns, 1):
        print(f"{index:3d}. {column_name}")

    print(f"\n총 {len(all_features.columns)}개 피처 생성 완료!")


if __name__ == "__main__":
    main()

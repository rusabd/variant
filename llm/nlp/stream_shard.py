"""Single-Topic `pos=0` Record-Aligned Curriculum Shard Streamer for Variant 3.67M Llama.

Emits `0x1e`-delimited records (`>= 1,280` chars each -> exact `257`-token `pos=0` windows in
`llm/tokenize_shard.var`) where EVERY 257-token window starts at `pos=0` (`# Title\n\n...`)
and contains ONLY text about that single concept — eliminating 100% of cross-document causal
attention contamination and `pos=0` RoPE distribution shift!
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import multiprocessing as mp_proc
import os
import random
import re
import time
from typing import Any, Dict, List, Tuple

from lemminflect import getInflection
from nltk.corpus import wordnet as wn
import spacy

from rearrange_prose import deterministic_seed, rearrange_paragraph
from synth_dialogues import (
    ConceptRecord,
    synth_3yo_dialogue,
    synth_7yo_dialogue,
    synth_10yo_dialogue,
)

RECORD_SEP = "\x1e"
MIN_RECORD_CHARS = 1280

ROUND_SCHEDULE: Dict[int, Tuple[float, float, float]] = {
    # (w_dialogue_same_topic, w_rearr_prose, w_clean_prose)
    1: (0.85, 0.08, 0.07),
    2: (0.65, 0.20, 0.15),
    3: (0.25, 0.40, 0.35),
    4: (0.15, 0.45, 0.40),
}
DEFAULT_LATE_WEIGHTS = (0.10, 0.50, 0.40)

CORE_ANCHOR_TITLES = {
    "water", "solar system", "computer", "tree", "trees", "electricity",
    "dog", "dogs", "april", "music", "earth", "sun", "moon", "planet",
    "star", "light", "sound", "air", "fire", "ice", "rain", "snow", "wind",
    "cloud", "ocean", "sea", "river", "lake", "mountain", "forest", "desert",
    "plant", "animal", "bird", "fish", "insect", "mammal", "cat", "horse",
    "human", "brain", "heart", "blood", "eye", "hand", "food", "fruit",
    "bread", "milk", "rice", "wheat", "salt", "sugar", "wood", "paper",
    "glass", "plastic", "metal", "iron", "gold", "copper", "silver",
    "carbon", "oxygen", "hydrogen", "nitrogen", "atom", "molecule",
    "energy", "heat", "temperature", "force", "gravity", "magnet",
    "motion", "speed", "time", "year", "month", "week", "day", "hour",
    "spring", "summer", "autumn", "winter", "january", "february", "march",
    "may", "june", "july", "august", "september", "october", "november",
    "december", "science", "physics", "chemistry", "biology", "astronomy",
    "geology", "mathematics", "number", "geometry", "history", "geography",
    "language", "word", "book", "writing", "alphabet", "art", "painting",
    "dance", "song", "instrument", "guitar", "piano", "drum",
    "city", "town", "country", "house", "building", "bridge", "road",
    "school", "hospital", "farm", "garden", "medicine", "vaccine", "disease",
    "bacteria", "virus", "cell", "leaf", "flower", "seed", "root", "soil",
    "rock", "volcano", "earthquake", "weather", "storm", "lightning",
    "internet", "software", "program", "data", "network", "robot",
    "machine", "engine", "battery", "circuit", "lamp", "clock", "compass",
    "wheel", "train", "airplane", "ship", "boat", "car", "bicycle",
    "telephone", "radio", "television", "camera", "telescope", "microscope",
}

LATIN_TAXON_SUFFIXES = (
    "idae", "inae", "ales", "aceae", "oidea", "iformes", "optera",
    "ptera", "morpha", "phyta", "mycota", "opsida",
)

TITLE_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "had", "her", "was", "one", "our", "out", "who", "get", "has", "him",
    "his", "how", "its", "let", "may", "new", "now", "old", "see", "two",
    "way", "did", "put", "say", "she", "too", "use", "from", "with", "into",
    "onto", "over", "under", "when", "where", "what", "that", "this", "these",
    "those", "only", "last", "made", "part", "most", "some", "many", "more",
    "other", "such", "than", "then", "them", "they", "were", "will", "your",
    "about", "after", "before", "between", "through", "during", "without",
}

POP_CULTURE_MARKERS = (
    " is a song ", " is an album ", " is a single ", " is a movie ",
    " is a film ", " is a video game ", " is a television ", " is an american television",
    " is a british television", " is a sitcom", " is a band ", " is a rock band",
    " is a manga ", " is an anime ", " is a novel by ", " is a episode ",
)

WORD_RE = re.compile(r"[a-z]{3,}")
_W_NLP = None


def _init_rearr_worker() -> None:
    global _W_NLP
    _W_NLP = spacy.load("en_core_web_sm")


def _pad_same_topic_record(header_title: str, base_title: str, paras: List[str], seed: int, do_rearr: bool) -> str:
    """Build a `>= MIN_RECORD_CHARS` single-topic record starting with `# <header_title>\n\n`."""
    if do_rearr:
        first_paras = [
            rearrange_paragraph(_W_NLP, p, title=base_title, seed=deterministic_seed(f"{header_title}:0:{i}", seed), validate=True)
            for i, p in enumerate(paras)
        ]
    else:
        first_paras = list(paras)

    rec_str = f"# {header_title}\n\n" + "\n\n".join(first_paras)
    rep = 1
    while len(rec_str) < MIN_RECORD_CHARS:
        alt_paras = [
            rearrange_paragraph(_W_NLP, p, title=base_title, seed=deterministic_seed(f"{header_title}:{rep}:{i}", seed + rep * 31), validate=True)
            for i, p in enumerate(paras)
        ]
        rec_str += f"\n---\n# {header_title}\n\n" + "\n\n".join(alt_paras)
        rep += 1
    return rec_str


def _prose_record_job(job: Tuple[str, str, List[str], int, bool]) -> str:
    header_title, base_title, paras, seed, do_rearr = job
    return _pad_same_topic_record(header_title, base_title, paras, seed, do_rearr)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_latin_taxon_or_obscure(title: str, p0: str) -> bool:
    t_low = title.lower().strip()
    if any(t_low.endswith(suf) for suf in LATIN_TAXON_SUFFIXES):
        return True
    if any(ch in title for ch in ("!", "?", '"', "'", "/", ":", ";")):
        return True
    if any(ch.isdigit() for ch in title):
        return True
    p0_low = p0[:180].lower()
    if any(k in p0_low for k in (
        " is a genus of ", " are a genus of ", " is a family of ",
        " is an order of ", " is a species of moth", " is a species of beetle",
        " is a species of gastropod",
    )):
        return True
    if any(k in p0_low for k in POP_CULTURE_MARKERS):
        return True
    return False


def maybe_plural_header(title: str, lead_para: str, rng: random.Random) -> str:
    if " " in title or not title.isalpha() or title.endswith("s"):
        return title
    t_low = title.lower()
    l_low = lead_para.lstrip().lower()
    is_countable = (
        l_low.startswith(f"a {t_low} ")
        or l_low.startswith(f"an {t_low} ")
        or l_low.startswith(f"{t_low}s are ")
        or l_low.startswith(f"the {t_low} is a ")
    )
    if not is_countable or rng.random() >= 0.40:
        return title
    forms = getInflection(t_low, tag="NNS")
    if not forms or forms[0] == t_low:
        return title
    pl = forms[0]
    return pl[0].upper() + pl[1:]


def slice_article_window(paragraphs: List[str], rng: random.Random, step: int) -> List[str]:
    """Keep the coherent lead + introductory paragraphs `[0..5]` in natural discourse order!"""
    out: List[str] = []
    cur_len = 0
    for p in paragraphs[:6]:
        out.append(p)
        cur_len += len(p)
        if cur_len >= 1450 and len(out) >= 3:
            break
    return out


def build_familiarity_ranks(
    articles: List[Dict[str, Any]],
    concepts: List[ConceptRecord],
) -> Tuple[List[Dict[str, Any]], List[ConceptRecord]]:
    filtered_articles = [
        a for a in articles
        if not is_latin_taxon_or_obscure(a["title"], a["paragraphs"][0])
    ]
    word_counts: Counter[str] = Counter()
    for art in filtered_articles[:25000]:
        for w in WORD_RE.findall(art["paragraphs"][0].lower()):
            word_counts[w] += 1

    def title_familiarity(title: str, n_paras: int) -> float:
        t_low = title.lower().strip()
        if t_low in CORE_ANCHOR_TITLES:
            return 600.0 + min(n_paras, 10) * 6.0
        raw_words = re.findall(r"[a-z]+", t_low)
        if not raw_words or raw_words[0] in {"the", "and", "on", "in", "of", "if", "we", "up"}:
            return -50.0
        content_words = [w for w in raw_words if len(w) >= 3 and w not in TITLE_STOPWORDS]
        if not content_words or len(raw_words) > 3:
            return -30.0
        wn_key = t_low.replace(" ", "_")
        in_wn = bool(wn.synsets(wn_key, pos=wn.NOUN)) or (
            t_low.endswith("s") and len(t_low) > 3 and bool(wn.synsets(wn_key[:-1], pos=wn.NOUN))
        )
        if not in_wn:
            return -10.0
        min_f = min(word_counts.get(w, 0) for w in content_words)
        avg_f = sum(word_counts.get(w, 0) for w in content_words) / len(content_words)
        freq_score = math.log1p(min_f) * 14.0 + math.log1p(avg_f) * 5.0
        para_boost = min(n_paras, 8) * 7.0
        obscure_pen = 0.0
        if t_low.endswith(("ism", "osis", "itis", "ectomy", "pathy", "phobia")) and word_counts.get(t_low, 0) < 25:
            obscure_pen = 140.0
        return 80.0 + freq_score + para_boost - obscure_pen

    ranked_articles = sorted(
        filtered_articles,
        key=lambda a: -title_familiarity(a["title"], len(a["paragraphs"])),
    )
    filtered_concepts = [
        c for c in concepts
        if not any(c.title.lower().endswith(suf) for suf in LATIN_TAXON_SUFFIXES)
        and title_familiarity(c.title, 2) >= 60.0
    ]
    ranked_concepts = sorted(
        filtered_concepts,
        key=lambda c: -title_familiarity(c.title, 2 + len(c.detail_facts) // 2),
    )
    if len(ranked_concepts) < 300:
        ranked_concepts = concepts[:400]
    return ranked_articles, ranked_concepts


def build_shard(round_idx: int, out_path: str, n_records: int, workers: int) -> None:
    t0 = time.time()
    data_dir = os.path.join("llm", "data")
    raw_articles = load_jsonl(os.path.join(data_dir, "clean_articles.jsonl"))
    concept_dicts = load_jsonl(os.path.join(data_dir, "concepts.jsonl"))
    raw_concepts = [ConceptRecord(**cd) for cd in concept_dicts]

    articles, concepts = build_familiarity_ranks(raw_articles, raw_concepts)

    w_dlg, w_rearr, w_clean = ROUND_SCHEDULE.get(round_idx, DEFAULT_LATE_WEIGHTS)
    rng = random.Random(10000 + round_idx * 7919)

    n_dlg = int(n_records * w_dlg)
    n_rearr = int(n_records * w_rearr)
    n_clean = n_records - n_dlg - n_rearr

    records: List[str] = []

    # 1. Single-topic developmental dialogue -> `# Title` bridge records (3yo + 7yo + 10yo on SAME concept!)
    pool_core = concepts[: min(300, len(concepts))]
    for idx in range(n_dlg):
        rec = pool_core[(round_idx * 131 + idx) % len(pool_core)]
        r3 = random.Random(deterministic_seed(f"d3:{rec.title}:{idx}", round_idx))
        r7 = random.Random(deterministic_seed(f"d7:{rec.title}:{idx}", round_idx))
        r10 = random.Random(deterministic_seed(f"d10:{rec.title}:{idx}", round_idx))
        d3 = synth_3yo_dialogue(rec, r3)
        d7 = synth_7yo_dialogue(rec, r7)
        d10 = synth_10yo_dialogue(rec, r10)
        hdr = maybe_plural_header(rec.title, rec.lead_sentence, r10)
        if hdr != rec.title:
            d10 = d10.replace(f"\n# {rec.title}\n", f"\n# {hdr}\n", 1)
        # Combine on the SAME concept so 0% cross-topic bleed ever occurs!
        combined = f"{d10}\n---\n{d7}\n---\n{d3}"
        while len(combined) < MIN_RECORD_CHARS:
            combined += f"\n---\n# {hdr}\n\n{rec.summary_paragraph}"
        records.append(combined)

    # 2. Sample single-topic `pos=0` `# Title\n\n...` jobs (coherent intro paragraphs + broader ~1800-article mix)
    n_art = len(articles)
    tier_anchor = articles[: min(160, n_art)]                # 160 core anchor topics (45% of prose)
    tier_core = articles[min(160, n_art) : min(600, n_art)] or tier_anchor   # 440 school concepts (30%)
    tier_broad = articles[min(600, n_art) : min(2500, n_art)] or tier_core   # 1,900 general articles (25%)

    jobs: List[Tuple[str, str, List[str], int, bool]] = []
    total_prose = n_rearr + n_clean
    for j in range(total_prose):
        u = rng.random()
        if u < 0.45:
            art = tier_anchor[(round_idx * 89 + j) % len(tier_anchor)]
        elif u < 0.75:
            art = tier_core[(round_idx * 127 + j) % len(tier_core)]
        else:
            art = tier_broad[rng.randrange(len(tier_broad))]

        paras = slice_article_window(art["paragraphs"], rng, round_idx * 19 + j)
        hdr = maybe_plural_header(art["title"], paras[0], rng)
        do_rearr = j < n_rearr
        jobs.append((hdr, art["title"], paras, round_idx * 10000 + j, do_rearr))

    if jobs:
        n_proc = max(1, min(workers, len(jobs)))
        with mp_proc.Pool(processes=n_proc, initializer=_init_rearr_worker) as pool:
            for res in pool.imap(_prose_record_job, jobs, chunksize=24):
                records.append(res)

    rng.shuffle(records)

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(RECORD_SEP.join(records) + RECORD_SEP)
    os.replace(tmp_path, out_path)

    sz_mb = os.path.getsize(out_path) / 1e6
    print(
        f"[shard r={round_idx}] wrote {len(records)} pos=0 single-topic records -> {out_path} "
        f"({sz_mb:.2f} MB in {time.time() - t0:.1f}s) | dlg={n_dlg} rearr={n_rearr} clean={n_clean}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out", type=str, default="llm/data/stream_shard.txt")
    ap.add_argument("--n-records", type=int, default=9000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    build_shard(args.round, args.out, args.n_records, args.workers)


if __name__ == "__main__":
    main()

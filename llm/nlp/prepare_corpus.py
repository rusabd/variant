"""Parallel Simple English Wikipedia Prose Cleaner & spaCy + WordNet Concept Graph Builder.

Reads `llm/data/wiki_clean.txt`, removes MediaWiki list/reference/URL/empty-paren/stub noise,
ranks articles by WordNet & encyclopedic concept centrality, extracts structured `ConceptRecord`s
across 12 parallel worker processes, and writes:
  - `llm/data/clean_articles.jsonl` : clean `# Title` multi-sentence encyclopedic prose articles
  - `llm/data/concepts.jsonl`       : verified spaCy + WordNet `ConceptRecord`s for dialogue synthesis
  - `llm/data/val_clean.txt`        : held-out clean `# Title` encyclopedic prose validation split
  - `llm/data/bpe_sample.txt`       : 8.8 MiB balanced corpus (50% clean prose + 50% 3/7/10yo dialogues)
"""

from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp_proc
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import spacy
from nltk.corpus import wordnet as wn

from synth_dialogues import (
    ConceptRecord,
    extract_concept_record,
    synth_3yo_dialogue,
    synth_7yo_dialogue,
    synth_10yo_dialogue,
)

TERMINAL_SECTIONS = (
    "references", "other websites", "related pages", "further reading",
    "notes", "sources", "external links", "see also", "websites",
    "bibliography", "discography", "filmography", "track listing",
    "cast", "awards", "honours", "honors", "events", "births", "deaths",
    "gallery", "footnotes", "citations",
)

BAD_TITLE_PREFIXES = (
    "list of ", "lists of ", "category:", "template:", "wikipedia:",
    "mediawiki:", "timeline of ", "index of ", "deaths in ", "births in ",
    "disambiguation", "module:", "portal:", "help:",
)

STUB_PATTERNS = (
    "is a commune ", "is a municipality ", "is a civil parish",
    "is a village in ", "is a hamlet in ", "is an unincorporated community",
    "is a census-designated place", "is a town and commune",
    "footballer", "soccer player", "baseball player", "basketball player",
    "ice hockey player", "cricketer", "rugby", "tennis player",
    "is an asteroid", "is a main-belt asteroid", "is a minor planet",
    "is a constituency", "is a district of ", "is a canton of ",
    "is a railway station", "is a train station", "is a metro station",
    "is a subway station", "is an album by ", "is a song by ", "is a single by ",
)

PRIORITY_TITLES = {
    "water", "solar system", "computer", "tree", "trees", "electricity",
    "dog", "dogs", "april", "music", "earth", "sun", "moon", "planet",
    "star", "light", "sound", "air", "fire", "ice", "rain", "snow", "wind",
    "cloud", "ocean", "sea", "river", "mountain", "forest", "desert",
    "plant", "animal", "bird", "fish", "insect", "mammal", "human", "brain",
    "heart", "blood", "food", "fruit", "bread", "milk", "salt", "sugar",
    "iron", "gold", "carbon", "oxygen", "hydrogen", "atom", "energy",
    "heat", "force", "gravity", "time", "year", "month", "day", "spring",
    "summer", "autumn", "winter", "january", "february", "march", "may",
    "june", "july", "august", "september", "october", "november", "december",
    "science", "physics", "chemistry", "biology", "mathematics", "history",
    "language", "book", "writing", "art", "painting", "city", "country",
    "school", "medicine", "internet", "software", "machine", "engine",
    "wheel", "train", "airplane", "ship", "car", "telephone", "camera",
}

EMPTY_PAREN_RE = re.compile(r"\(\s*[,;:\-–—/\s]*\)")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
YEAR_TITLE_RE = re.compile(r"^\d{1,4}(s|\s+BC|\s+AD|\s+in\s+.*)?$", re.IGNORECASE)
UNICODE_MAP = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‘": "'", "’": "'",
    "–": "-", "—": "-", "−": "-", "\u00a0": " ", "\u200b": "",
})
MULTI_SPACE_RE = re.compile(r"\s{2,}")
SPACE_PUNCT_RE = re.compile(r"\s+([,.;:?!])")


def clean_paragraph_line(line: str, is_lead: bool = False) -> Optional[str]:
    s = line.translate(UNICODE_MAP).strip()
    if not s:
        return None
    if s.startswith(("*", "#", ":", ";", "|", "{", "}", "!", "-", "=")):
        return None
    low = s.lower()
    if low.startswith(("(for ", "(see ", "for other uses", "this article is about", "see also:")):
        return None
    if "may refer to:" in low or "can refer to:" in low:
        return None
    if any(tok in s for tok in ("http://", "https://", "www.", "ISBN ", "px|", "thumb|", "File:", "Image:", "Category:")):
        return None

    # Strip leftover brackets, empty/broken parens, and any unbalanced parens
    s = s.replace("[", "").replace("]", "")
    s = EMPTY_PAREN_RE.sub("", s)
    if s.count("(") != s.count(")"):
        s = s.replace("(", "").replace(")", "")
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    s = SPACE_PUNCT_RE.sub(r"\1", s)

    min_chars = 45 if is_lead else 95
    min_words = 8 if is_lead else 16
    min_dots = 1 if is_lead else 2

    if len(s) < min_chars:
        return None
    words = s.split()
    if len(words) < min_words:
        return None
    if s.count(".") < min_dots or not s.endswith("."):
        return None

    letters = sum(c.isalpha() for c in s)
    if letters < (32 if is_lead else 60):
        return None
    lowers = sum(c.islower() for c in s)
    digits = sum(c.isdigit() for c in s)
    ascii_cnt = sum(ord(c) < 128 for c in s)

    if lowers / letters < 0.74:
        return None
    if digits / len(s) > 0.11:
        return None
    if ascii_cnt / len(s) < 0.98:
        return None
    return s


def score_article(title: str, paragraphs: List[str]) -> int:
    """Rank articles by core encyclopedic & WordNet concept centrality (-1 = drop stub)."""
    t_low = title.lower().strip()
    p0_low = paragraphs[0].lower()

    if any(pat in p0_low for pat in STUB_PATTERNS) and len(paragraphs) < 4:
        return -1

    is_bio_one_para = len(paragraphs) == 1 and ("(born " in p0_low or " was a " in p0_low[:120] or " is an american " in p0_low[:120])
    if is_bio_one_para and len(paragraphs[0]) < 340:
        return -1

    score = min(len(paragraphs), 8) * 6
    if t_low in PRIORITY_TITLES:
        score += 120

    # WordNet common concept bonus
    wn_key = t_low.replace(" ", "_")
    if wn.synsets(wn_key, pos=wn.NOUN):
        score += 55
    elif t_low.endswith("s") and len(t_low) > 3 and wn.synsets(wn_key[:-1], pos=wn.NOUN):
        score += 50

    if " " not in title and title.isalpha() and len(title) >= 3:
        score += 15
    if is_bio_one_para:
        score -= 20
    return score


def parse_clean_articles(wiki_path: str) -> List[Dict[str, Any]]:
    print(f"[prepare] streaming {wiki_path} ...")
    t0 = time.time()
    articles: List[Dict[str, Any]] = []

    with open(wiki_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = f.read().splitlines()

    n = len(raw_lines)
    cur_title: Optional[str] = None
    cur_paras: List[str] = []
    in_terminal_sec = False

    def flush_current() -> None:
        nonlocal cur_title, cur_paras
        if cur_title and cur_paras:
            sc = score_article(cur_title, cur_paras)
            if sc >= 0:
                articles.append({
                    "title": cur_title,
                    "paragraphs": cur_paras,
                    "score": sc,
                })
        cur_title = None
        cur_paras = []

    for i, line in enumerate(raw_lines):
        prev_blank = (i == 0) or (raw_lines[i - 1].strip() == "")
        next_blank = (i + 1 < n) and (raw_lines[i + 1].strip() == "")

        if (
            prev_blank
            and next_blank
            and line.startswith("# ")
            and not line.startswith(("#*", "#:", "##"))
        ):
            flush_current()
            cand_title = line[2:].translate(UNICODE_MAP).strip()
            t_low = cand_title.lower()
            if (
                1 <= len(cand_title) <= 68
                and not t_low.startswith(BAD_TITLE_PREFIXES)
                and not YEAR_TITLE_RE.match(cand_title)
                and "http" not in t_low
                and sum(ord(c) < 128 for c in cand_title) == len(cand_title)
            ):
                cur_title = cand_title
                in_terminal_sec = False
            else:
                cur_title = None
            continue

        if cur_title is None:
            continue

        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("==") and stripped.endswith("=="):
            sec_name = stripped.strip("= ").lower()
            if any(sec_name.startswith(ts) for ts in TERMINAL_SECTIONS):
                in_terminal_sec = True
            continue

        if in_terminal_sec:
            continue

        cleaned = clean_paragraph_line(stripped, is_lead=(len(cur_paras) == 0))
        if cleaned is not None:
            cur_paras.append(cleaned)

    flush_current()
    articles.sort(key=lambda a: (-a["score"], a["title"]))
    elapsed = time.time() - t0
    total_chars = sum(sum(len(p) for p in a["paragraphs"]) for a in articles)
    print(f"[prepare] retained {len(articles)} clean prose articles ({total_chars / 1e6:.1f} MB) in {elapsed:.1f}s")
    return articles


_WORKER_NLP = None


def _init_worker() -> None:
    global _WORKER_NLP
    _WORKER_NLP = spacy.load("en_core_web_sm")


def _extract_one(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rec = extract_concept_record(_WORKER_NLP, item["title"], item["paragraphs"])
    if rec is None:
        return None
    return dataclasses.asdict(rec)


def main() -> None:
    import sys
    refresh_only = "--refresh-articles" in sys.argv
    t0 = time.time()
    data_dir = os.path.join("llm", "data")
    wiki_path = os.path.join(data_dir, "wiki_clean.txt")

    articles = parse_clean_articles(wiki_path)

    # Split: hold out 450 mid-tier clean prose articles for honest encyclopedic val_loss
    rng = random.Random(2026)
    val_indices = set(rng.sample(range(2500, min(15000, len(articles))), 450))

    train_articles: List[Dict[str, Any]] = []
    val_articles: List[Dict[str, Any]] = []
    for idx, art in enumerate(articles):
        if idx in val_indices:
            val_articles.append(art)
        else:
            train_articles.append(art)

    clean_art_path = os.path.join(data_dir, "clean_articles.jsonl")
    with open(clean_art_path, "w", encoding="utf-8") as f:
        for art in train_articles:
            f.write(json.dumps(art, ensure_ascii=True) + "\n")

    if refresh_only:
        # Refresh ConceptRecords for top 2,500 core articles (recovers concise 1-sentence lead definitions!)
        top_candidates = train_articles[:2500]
        concepts_dicts_r: List[Dict[str, Any]] = []
        with mp_proc.Pool(processes=12, initializer=_init_worker) as pool:
            for res in pool.imap(_extract_one, top_candidates, chunksize=32):
                if res is not None:
                    concepts_dicts_r.append(res)
        concepts_path = os.path.join(data_dir, "concepts.jsonl")
        with open(concepts_path, "w", encoding="utf-8") as f:
            for cd in concepts_dicts_r:
                f.write(json.dumps(cd, ensure_ascii=True) + "\n")
        print(f"[prepare] refreshed {len(train_articles)} clean articles & {len(concepts_dicts_r)} core ConceptRecords in {time.time() - t0:.1f}s")
        return

    # Save held-out clean validation text (`# Title\n\n...`)
    val_txt_path = os.path.join(data_dir, "val_clean.txt")
    with open(val_txt_path, "w", encoding="utf-8") as f:
        blocks = []
        for art in val_articles:
            body = "\n\n".join(art["paragraphs"])
            blocks.append(f"# {art['title']}\n\n{body}")
        f.write("\n\n\n".join(blocks) + "\n")
    print(f"[prepare] wrote {len(val_articles)} held-out clean validation articles -> {val_txt_path} ({os.path.getsize(val_txt_path)/1e6:.2f} MB)")

    # Extract structured spaCy + WordNet `ConceptRecord`s across top 6,500 core articles on 12 workers
    top_candidates = train_articles[:6500]
    print(f"[prepare] extracting spaCy + WordNet ConceptRecords from top {len(top_candidates)} core articles across 12 workers ...")
    t_pool = time.time()
    concepts_dicts: List[Dict[str, Any]] = []
    with mp_proc.Pool(processes=12, initializer=_init_worker) as pool:
        for res in pool.imap(_extract_one, top_candidates, chunksize=40):
            if res is not None:
                concepts_dicts.append(res)
    print(f"[prepare] extracted {len(concepts_dicts)} verified ConceptRecords in {time.time() - t_pool:.1f}s")

    concepts_path = os.path.join(data_dir, "concepts.jsonl")
    with open(concepts_path, "w", encoding="utf-8") as f:
        for cd in concepts_dicts:
            f.write(json.dumps(cd, ensure_ascii=True) + "\n")

    # Build 9.0 MiB balanced BPE calibration corpus (`50%` clean `# Title` prose + `50%` 3yo/7yo/10yo dialogues)
    bpe_chunks: List[str] = []
    prose_bytes = 0
    dlg_bytes = 0
    target_half = 4_600_000

    art_rng = random.Random(101)
    prose_pool = train_articles[:12000]
    art_rng.shuffle(prose_pool)
    for art in prose_pool:
        blk = f"# {art['title']}\n\n" + "\n\n".join(art["paragraphs"][:4])
        bpe_chunks.append(blk)
        prose_bytes += len(blk)
        if prose_bytes >= target_half:
            break

    concept_objs = [ConceptRecord(**cd) for cd in concepts_dicts]
    dlg_idx = 0
    while dlg_bytes < target_half and concept_objs:
        rec = concept_objs[dlg_idx % len(concept_objs)]
        sub_rng = random.Random(5000 + dlg_idx)
        tier = dlg_idx % 3
        if tier == 0:
            blk = synth_3yo_dialogue(rec, sub_rng)
        elif tier == 1:
            blk = synth_7yo_dialogue(rec, sub_rng)
        else:
            blk = synth_10yo_dialogue(rec, sub_rng)
        bpe_chunks.append(blk)
        dlg_bytes += len(blk)
        dlg_idx += 1

    art_rng.shuffle(bpe_chunks)
    bpe_sample_path = os.path.join(data_dir, "bpe_sample.txt")
    with open(bpe_sample_path, "w", encoding="utf-8") as f:
        f.write("\n\n\n".join(bpe_chunks) + "\n")
    print(
        f"[prepare] wrote balanced BPE sample -> {bpe_sample_path} "
        f"({os.path.getsize(bpe_sample_path)/1e6:.2f} MB; total {time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()

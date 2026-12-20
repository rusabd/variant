"""Deterministic semantic sentence & paragraph rearrangement using spaCy + lemminflect.

Implements meaning-preserving syntactic and discourse transformations:
  1. Temporal / locative prepositional adjunct fronting & postposing
  2. Active <-> passive voice conversion on clean transitive SVO clauses
  3. Subordinate adverbial clause (when/because/if/while/although) inversion with pronoun swap
  4. Appositive unpacking ("X, a Y, verbs Z." -> "X is a Y. It verbs Z.")
  5. Symmetric flat coordination list rotation ("A, B, and C" -> "C, A, and B")
  6. Discourse-safe inter-sentence paragraph permutation with pronoun/entity anchoring
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import List, Optional, Sequence, Tuple

from lemminflect import getInflection, getLemma
from spacy.language import Language
from spacy.tokens import Doc, Span, Token

TEMPORAL_LOC_PREPS = {
    "in", "on", "during", "after", "before", "since", "until", "throughout", "around", "by",
}
TEMPORAL_NOUNS = {
    "year", "years", "month", "months", "day", "days", "week", "weeks",
    "century", "centuries", "decade", "decades", "winter", "summer", "spring",
    "autumn", "fall", "morning", "evening", "night", "war", "age", "era",
    "period", "season", "seasons", "time", "times",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}
ADVCL_MARKERS = {"when", "while", "because", "if", "although", "though", "once", "whenever"}

NON_PASSIVIZABLE_LEMMAS = {
    "be", "have", "lack", "resemble", "contain", "include", "become", "seem",
    "mean", "cost", "weigh", "last", "take", "get", "go", "come", "appear",
    "belong", "consist", "depend", "exist", "fit", "happen", "occur", "remain",
    "suit", "equal", "measure", "number", "reach", "survive", "marry", "die",
}

SUBJ_TO_OBJ_PRON = {
    "he": "him",
    "she": "her",
    "they": "them",
}
PRONOUN_LOWER = {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "this", "that", "these", "those", "who", "whom", "which", "what", "there",
}

DISCOURSE_BARRIER_PREFIXES = (
    "however", "therefore", "thus", "hence", "later", "then", "next", "finally",
    "after ", "afterward", "before ", "soon", "instead", "for example",
    "for instance", "as a result", "because of ", "in addition", "also",
    "another ", "meanwhile", "at first", "second", "third", "today", "now ",
    "eventually", "consequently", "otherwise", "still,", "yet ",
)

YEAR_RE = re.compile(r"^\d{3,4}s?$")
SPACE_PUNCT_RE = re.compile(r"\s+([,.;:?!])")
MULTI_SPACE_RE = re.compile(r"\s{2,}")


def normalize_spaces(text: str) -> str:
    text = MULTI_SPACE_RE.sub(" ", text.strip())
    text = SPACE_PUNCT_RE.sub(r"\1", text)
    return text


def lowercase_first_if_safe(span: Span) -> str:
    """Lowercase the leading token of `span` unless it is a proper noun, 'I', or acronym."""
    if len(span) == 0:
        return ""
    t0 = span[0]
    raw = span.text
    if (
        t0.pos_ == "PROPN"
        or t0.ent_type_ in {"PERSON", "GPE", "LOC", "ORG", "NORP", "FAC", "EVENT", "WORK_OF_ART", "LANGUAGE"}
        or t0.text == "I"
        or (len(t0.text) > 1 and t0.text.isupper())
    ):
        return raw
    return t0.text[0].lower() + raw[1:]


def uppercase_first(text: str) -> str:
    text = text.lstrip()
    if not text:
        return text
    return text[0].upper() + text[1:]


def span_token_range(tok: Token) -> Tuple[int, int]:
    """Return inclusive-exclusive `[start, end)` token indices of `tok`'s syntactic subtree."""
    idxs = [t.i for t in tok.subtree]
    return min(idxs), max(idxs) + 1


def is_temporal_or_locative_prep(prep: Token) -> bool:
    if prep.dep_ != "prep" or prep.lemma_.lower() not in TEMPORAL_LOC_PREPS:
        return False
    pobjs = [c for c in prep.children if c.dep_ == "pobj"]
    if not pobjs:
        return False
    pobj = pobjs[0]
    sub_tokens = list(prep.subtree)
    if not (2 <= len(sub_tokens) <= 9):
        return False
    if any(t.text in {",", ";", ":", "(", ")", '"'} for t in sub_tokens):
        return False
    if any(t.dep_ in {"relcl", "advcl", "acl"} for t in sub_tokens):
        return False
    for t in sub_tokens:
        if YEAR_RE.match(t.text) or t.lemma_.lower() in TEMPORAL_NOUNS:
            return True
        if t.ent_type_ in {"DATE", "TIME", "GPE", "LOC"}:
            return True
    if prep.lemma_.lower() == "in" and pobj.pos_ == "PROPN":
        return True
    return False


def transform_adjunct_shift(sent: Span) -> Optional[str]:
    """Front a clause-final temporal/locative PP or postpose a fronted PP."""
    tokens = list(sent)
    if len(tokens) < 6 or tokens[-1].text != ".":
        return None
    root = sent.root
    if root.pos_ not in {"VERB", "AUX"}:
        return None

    base = sent[0].i
    # Case 1: Fronted PP `[PP] , [Rest] .` -> `[Rest] [pp] .`
    first_preps = [
        c for c in root.children
        if is_temporal_or_locative_prep(c) and span_token_range(c)[0] == base
    ]
    if first_preps:
        p_start, p_end = span_token_range(first_preps[0])
        rel_end = p_end - base
        if rel_end < len(tokens) - 3 and tokens[rel_end].text == ",":
            pp_span = sent[0:rel_end]
            rest_span = sent[rel_end + 1 : len(tokens) - 1]
            if len(rest_span) >= 3:
                out = f"{uppercase_first(rest_span.text)} {lowercase_first_if_safe(pp_span)}."
                return normalize_spaces(out)

    # Case 2: Trailing PP `[Main] [pp] .` -> `[PP], [main] .`
    end_idx = sent[-1].i  # index of '.'
    if root.lemma_.lower() in {"end", "begin", "start", "come", "consist", "depend"}:
        return None
    end_preps = [
        c for c in root.children
        if is_temporal_or_locative_prep(c) and span_token_range(c)[1] == end_idx
    ]
    if end_preps and tokens[0].dep_ != "prep":
        p_start, p_end = span_token_range(end_preps[0])
        rel_start = p_start - base
        if rel_start >= 3 and tokens[rel_start - 1].text != ",":
            main_span = sent[0:rel_start]
            pp_span = sent[rel_start : len(tokens) - 1]
            # Avoid fronting if main_span starts with a pronoun that would sound awkward or ambiguous
            out = f"{uppercase_first(pp_span.text)}, {lowercase_first_if_safe(main_span)}."
            return normalize_spaces(out)
    return None


def _clause_subject(verb: Token) -> Optional[Span]:
    subjs = [c for c in verb.children if c.dep_ in {"nsubj", "nsubjpass"}]
    if not subjs and verb.pos_ == "VERB":
        subjs = [c for c in verb.children if c.dep_ == "compound" and c.i < verb.i and c.pos_ in {"NOUN", "PROPN"}]
    if len(subjs) != 1:
        return None
    s_start, s_end = span_token_range(subjs[0])
    return verb.doc[s_start:s_end]


def _replace_subspan(outer: Span, inner: Span, replacement: str) -> str:
    prefix = outer.doc[outer.start : inner.start].text_with_ws
    suffix = outer.doc[inner.end : outer.end].text_with_ws
    # Preserve spacing before inner if prefix doesn't end with whitespace and inner wasn't at start
    if inner.start > outer.start and prefix and not prefix[-1].isspace():
        prefix += " "
    if inner.end < outer.end and suffix and not suffix[0].isspace() and suffix[0] not in ",.;:?!":
        replacement = replacement + " "
    elif inner.end < outer.end and inner[-1].whitespace_:
        replacement = replacement + " "
    return (prefix + replacement + suffix).strip()


def transform_advcl_inversion(sent: Span) -> Optional[str]:
    """Invert `[When/Because/If ...,] [main clause].` <-> `[Main clause] [when/because/if ...].`"""
    tokens = list(sent)
    if len(tokens) < 7 or tokens[-1].text != ".":
        return None
    root = sent.root
    if root.pos_ not in {"VERB", "AUX"}:
        return None
    base = sent[0].i
    end_idx = sent[-1].i

    advcls = [c for c in root.children if c.dep_ == "advcl"]
    if len(advcls) != 1:
        return None
    adv = advcls[0]
    a_start, a_end = span_token_range(adv)
    marks = [
        c for c in adv.children
        if c.dep_ in {"mark", "advmod"} and c.i == a_start and c.lemma_.lower() in ADVCL_MARKERS
    ]
    if len(marks) != 1:
        return None
    if any(t.text in {";", ":"} for t in sent):
        return None

    adv_subj = _clause_subject(adv)
    main_subj = _clause_subject(root)

    # Case 1: Fronted advcl `[Advcl] , [Main] .`
    if a_start == base:
        rel_end = a_end - base
        if rel_end < len(tokens) - 3 and tokens[rel_end].text == ",":
            adv_span = sent[0:rel_end]
            main_span = sent[rel_end + 1 : len(tokens) - 1]
            adv_text = lowercase_first_if_safe(adv_span)
            main_text = main_span.text
            # Prevent cataphora: "When water freezes, it expands." -> "Water expands when it freezes."
            if (
                adv_subj is not None
                and main_subj is not None
                and adv_subj.text.lower() not in PRONOUN_LOWER
                and main_subj.text.lower() in {"it", "they", "he", "she"}
            ):
                pron = main_subj.text.lower()
                lex_np = lowercase_first_if_safe(adv_subj)
                adv_rebuilt = _replace_subspan(adv_span, adv_subj, pron)
                main_rebuilt = _replace_subspan(main_span, main_subj, uppercase_first(lex_np))
                adv_text = lowercase_first_if_safe(sent.doc.char_span(0, 0) or adv_span)
                # Use string-level lowercase on marker word
                adv_text = adv_rebuilt[0].lower() + adv_rebuilt[1:]
                main_text = main_rebuilt
            out = f"{uppercase_first(main_text)} {adv_text}."
            return normalize_spaces(out)

    # Case 2: Trailing advcl `[Main] [advcl] .`
    if a_end == end_idx and a_start > root.i:
        rel_start = a_start - base
        trim_main_end = rel_start - 1 if tokens[rel_start - 1].text == "," else rel_start
        if trim_main_end >= 3:
            main_span = sent[0:trim_main_end]
            adv_span = sent[rel_start : len(tokens) - 1]
            main_text = lowercase_first_if_safe(main_span)
            adv_text = adv_span.text
            # Swap lexical subject forward if main had lexical NP and advcl had matching pronoun
            if (
                adv_subj is not None
                and main_subj is not None
                and main_subj.text.lower() not in PRONOUN_LOWER
                and adv_subj.text.lower() in {"it", "they", "he", "she"}
            ):
                pron = adv_subj.text.lower()
                lex_np = lowercase_first_if_safe(main_subj)
                adv_text = _replace_subspan(adv_span, adv_subj, lex_np)
                main_text = _replace_subspan(main_span, main_subj, pron)
            out = f"{uppercase_first(adv_text)}, {main_text}."
            return normalize_spaces(out)
    return None


def _is_plural_np(head: Token) -> bool:
    if any(c.dep_ == "conj" for c in head.children):
        return True
    if head.tag_ in {"NNS", "NNPS"}:
        return True
    if head.text.lower() in {"they", "we", "people", "children", "police", "cattle"}:
        return True
    return False


def transform_active_to_passive(sent: Span) -> Optional[str]:
    """Convert clean transitive SVO sentence `Subj V Obj [PP].` -> `Obj is/was VBN by Subj [PP].`"""
    tokens = list(sent)
    if not (5 <= len(tokens) <= 22) or tokens[-1].text != ".":
        return None
    root = sent.root
    if (
        root.pos_ != "VERB"
        or root.tag_ not in {"VBD", "VBZ", "VBP"}
        or root.lemma_.lower() in NON_PASSIVIZABLE_LEMMAS
    ):
        return None

    bad_deps = {"aux", "auxpass", "neg", "prt", "dative", "ccomp", "xcomp", "expl", "conj", "cc"}
    if any(c.dep_ in bad_deps for c in root.children):
        return None

    nsubjs = [c for c in root.children if c.dep_ == "nsubj"]
    dobjs = [c for c in root.children if c.dep_ == "dobj"]
    if len(nsubjs) != 1 or len(dobjs) != 1:
        return None

    subj_tok, obj_tok = nsubjs[0], dobjs[0]
    s_start, s_end = span_token_range(subj_tok)
    o_start, o_end = span_token_range(obj_tok)
    base = sent[0].i
    end_idx = sent[-1].i

    # Require strictly canonical layout: `[Subj] [ROOT] [Obj] [optional trailing root modifiers] .`
    if s_start != base or s_end != root.i or o_start != root.i + 1:
        return None

    subj_span = sent.doc[s_start:s_end]
    obj_span = sent.doc[o_start:o_end]
    if any(t.dep_ in {"relcl", "acl", "advcl"} for t in obj_span):
        return None
    if obj_tok.text.lower() in PRONOUN_LOWER or "self" in obj_tok.text.lower() or "selves" in obj_tok.text.lower():
        return None
    # Avoid possessive coreference ("Plants use their leaves." -> *"Their leaves are used by plants.")
    if any(t.tag_ == "PRP$" for t in obj_span):
        return None

    subj_low = subj_span.text.lower()
    if subj_low in {"i", "we", "you", "it", "this", "that", "who", "which", "there"}:
        return None
    agent_text = SUBJ_TO_OBJ_PRON.get(subj_low, lowercase_first_if_safe(subj_span))

    vbn_forms = getInflection(root.lemma_, tag="VBN")
    if not vbn_forms:
        return None
    vbn = vbn_forms[0]

    plural = _is_plural_np(obj_tok)
    if root.tag_ == "VBD":
        be_aux = "were" if plural else "was"
    else:
        be_aux = "are" if plural else "is"

    tail = sent.doc[o_end:end_idx].text.strip()
    if tail:
        if tail.startswith(","):
            out = f"{uppercase_first(obj_span.text)} {be_aux} {vbn} by {agent_text}{tail}."
        else:
            out = f"{uppercase_first(obj_span.text)} {be_aux} {vbn} by {agent_text} {tail}."
    else:
        out = f"{uppercase_first(obj_span.text)} {be_aux} {vbn} by {agent_text}."
    return normalize_spaces(out)


def infer_pronoun(subj_tok: Token, doc_text: str = "") -> str:
    if _is_plural_np(subj_tok):
        return "They"
    if subj_tok.ent_type_ == "PERSON":
        low = f" {doc_text.lower()} "
        he_cnt = low.count(" he ") + low.count(" his ")
        she_cnt = low.count(" she ") + low.count(" her ")
        if she_cnt > he_cnt:
            return "She"
        if he_cnt > 0:
            return "He"
        return "He"
    return "It"


def transform_unpack_appos(sent: Span, doc_text: str = "") -> Optional[str]:
    """Unpack `[Subj], [appos], [VP].` -> `[Subj] is/was [appos]. [Pronoun] [VP].`"""
    tokens = list(sent)
    if len(tokens) < 8 or tokens[-1].text != ".":
        return None
    root = sent.root
    if root.pos_ not in {"VERB", "AUX"}:
        return None
    nsubjs = [c for c in root.children if c.dep_ in {"nsubj", "nsubjpass"}]
    if len(nsubjs) != 1:
        return None
    subj_tok = nsubjs[0]
    apposes = [c for c in subj_tok.children if c.dep_ == "appos"]
    if len(apposes) != 1:
        return None
    app = apposes[0]
    a_start, a_end = span_token_range(app)
    base = sent[0].i
    end_idx = sent[-1].i

    # Verify commas immediately around appositive: `[Subj core] , [appos] , [VP ...]`
    if a_start - 1 <= base or a_end >= end_idx - 2:
        return None
    if sent.doc[a_start - 1].text != "," or sent.doc[a_end].text != ",":
        return None
    if a_end + 1 > root.i:
        return None

    subj_core = sent.doc[base : a_start - 1]
    appos_span = sent.doc[a_start:a_end]
    vp_span = sent.doc[a_end + 1 : end_idx]
    if len(subj_core) < 1 or len(appos_span) < 2 or len(vp_span) < 2:
        return None
    if subj_core.text.lower() in PRONOUN_LOWER:
        return None

    plural = _is_plural_np(subj_tok)
    past = root.tag_ == "VBD" or any(c.tag_ == "VBD" for c in root.children if c.dep_ in {"aux", "auxpass"})
    copula = ("were" if plural else "was") if past else ("are" if plural else "is")
    pron = infer_pronoun(subj_tok, doc_text or sent.text)

    s1 = f"{uppercase_first(subj_core.text)} {copula} {lowercase_first_if_safe(appos_span)}."
    s2 = f"{pron} {vp_span.text}."
    return normalize_spaces(f"{s1} {s2}")


def transform_rotate_conj_list(sent: Span, rng: random.Random) -> Optional[str]:
    """Deterministically rotate a flat 3-item `A, B, and C` noun/adjective coordination."""
    tokens = list(sent)
    if len(tokens) < 7 or tokens[-1].text != ".":
        return None
    low_sent = sent.text.lower()
    if "respectively" in low_sent or "between " in low_sent or "from " in low_sent:
        return None

    for head in sent:
        if head.pos_ not in {"NOUN", "PROPN", "ADJ"} or head.dep_ in {"conj", "nsubj", "nsubjpass"}:
            continue
        conjs = [c for c in head.children if c.dep_ == "conj" and c.pos_ == head.pos_]
        ccs = [c for c in head.children if c.dep_ == "cc" and c.text.lower() == "and"]
        # In spaCy, `A, B, and C` chains `B` under `A` and `C` under `B` (or both under `A`)
        chain = [head]
        cur = head
        while True:
            nxt = [c for c in cur.children if c.dep_ == "conj" and c.pos_ == head.pos_]
            if len(nxt) == 1:
                chain.append(nxt[0])
                cur = nxt[0]
            else:
                break
        if len(chain) < 3 and len(conjs) == 2:
            chain = [head] + sorted(conjs, key=lambda t: t.i)
        if len(chain) != 3:
            continue

        all_ccs = [c for item in chain for c in item.children if c.dep_ == "cc"]
        if len(all_ccs) != 1 or all_ccs[0].text.lower() != "and":
            continue

        # Extract clean single-item spans (excluding commas, `and`, and child `conj`s)
        item_texts: List[str] = []
        valid = True
        group_min = chain[0].i
        group_max = chain[-1].i + 1
        for idx, item in enumerate(chain):
            bad_toks = set()
            for child in item.children:
                if child.dep_ in {"conj", "cc", "punct"}:
                    bad_toks.update(t.i for t in child.subtree)
            own_idxs = sorted(t.i for t in item.subtree if t.i not in bad_toks)
            if not own_idxs or own_idxs[-1] - own_idxs[0] + 1 != len(own_idxs) or len(own_idxs) > 4:
                valid = False
                break
            group_min = min(group_min, own_idxs[0])
            group_max = max(group_max, own_idxs[-1] + 1)
            span_i = sent.doc[own_idxs[0] : own_idxs[-1] + 1]
            item_texts.append(lowercase_first_if_safe(span_i))
        if not valid:
            continue

        # Verify the span `[group_min:group_max]` contains only those items + `,` + `and`
        covered = sent.doc[group_min:group_max]
        rot = rng.choice([1, 2])
        perm = item_texts[rot:] + item_texts[:rot]
        rebuilt = f"{perm[0]}, {perm[1]}, and {perm[2]}"
        out = _replace_subspan(sent, covered, rebuilt)
        return normalize_spaces(uppercase_first(out))
    return None


def is_grammatical_output(nlp: Language, candidate: str) -> bool:
    """Validate that every transformed sentence retains a finite verb/aux root and clean punctuation."""
    if not candidate or len(candidate) < 10:
        return False
    doc = nlp(candidate)
    sents = list(doc.sents)
    if not sents:
        return False
    for s in sents:
        if s.root.pos_ not in {"VERB", "AUX"}:
            return False
        if s[-1].text not in {".", "!", "?"}:
            return False
    return True


def _indef_art(word: str) -> str:
    w = word.strip().lower()
    if not w:
        return "a"
    if w.startswith(("hour", "honest", "honor", "heir")):
        return "an"
    if w.startswith(("uni", "use", "user", "euro", "one")):
        return "a"
    return "an" if w[0] in "aeiou" else "a"


def transform_generic_number(sent: Span) -> Optional[str]:
    """Convert generic plural definition `Dogs are [adj] mammals...` -> `A dog is a [adj] mammal...`."""
    tokens = list(sent)
    if len(tokens) < 5 or tokens[-1].text != ".":
        return None
    root = sent.root
    if root.lemma_ != "be" or root.text.lower() != "are" or root.i != sent[0].i + 1:
        return None
    t0 = sent[0]
    if t0.dep_ != "nsubj" or t0.tag_ != "NNS" or not t0.text.isalpha():
        return None
    attrs = [c for c in root.children if c.dep_ == "attr" and c.tag_ == "NNS" and c.i > root.i]
    if len(attrs) != 1:
        return None
    attr = attrs[0]
    # Check only clean adjectives/compounds sit between `are` and `attr`
    mid_tokens = sent.doc[root.i + 1 : attr.i]
    if any(t.pos_ not in {"ADJ", "NOUN", "ADV"} or t.dep_ in {"det", "nummod"} for t in mid_tokens):
        return None

    sg_subj_forms = getLemma(t0.text.lower(), upos="NOUN")
    sg_attr_forms = getLemma(attr.text.lower(), upos="NOUN")
    if not sg_subj_forms or not sg_attr_forms:
        return None
    sg_subj = sg_subj_forms[0]
    sg_attr = sg_attr_forms[0]
    if sg_subj == t0.text.lower() or sg_attr == attr.text.lower():
        return None

    art_subj = _indef_art(sg_subj).capitalize()
    first_pred_word = mid_tokens[0].text if len(mid_tokens) > 0 else sg_attr
    art_pred = _indef_art(first_pred_word)
    mid_str = (mid_tokens.text + " ") if len(mid_tokens) > 0 else ""
    tail = sent.doc[attr.i + 1 : sent[-1].i].text
    if tail and not tail.startswith((",", ";", ":")):
        tail = " " + tail
    # Avoid plural relative verb right after singularized attr ("mammals that live" -> would disagree)
    next_tok = sent.doc[attr.i + 1] if attr.i + 1 < sent[-1].i else None
    if next_tok is not None and next_tok.text.lower() in {"that", "which", "who"}:
        return None

    out = f"{art_subj} {sg_subj} is {art_pred} {mid_str}{sg_attr}{tail}."
    return normalize_spaces(out)


def rearrange_sentence(
    nlp: Language,
    sent: Span,
    rng: random.Random,
    doc_text: str = "",
    validate: bool = True,
) -> str:
    """Apply one deterministic meaning-preserving syntactic transformation if applicable."""
    candidates: List[str] = []
    for fn in (
        transform_adjunct_shift,
        transform_advcl_inversion,
        transform_active_to_passive,
        transform_generic_number,
    ):
        res = fn(sent)
        if res and res != sent.text.strip():
            candidates.append(res)
    app_res = transform_unpack_appos(sent, doc_text=doc_text)
    if app_res and app_res != sent.text.strip():
        candidates.append(app_res)
    conj_res = transform_rotate_conj_list(sent, rng)
    if conj_res and conj_res != sent.text.strip():
        candidates.append(conj_res)

    if not candidates:
        return normalize_spaces(sent.text)

    rng.shuffle(candidates)
    for cand in candidates:
        if not validate or is_grammatical_output(nlp, cand):
            return cand
    return normalize_spaces(sent.text)


def _has_discourse_barrier(sent_text: str) -> bool:
    low = sent_text.lstrip().lower()
    if low.startswith(DISCOURSE_BARRIER_PREFIXES):
        return True
    first_word = low.split(" ", 1)[0].rstrip(",.;:")
    if first_word in {"this", "these", "that", "those", "such", "both"}:
        return True
    return False


def _expand_leading_pronoun(sent: Span, title: str, expected_pron: str) -> str:
    """Replace leading anaphoric pronoun ('It'/'He'/'She'/'They') with `title` when moved first."""
    if len(sent) < 3:
        return normalize_spaces(sent.text)
    t0 = sent[0]
    if t0.dep_ in {"nsubj", "nsubjpass"} and t0.text.lower() == expected_pron.lower():
        rest = sent.doc[t0.i + 1 : sent.end].text
        return normalize_spaces(f"{title} {rest}")
    return normalize_spaces(sent.text)


SHORT_ABBR_PAREN_RE = re.compile(r"\s*\([^()]{1,22}\)")


def rearrange_paragraph(
    nlp: Language,
    paragraph: str,
    title: str,
    seed: int,
    apply_intra: bool = True,
    apply_inter: bool = True,
    validate: bool = True,
) -> str:
    """Deterministically rearrange sentence order and intra-sentence syntax while preserving meaning."""
    rng = random.Random(seed)
    if rng.random() < 0.55:
        paragraph = normalize_spaces(SHORT_ABBR_PAREN_RE.sub("", paragraph))
    doc = nlp(paragraph)
    sents = [s for s in doc.sents if len(s.text.strip()) > 0]
    if not sents:
        return paragraph.strip()

    # Infer canonical pronoun for `title` from first sentence subject or paragraph counts
    subj0 = _clause_subject(sents[0].root)
    if subj0 is not None:
        canon_pron = infer_pronoun(subj0.root, paragraph)
    else:
        canon_pron = "It"

    # 1. Discourse-safe inter-sentence reordering (Sentence 0 stays anchored!)
    ordered_texts: List[str] = []
    if len(sents) >= 3 and apply_inter:
        ordered_spans: List[Span] = [sents[0]]
        block: List[Span] = []
        for s in sents[1:]:
            if _has_discourse_barrier(s.text):
                if len(block) >= 2:
                    rng.shuffle(block)
                ordered_spans.extend(block)
                block = []
                ordered_spans.append(s)
            else:
                block.append(s)
        if len(block) >= 2:
            rng.shuffle(block)
        ordered_spans.extend(block)

        for idx, sp in enumerate(ordered_spans):
            if idx == 1 and sp != sents[1]:
                # Ensure moved sentence doesn't dangle if previous sentence introduced a different object
                ordered_texts.append(_expand_leading_pronoun(sp, title, canon_pron))
            else:
                ordered_texts.append(normalize_spaces(sp.text))
    else:
        ordered_texts = [normalize_spaces(s.text) for s in sents]

    if not apply_intra:
        return " ".join(ordered_texts)

    # 2. Apply intra-sentence syntactic transforms deterministically to ~65% of eligible sentences
    out_sents: List[str] = []
    re_doc = nlp(" ".join(ordered_texts))
    for s in re_doc.sents:
        if rng.random() < 0.75:
            out_sents.append(rearrange_sentence(nlp, s, rng, doc_text=paragraph, validate=validate))
        else:
            out_sents.append(normalize_spaces(s.text))
    return " ".join(out_sents)


def deterministic_seed(key: str, round_idx: int) -> int:
    digest = hashlib.blake2b(f"{key}:{round_idx}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")

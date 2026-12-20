"""Developmental 3yo / 7yo / 10yo Dialogue Synthesizer using spaCy + NLTK WordNet + lemminflect.

Extracts verified copula definitions, SVO facts, causal/functional clauses, and WordNet
taxonomic relations (hypernyms, meronyms, hyponyms) from clean Simple English Wikipedia
articles and WordNet synsets, then renders multi-turn conversations across three developmental
tiers (Age 3, Age 7, Age 10), culminating in `# Title` encyclopedic summary bridges.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from lemminflect import getInflection
from nltk.corpus import wordnet as wn
from spacy.language import Language
from spacy.tokens import Doc, Span, Token

PAREN_RE = re.compile(r"\s*\([^()]{1,120}\)")
MULTI_SPACE_RE = re.compile(r"\s{2,}")
SPACE_PUNCT_RE = re.compile(r"\s+([,.;:?!])")

STOP_HYPERNYMS = {
    "entity", "abstraction", "physical_entity", "object", "whole", "thing",
    "matter", "psychological_feature", "attribute", "state", "event", "act",
    "group", "relation", "measure", "communication", "cognition", "content",
    "causal_agent", "unit", "artifact",
}


def clean_inline(text: str, strip_parens: bool = True) -> str:
    if strip_parens:
        text = PAREN_RE.sub("", text)
    text = text.replace('"', "").replace("  ", " ")
    text = MULTI_SPACE_RE.sub(" ", text.strip())
    text = SPACE_PUNCT_RE.sub(r"\1", text)
    return text


def article_for(noun_phrase: str) -> str:
    w = noun_phrase.strip().split(" ", 1)[0].lower()
    if not w:
        return "a"
    if w in {"a", "an", "the", "some", "many", "most", "all", "one", "two", "three", "four"}:
        return ""
    if w.startswith(("hour", "honest", "honor", "heir")):
        return "an"
    if w.startswith(("uni", "use", "user", "euro", "one")):
        return "a"
    return "an" if w[0] in "aeiou" else "a"


def with_indef_article(np_text: str) -> str:
    np_text = np_text.strip()
    art = article_for(np_text)
    return f"{art} {np_text}" if art else np_text


def pluralize_noun(word: str) -> str:
    forms = getInflection(word, tag="NNS")
    return forms[0] if forms else word + "s"


def singularize_title(nlp: Language, title: str) -> Tuple[str, bool]:
    """Return `(lemma_or_title_lower, is_plural)`."""
    doc = nlp(title)
    if not doc:
        return title.lower(), False
    root = list(doc.sents)[0].root
    is_pl = root.tag_ in {"NNS", "NNPS"} or title.lower() in {"people", "children", "cattle", "bacteria", "fungi"}
    if len(doc) == 1 and root.pos_ == "NOUN":
        return root.lemma_.lower(), is_pl
    return title, is_pl


def lookup_wordnet_facts(lemma: str) -> Tuple[Optional[str], List[str], List[str], Optional[str]]:
    """Return `(hypernym_phrase, part_names, example_hyponyms, clean_gloss)` from WordNet."""
    key = lemma.strip().lower().replace(" ", "_")
    synsets = wn.synsets(key, pos=wn.NOUN)
    if not synsets:
        return None, [], [], None

    syn = synsets[0]
    # 1. Hypernym (immediate informative category)
    hyper_name: Optional[str] = None
    for h in syn.hypernyms():
        h_raw = h.lemmas()[0].name().lower()
        if h_raw not in STOP_HYPERNYMS and len(h_raw) <= 22:
            hyper_name = h_raw.replace("_", " ")
            break
        for hh in h.hypernyms():
            hh_raw = hh.lemmas()[0].name().lower()
            if hh_raw not in STOP_HYPERNYMS and len(hh_raw) <= 22:
                hyper_name = hh_raw.replace("_", " ")
                break

    # 2. Meronyms (parts / substances)
    parts: List[str] = []
    for m in syn.part_meronyms() + syn.substance_meronyms():
        name = m.lemmas()[0].name().lower().replace("_", " ")
        if name.isalpha() or " " in name:
            if len(name) <= 18 and name not in parts and name != lemma.lower():
                parts.append(name)
        if len(parts) >= 4:
            break

    # 3. Hyponyms (concrete examples)
    examples: List[str] = []
    for hyp in syn.hyponyms():
        name = hyp.lemmas()[0].name().lower().replace("_", " ")
        if (name.replace(" ", "").isalpha()) and len(name) <= 18 and name not in examples:
            examples.append(name)
        if len(examples) >= 4:
            break

    # 4. Short clean WordNet definition gloss
    gloss = syn.definition().split(";")[0].strip()
    gloss = PAREN_RE.sub("", gloss).strip()
    if gloss and not gloss.endswith("."):
        gloss_np = with_indef_article(gloss) if not gloss.startswith(("a ", "an ", "the ")) else gloss
    else:
        gloss_np = None

    return hyper_name, parts, examples, gloss_np


@dataclass
class ConceptRecord:
    title: str
    subj_display: str
    pron_subj: str       # "it", "they", "he", "she"
    pron_obj: str        # "it", "them", "him", "her"
    pron_poss: str       # "its", "their", "his", "her"
    is_plural: bool
    is_past: bool
    is_person: bool
    copula: str          # "is", "are", "was", "were"
    do_aux: str          # "does", "do", "did"
    have_verb: str       # "has", "have", "had"
    short_def: str       # e.g. "a clear liquid" or "the fourth month of the year"
    lead_sentence: str
    simple_facts: List[str] = field(default_factory=list)
    causal_facts: List[str] = field(default_factory=list)
    detail_facts: List[str] = field(default_factory=list)
    hypernym: Optional[str] = None
    parts: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    summary_paragraph: str = ""


def _extract_copula_predicate(sent: Span) -> Optional[Tuple[str, bool, bool]]:
    """Extract `(predicate_np, is_plural, is_past)` from `X is/are/was/were <attr> ...`."""
    root = sent.root
    if root.lemma_ != "be" or root.tag_ not in {"VBZ", "VBP", "VBD"}:
        return None
    attrs = [c for c in root.children if c.dep_ in {"attr", "acomp"}]
    if not attrs:
        return None
    attr = attrs[0]
    # Collect attr span but drop long trailing relative clauses for `short_def`
    drop_idxs = set()
    for child in attr.children:
        if child.dep_ in {"relcl", "acl", "advcl", "punct"} and child.i > attr.i:
            drop_idxs.update(t.i for t in child.subtree)
    kept = sorted(t.i for t in attr.subtree if t.i not in drop_idxs)
    if not kept or kept[-1] - kept[0] + 1 != len(kept):
        kept = sorted(t.i for t in attr.subtree)
    pred = clean_inline(sent.doc[kept[0] : kept[-1] + 1].text)
    pred = pred.strip(" ,.;:")
    if not (2 <= len(pred.split()) <= 14):
        return None
    is_past = root.tag_ == "VBD"
    is_plural = root.tag_ == "VBP" or root.text.lower() == "were"
    return pred, is_plural, is_past


def extract_concept_record(nlp: Language, title: str, paragraphs: Sequence[str]) -> Optional[ConceptRecord]:
    """Build a `ConceptRecord` from a clean Wikipedia article + WordNet."""
    if not paragraphs:
        return None
    full_text = "\n\n".join(paragraphs[:3])
    p0_clean = clean_inline(paragraphs[0], strip_parens=True)
    doc = nlp(p0_clean)
    sents0 = [s for s in doc.sents if len(s.text.strip()) >= 12]
    if not sents0:
        return None

    s0 = sents0[0]
    cop_info = _extract_copula_predicate(s0)

    lemma_key, title_plural = singularize_title(nlp, title)
    hyper, parts, examples, wn_gloss = lookup_wordnet_facts(lemma_key)
    if hyper is None and " " not in title:
        hyper, parts, examples, wn_gloss = lookup_wordnet_facts(title.lower())

    if cop_info is not None:
        short_def, cop_pl, is_past = cop_info
        is_plural = cop_pl or title_plural
    elif wn_gloss is not None:
        short_def = wn_gloss
        is_plural = title_plural
        is_past = False
    else:
        return None

    low_all = f" {full_text.lower()} "
    he_cnt = low_all.count(" he ") + low_all.count(" his ")
    she_cnt = low_all.count(" she ") + low_all.count(" her ")
    is_person = (he_cnt + she_cnt) >= 2 or any(
        ent.label_ == "PERSON" and ent.start == 0 for ent in s0.ents
    )

    if is_plural:
        pron_subj, pron_obj, pron_poss = "they", "them", "their"
    elif is_person:
        if she_cnt > he_cnt:
            pron_subj, pron_obj, pron_poss = "she", "her", "her"
        else:
            pron_subj, pron_obj, pron_poss = "he", "him", "his"
    else:
        pron_subj, pron_obj, pron_poss = "it", "it", "its"

    if is_past:
        copula = "were" if is_plural else "was"
        do_aux = "did"
        have_verb = "had"
    else:
        copula = "are" if is_plural else "is"
        do_aux = "do" if is_plural else "does"
        have_verb = "have" if is_plural else "has"

    # Subject display name in questions ("water" for common singular uncountable/abstract, "a dog" / "dogs", or capitalized proper noun)
    t0_doc = nlp(title)
    is_proper = all(t.pos_ == "PROPN" for t in t0_doc if t.is_alpha) or (title[0].isupper() and is_person)
    lead_low = s0.text.lstrip().lower()
    title_low = title.lower()
    is_countable_singular = (
        not is_plural
        and (
            lead_low.startswith(f"a {title_low} ")
            or lead_low.startswith(f"an {title_low} ")
        )
    )
    if is_countable_singular:
        subj_display = with_indef_article(title_low)
    elif is_proper or title in {
        "Earth", "Mars", "Jupiter", "Saturn", "Venus", "Mercury", "Neptune", "Uranus",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December", "Sun", "Moon", "Solar System",
    }:
        if title in {"Sun", "Moon", "Solar System"}:
            subj_display = f"the {title}"
        else:
            subj_display = title
    else:
        subj_display = title_low

    # Collect clean simple, causal, and detailed sentences across paragraphs 0..3
    all_sents: List[str] = []
    for para in paragraphs[:4]:
        p_doc = nlp(clean_inline(para, strip_parens=True))
        for s in p_doc.sents:
            st = clean_inline(s.text, strip_parens=True)
            words = st.split()
            if not (4 <= len(words) <= 30):
                continue
            if not st.endswith("."):
                continue
            if s.root.pos_ not in {"VERB", "AUX"}:
                continue
            if any(bad in st for bad in ("http", "www.", "==", "[", "]", "*", "ISBN")):
                continue
            if st not in all_sents:
                all_sents.append(st)

    if not all_sents:
        return None

    lead_sentence = all_sents[0]
    simple_facts: List[str] = []
    causal_facts: List[str] = []
    detail_facts: List[str] = []

    for st in all_sents[1:]:
        n_w = len(st.split())
        low_s = st.lower()
        if any(k in low_s for k in (" because ", " when ", " so that ", " used for ", " used to ", " helps ", " makes ", " allows ", " causes ")):
            causal_facts.append(st)
        if n_w <= 15:
            simple_facts.append(st)
        if 10 <= n_w <= 28:
            detail_facts.append(st)

    # Build clean 3–5 sentence summary paragraph for Age-10 `# Title` bridge
    summary_sents = all_sents[:4]
    summary_paragraph = " ".join(summary_sents)

    return ConceptRecord(
        title=title,
        subj_display=subj_display,
        pron_subj=pron_subj,
        pron_obj=pron_obj,
        pron_poss=pron_poss,
        is_plural=is_plural,
        is_past=is_past,
        is_person=is_person,
        copula=copula,
        do_aux=do_aux,
        have_verb=have_verb,
        short_def=short_def,
        lead_sentence=lead_sentence,
        simple_facts=simple_facts,
        causal_facts=causal_facts,
        detail_facts=detail_facts,
        hypernym=hyper,
        parts=parts,
        examples=examples,
        summary_paragraph=summary_paragraph,
    )


def _cap(s: str) -> str:
    s = s.strip()
    return s[0].upper() + s[1:] if s else s


def synth_3yo_dialogue(rec: ConceptRecord, rng: random.Random) -> str:
    """Synthesize a short, concrete Age-3 child-adult conversation (4–10 words/turn)."""
    s_disp = rec.subj_display
    p_sub = _cap(rec.pron_subj)
    turns: List[str] = []

    # Opening question + simple definition
    q1_templates = [
        f"Child: What {rec.copula} {s_disp}?",
        f"Child: Can you tell me what {s_disp} {rec.copula}?",
        f"Child: Look! What {rec.copula} {s_disp}?",
        f"Child: Tell me about {s_disp}.",
    ]
    turns.append(rng.choice(q1_templates))
    turns.append(f"Adult: {_cap(s_disp)} {rec.copula} {rec.short_def}.")

    # Turn 2: WordNet hypernym or parts or simple short fact
    if rec.parts and rng.random() < 0.65:
        if len(rec.parts) >= 2:
            p_list = f"{pluralize_noun(rec.parts[0])} and {pluralize_noun(rec.parts[1])}"
        else:
            p_list = with_indef_article(rec.parts[0])
        turns.append(f"Child: What {rec.do_aux} {rec.pron_subj} have?")
        turns.append(f"Adult: {p_sub} {rec.have_verb} {p_list}.")
    elif rec.hypernym and not rec.is_person and rng.random() < 0.6:
        hyp_np = pluralize_noun(rec.hypernym) if rec.is_plural else with_indef_article(rec.hypernym)
        turns.append(f"Child: {_cap(rec.copula)} {rec.pron_subj} {hyp_np}?")
        turns.append(f"Adult: Yes, {rec.pron_subj} {rec.copula} {hyp_np}.")
    elif rec.simple_facts:
        f1 = rng.choice(rec.simple_facts[:3])
        q2 = (
            f"Child: Who {rec.copula} {rec.pron_subj}?"
            if rec.is_person
            else f"Child: What else about {rec.pron_obj}?"
        )
        turns.append(q2)
        turns.append(f"Adult: {f1}")

    # Turn 3: Examples or another short concrete fact
    if rec.examples and len(rec.examples) >= 2 and rng.random() < 0.6:
        ex1, ex2 = rec.examples[0], rec.examples[1]
        turns.append(f"Child: What kinds {rec.copula} there?")
        turns.append(
            f"Adult: Some kinds are {pluralize_noun(ex1)} and {pluralize_noun(ex2)}."
        )
    elif len(rec.simple_facts) >= 2:
        f2 = rec.simple_facts[1]
        turns.append(f"Child: Tell me one more thing!")
        turns.append(f"Adult: {f2}")

    return "\n".join(turns)


def synth_7yo_dialogue(rec: ConceptRecord, rng: random.Random) -> str:
    """Synthesize an Age-7 causal/comparative conversation ('why', 'how', 'because', 'when')."""
    s_disp = rec.subj_display
    p_sub = _cap(rec.pron_subj)
    turns: List[str] = []

    openers = [
        f"Child: What {rec.copula} {s_disp}, and how do we know about {rec.pron_obj}?",
        f"Child: Can you explain what {s_disp} {rec.copula}?",
        f"Child: I heard about {s_disp} today. What {rec.copula} {rec.pron_subj}?",
    ]
    turns.append(rng.choice(openers))

    # Adult gives lead sentence + hypernym/part context if available
    a1 = rec.lead_sentence
    if rec.hypernym and not rec.is_person and rec.hypernym.lower() not in a1.lower():
        hyp_np = pluralize_noun(rec.hypernym) if rec.is_plural else with_indef_article(rec.hypernym)
        a1 = f"{a1} In simple words, {rec.pron_subj} {rec.copula} {hyp_np}."
    turns.append(f"Adult: {a1}")

    # Second exchange: causal / how / why fact
    if rec.causal_facts:
        cf = rng.choice(rec.causal_facts)
        q_why = rng.choice([
            f"Child: How {rec.do_aux} {rec.pron_subj} work, or why {rec.copula} {rec.pron_subj} important?",
            f"Child: Why {rec.do_aux} that happen?",
            f"Child: What {rec.do_aux} {s_disp} do?",
        ])
        turns.append(q_why)
        extra = ""
        if rec.simple_facts:
            cand = [x for x in rec.simple_facts if x != cf]
            if cand:
                extra = " " + rng.choice(cand)
        turns.append(f"Adult: {cf}{extra}")
    elif rec.detail_facts:
        df = rng.choice(rec.detail_facts[:3])
        turns.append(f"Child: What {rec.copula} an important fact about {s_disp}?")
        turns.append(f"Adult: {df}")

    # Third exchange: parts or examples or follow-up
    if rec.parts and len(rec.parts) >= 2:
        pl_parts = [with_indef_article(p) for p in rec.parts[:3]]
        joined = ", ".join(pl_parts[:-1]) + f", and {pl_parts[-1]}"
        turns.append(f"Child: What main parts {rec.do_aux} {s_disp} have?")
        turns.append(f"Adult: {p_sub} mainly {rec.have_verb} {joined}. Each part helps {rec.pron_obj} function.")
    elif rec.examples and len(rec.examples) >= 2:
        joined = ", ".join(rec.examples[:3])
        turns.append(f"Child: Can you give me some examples of {s_disp}?")
        turns.append(f"Adult: Yes! Common examples include {joined}.")
    elif len(rec.detail_facts) >= 2:
        turns.append(f"Child: Is there anything else interesting about {rec.pron_obj}?")
        turns.append(f"Adult: {rec.detail_facts[1]}")

    return "\n".join(turns)


def synth_10yo_dialogue(
    rec: ConceptRecord,
    rng: random.Random,
    summary_override: Optional[str] = None,
) -> str:
    """Synthesize an Age-10 multi-fact student-teacher discussion bridging into `# Title` prose."""
    s_disp = rec.subj_display
    turns: List[str] = []

    q1 = rng.choice([
        f"Student: We are studying {s_disp}. How would you define {rec.pron_obj} clearly?",
        f"Student: What {rec.copula} {s_disp}, and what makes {rec.pron_obj} significant?",
        f"Student: Could you explain the main idea behind {s_disp}?",
    ])
    turns.append(q1)

    body_facts = [x for x in (rec.causal_facts + rec.detail_facts + rec.simple_facts) if x != rec.lead_sentence]
    seen = set()
    uniq_facts: List[str] = []
    for f in body_facts:
        if f not in seen:
            seen.add(f)
            uniq_facts.append(f)

    a1 = rec.lead_sentence
    if uniq_facts:
        a1 = f"{a1} {uniq_facts[0]}"
    turns.append(f"Teacher: {a1}")

    if len(uniq_facts) >= 2:
        q2 = rng.choice([
            f"Student: How {rec.do_aux} that connect to other details about {s_disp}?",
            f"Student: What else should someone know when reading about {s_disp}?",
            f"Student: Can you add a bit more detail about how {rec.pron_subj} works or where {rec.pron_subj} is found?",
        ])
        turns.append(q2)
        more = " ".join(uniq_facts[1:3])
        turns.append(f"Teacher: {more}")

    # Explicit bridge into clean `# Title\n\n...` encyclopedic article prose!
    summary = summary_override if summary_override else rec.summary_paragraph
    bridge_prompt = rng.choice([
        f"Student: How would that look as a short encyclopedia entry on {rec.title}?",
        f"Student: Can you put those points together into a clean summary paragraph for {rec.title}?",
    ])
    turns.append(bridge_prompt)
    turns.append("Teacher: Sure, here is a clear encyclopedia summary:")
    turns.append("")
    turns.append(f"# {rec.title}")
    turns.append("")
    turns.append(summary)
    return "\n".join(turns)

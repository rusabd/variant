"""Automated verification of deterministic NLP semantic rearrangements and 3yo/7yo/10yo dialogues."""

from __future__ import annotations

import random
import spacy

from rearrange_prose import (
    is_grammatical_output,
    rearrange_paragraph,
    transform_active_to_passive,
    transform_adjunct_shift,
    transform_advcl_inversion,
    transform_rotate_conj_list,
    transform_unpack_appos,
)
from synth_dialogues import (
    extract_concept_record,
    synth_3yo_dialogue,
    synth_7yo_dialogue,
    synth_10yo_dialogue,
)


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    # 1. Test Adjunct Fronting & Postposing
    s_front = list(nlp("In 1995, she became popular all over the world.").sents)[0]
    r_front = transform_adjunct_shift(s_front)
    assert r_front == "She became popular all over the world in 1995.", f"got: {r_front}"
    assert is_grammatical_output(nlp, r_front)

    s_trail = list(nlp("Astronauts landed on the Moon in 1969.").sents)[0]
    r_trail = transform_adjunct_shift(s_trail)
    assert r_trail == "In 1969, astronauts landed on the Moon.", f"got: {r_trail}"
    assert is_grammatical_output(nlp, r_trail)

    # 2. Test Subordinate Clause Inversion + Cataphora Prevention
    s_adv1 = list(nlp("When water freezes, it becomes solid ice.").sents)[0]
    r_adv1 = transform_advcl_inversion(s_adv1)
    assert r_adv1 == "Water becomes solid ice when it freezes.", f"got: {r_adv1}"
    assert is_grammatical_output(nlp, r_adv1)

    s_adv2 = list(nlp("Ice floats on water because it is less dense.").sents)[0]
    r_adv2 = transform_advcl_inversion(s_adv2)
    assert r_adv2 == "Because ice is less dense, it floats on water.", f"got: {r_adv2}"
    assert is_grammatical_output(nlp, r_adv2)

    # 3. Test Active -> Passive Voice Conversion
    s_act = list(nlp("Alexander Fleming discovered penicillin in 1928.").sents)[0]
    r_pas = transform_active_to_passive(s_act)
    assert r_pas == "Penicillin was discovered by Alexander Fleming in 1928.", f"got: {r_pas}"
    assert is_grammatical_output(nlp, r_pas)

    s_act_pl = list(nlp("Green plants produce oxygen and sugar.").sents)[0]
    r_pas_pl = transform_active_to_passive(s_act_pl)
    assert r_pas_pl == "Oxygen and sugar are produced by green plants.", f"got: {r_pas_pl}"
    assert is_grammatical_output(nlp, r_pas_pl)

    # 4. Test Appositive Unpacking
    s_app = list(nlp("Mars, the fourth planet from the Sun, has two small moons.").sents)[0]
    r_app = transform_unpack_appos(s_app)
    assert r_app == "Mars is the fourth planet from the Sun. It has two small moons.", f"got: {r_app}"
    assert is_grammatical_output(nlp, r_app)

    # 5. Test Flat Coordination Rotation
    s_conj = list(nlp("Plants need sunlight, water, and clean air.").sents)[0]
    r_conj = transform_rotate_conj_list(s_conj, random.Random(42))
    assert r_conj is not None and "sunlight" in r_conj and "water" in r_conj and "clean air" in r_conj, f"got: {r_conj}"
    assert r_conj != s_conj.text
    assert is_grammatical_output(nlp, r_conj)

    # 6. Test Paragraph Discourse-Safe Rearrangement
    sample_para = (
        "Water is a clear liquid that covers most of the Earth. "
        "Plants absorb water through their roots in spring. "
        "Animals drink water every day to stay alive. "
        "When water freezes, it turns into solid ice."
    )
    rearr = rearrange_paragraph(nlp, sample_para, title="Water", seed=7)
    assert rearr.startswith("Water is a clear liquid"), f"lead not anchored: {rearr}"
    assert is_grammatical_output(nlp, rearr), f"ungrammatical rearranged paragraph: {rearr}"

    # 7. Test 3yo / 7yo / 10yo Dialogue Synthesis on Water & Tree
    tree_paras = [
        "A tree is a tall plant with a wooden trunk and branches. Trees can live for many years. "
        "Most trees have roots underground that hold them in the soil and take in water. "
        "Leaves use sunlight to make food for the tree because plants need energy to grow."
    ]
    rec = extract_concept_record(nlp, "Tree", tree_paras)
    assert rec is not None, "failed to extract Tree ConceptRecord"
    d3 = synth_3yo_dialogue(rec, random.Random(1))
    d7 = synth_7yo_dialogue(rec, random.Random(2))
    d10 = synth_10yo_dialogue(rec, random.Random(3))

    assert "Child:" in d3 and "Adult:" in d3
    assert "Child:" in d7 and "Adult:" in d7
    assert "Student:" in d10 and "Teacher:" in d10 and "# Tree\n\n" in d10

    print("=== ALL NLP TRANSFORM & DIALOGUE TESTS PASSED ===")
    print("\n[Rearranged Paragraph Sample]\n" + rearr)
    print("\n[3yo Dialogue Sample]\n" + d3)
    print("\n[7yo Dialogue Sample]\n" + d7)
    print("\n[10yo Dialogue Sample]\n" + d10)


if __name__ == "__main__":
    main()

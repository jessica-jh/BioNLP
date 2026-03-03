# error_analysis.py
import os
import sys
from collections import defaultdict

def load_iob(filepath):
    """ sentencce separated by empty lines, each line is word\ttag. return list of sentences."""
    sentences = []
    current = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split('\t')
                if len(parts) >= 2:
                    current.append((parts[0], parts[1]))
        if current:
            sentences.append(current)
    return sentences

def get_entity_type(tag):
    """O -> None, B-protein -> protein, I-DNA -> DNA."""
    if tag == 'O' or not tag: return None
    if tag[0] in 'BI' and '-' in tag:
        return tag.split('-', 1)[1]
    return None

# Explicit error type names for report
CORRECT = 'correct'
WRONG_ENTITY_TYPE = 'wrong_entity_type'   # same span, wrong type (e.g. protein vs DNA)
B_I_BOUNDARY_MISMATCH = 'B_I_same_type_mismatch'  # same type, B vs I wrong
FALSE_POSITIVE = 'false_positive'         # gold=O, predicted entity (over-prediction)
FALSE_NEGATIVE = 'false_negative'         # gold=entity, predicted O (under-prediction)
ERROR_TYPES = [CORRECT, WRONG_ENTITY_TYPE, B_I_BOUNDARY_MISMATCH, FALSE_POSITIVE, FALSE_NEGATIVE]

def classify(gold_tag, pred_tag):
    """Return one of ERROR_TYPES for a token."""
    if gold_tag == pred_tag:
        return CORRECT
    gold_ent = get_entity_type(gold_tag)
    pred_ent = get_entity_type(pred_tag)
    if gold_ent is None and pred_ent is not None:
        return FALSE_POSITIVE
    if gold_ent is not None and pred_ent is None:
        return FALSE_NEGATIVE
    if gold_ent != pred_ent:
        return WRONG_ENTITY_TYPE
    return B_I_BOUNDARY_MISMATCH

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gold_path = os.path.join(root, "data", "dev.txt")
    pred_path = os.path.join(root, "outputs", "dev_cnn_log.output") if len(sys.argv) < 2 else sys.argv[1]
    gold_sents = load_iob(gold_path)
    pred_sents = load_iob(pred_path)
    assert len(gold_sents) == len(pred_sents)

    counts = defaultdict(int)
    examples = defaultdict(list)  # error_type -> list of (sentence, list of (word,gold,pred))
    shown = set()  # (err_type, id(sent)) to avoid adding same sentence multiple times

    for g_sent, p_sent in zip(gold_sents, pred_sents):
        assert len(g_sent) == len(p_sent)
        for (gw, gt), (pw, pt) in zip(g_sent, p_sent):
            err = classify(gt, pt)
            counts[err] += 1
            if err != CORRECT and len(examples[err]) < 2 and (err, id(g_sent)) not in shown:
                shown.add((err, id(g_sent)))
                tokens = [(w, g, p) for (w, g), (_, p) in zip(g_sent, p_sent)]
                examples[err].append((g_sent, tokens))
    total = sum(counts.values())
    for k in ERROR_TYPES:
        print(f"{k}: {counts[k]} ({100*counts[k]/total:.1f}%)")
    
    for err in ERROR_TYPES:
        if err == CORRECT:
            continue
        exs = examples[err]
        if not exs:
            continue
        print(f"\n--- Example(s) for '{err}' ---")
        for sent, tokens in exs:
            print("Sentence:", " ".join(w for w, _ in sent))
            for w, g, p in tokens:
                if g != p:
                    print(f"  {w}: gold={g} pred={p}")
            print("-" * 50)

if __name__ == "__main__":
    main()
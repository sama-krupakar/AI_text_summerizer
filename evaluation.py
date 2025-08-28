\
from typing import List, Dict
from rouge_score import rouge_scorer
import statistics


def evaluate_rouge(references: List[str], hypotheses: List[str]) -> Dict[str, float]:
    """
    Compute average ROUGE-1/2/L F1 using google/rouge-score.
    """
    assert len(references) == len(hypotheses), "refs and hyps must align"
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1 = []
    r2 = []
    rl = []
    for ref, hyp in zip(references, hypotheses):
        scores = scorer.score(ref, hyp)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rl.append(scores["rougeL"].fmeasure)
    return {
        "rouge1_f": statistics.mean(r1),
        "rouge2_f": statistics.mean(r2),
        "rougeL_f": statistics.mean(rl),
    }


if __name__ == "__main__":
    # tiny smoke example
    refs = ["The cat sat on the mat. It purred contentedly."]
    hyps = ["The cat sat on the mat and purred."]
    print(evaluate_rouge(refs, hyps))

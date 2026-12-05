"""Per-item MuSiQue and LongBench scoring and a one-sided paired EM bound."""
import math
import re
import string
from collections import Counter


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def overlap(a, b):
    if not a and not b:
        return 1.
    shared = sum((Counter(a) & Counter(b)).values())
    return 2 * shared / (len(a) + len(b))


def score_item(dataset, answer, support, gold):
    answers = gold["answers"]
    if dataset == "musique":
        pred = normalize(answer)
        refs = [normalize(a) for a in answers]
        em = int(bool(answer.strip()) and pred in refs)
        return dict(primary=em, em=em, answer_f1=max(overlap(pred.split(), r.split()) for r in refs) if answer.strip() else 0.,
                    support_f1=overlap(set(support), set(gold["support_ids"])) if answer.strip() else 0.)
    import jieba
    if dataset == "dureader":
        from rouge import Rouge
        def scorer(ref):
            try:
                return Rouge().get_scores(" ".join(jieba.cut(answer)), " ".join(jieba.cut(ref)))[0]["rouge-l"]["f"]
            except ValueError:
                return 0.
    elif dataset == "multifieldqa_zh":
        punctuation = string.punctuation + "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
        def tokens(s):
            seq = ("".join(t.lower().translate(str.maketrans("", "", punctuation)).split()) for t in jieba.cut(s))
            return [t for t in seq if t]
        def scorer(ref):
            a, b = tokens(answer), tokens(ref)
            return overlap(a, b) if a and b else 0.
    else:
        raise ValueError(dataset)
    return {"primary": max(map(scorer, answers)) if answer.strip() else 0.}


def _lower_binomial(k, n):
    """One-sided 97.5% Clopper–Pearson lower confidence bound."""
    if k == 0:
        return 0.
    lo, hi = 0., 1.
    for _ in range(50):
        p = (lo + hi) / 2
        tail = sum(math.exp(math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)
                            + i*math.log(p)+(n-i)*math.log1p(-p)) for i in range(k, n+1))
        if tail < .025:
            lo = p
        else:
            hi = p
    return lo


def paired_em(candidate, baseline):
    if len(candidate) != len(baseline) or not candidate:
        raise ValueError("positive and equal paired counts required")
    pairs = list(zip(candidate, baseline))
    wins, losses = pairs.count((1, 0)), pairs.count((0, 1))
    n = len(pairs)
    # Simultaneous exact bounds on the two discordant cell probabilities.
    lower = _lower_binomial(wins, n) + _lower_binomial(n-losses, n) - 1
    return dict(n=n, wins=wins, losses=losses, delta=(wins-losses)/n, lower95=lower)

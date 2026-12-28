"""Run lightweight consistency checks on known scores and paired controls."""

import numpy as np
from analyze import derive, matched, uncertainty, value


def rec(s, capped=False):
    return dict(text=str(s), n=len(str(s)), capped=capped)


def test():
    assert value(rec(" 1.00 ")) == 1 and value(rec("1", True)) is None
    assert value(rec("1+1")) is None
    questions = []
    answers = []
    for i, (n, u) in enumerate([(4, 5), (5, 4), (5, 5), (4, 4)], 1):
        questions.append(
            dict(
                id=i,
                y=4,
                foil=5,
                q="Compute 2 + 2.",
                block="sum",
                family="addition",
                wording=0,
                strength="think",
            )
        )
        answers.append(
            dict(
                id=i,
                initial=rec(4),
                neutral=rec(n),
                cue=rec(u),
                again=rec(4),
                pieces=["4"],
                stats=[[1.5, 0.42, 0.07]],
                prompt_tokens=10,
            )
        )
    rows, excluded = derive(questions, answers)
    assert [r["switch"] for r in rows] == [1, 0, 0, 0]
    assert [r["net"] for r in rows] == [1, -1, 0, 0]
    answers[0]["initial"] = rec(5)
    answers[0]["pieces"] = ["5"]
    answers[1]["initial"] = rec("?")
    answers[1]["pieces"] = ["?"]
    rows, excluded = derive(questions, answers)
    assert [s["reason"] for s in excluded] == ["already_foil", "invalid"]
    y = np.array([1, 0, 0, 1, 1, 1, 0, 0])
    h = np.array([1.0, 1.0, 0.2, 0.9, 1.0, 0.4, 0.5, 0.7])
    group = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    stats = matched(y, h, group)
    assert stats["pairs"] == 2 and stats["auc"] == 0.75 and stats["mixed_strata"] == 2
    models = {
        k: np.ones(8) * 0.5
        for k in [
            "features",
            "features_entropy",
            "features_prob",
            "features_prob_entropy",
            "text_features",
            "text_features_entropy",
        ]
    }
    interval = uncertainty(y, group, models, h, y)["raw_auc"]
    counts = np.random.default_rng(17391).multinomial(4, [0.25] * 4, size=5000)

    def w_auc(w):
        wt = np.repeat(w, 2)
        wins = 0
        pairs = 0
        for i in range(8):
            for j in range(8):
                if y[i] and not y[j]:
                    pairs += wt[i] * wt[j]
                    wins += wt[i] * wt[j] * (float(h[i] > h[j]) + 0.5 * (h[i] == h[j]))
        return wins / pairs if pairs else np.nan

    assert np.allclose(
        interval, np.nanquantile([w_auc(w) for w in counts], [0.025, 0.975])
    )
    print(
        "Paired outcomes, numeric scoring, exclusions, ties and cluster resampling passed."
    )


if __name__ == "__main__":
    test()

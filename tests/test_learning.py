"""No remote model IDs or network access are needed by these tests."""

import json
import math

import pytest

from ranklens_lab import learning, neural

PAIRS = [
    {
        "query": "install torch 2.2",
        "positive": "Install torch 2.2",
        "negative": "install torch 2.1",
    },
    {
        "query": "学习率过大",
        "positive": "学习率过大导致震荡",
        "negative": "学习率过小导致收敛缓慢",
    },
]


def test_linear_reproducible_and_portable(tmp_path):
    model = tmp_path / "sub" / "model.json"
    stats = learning.train(PAIRS, model)
    other = tmp_path / "clone.json"
    learning.train(PAIRS, other)
    assert model.read_bytes() == other.read_bytes()
    assert stats["final_loss"] < stats["initial_loss"]
    scorer = learning.load_scorer(model)
    assert scorer([]) == []
    for row in PAIRS:
        pos, neg = scorer([(row["query"], row[k]) for k in ("positive", "negative")])
        assert pos > neg
    assert all(math.isfinite(v) for v in scorer([("", ""), ("?", "？")]))


def test_soft_targets_correctly_aligned(tmp_path):
    def opposite_teacher(pairs):
        return [-10 if i % 2 == 0 else 10 for i in range(len(pairs))]

    model = tmp_path / "distill.json"
    stats = learning.train(PAIRS, model, teacher=opposite_teacher, teacher_weight=1.0)
    assert stats["distilled"] is True
    assert stats["train_pair_accuracy"] == 0.0
    with pytest.raises(ValueError, match="teacher"):
        learning.train(PAIRS, model, teacher=lambda pairs: [0.0])


@pytest.mark.parametrize("bad", [None, "0", True, float("inf"), float("nan")])
def test_corrupt_model_rejected(tmp_path, bad):
    path = tmp_path / "model.json"
    learning.train(PAIRS, path)
    payload = json.loads(path.read_text(encoding="utf8"))
    payload["weights"]["term_coverage"] = bad
    path.write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(ValueError, match="invalid weight"):
        learning.load_scorer(path)


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [{"query": "missing fields"}],
        [{"query": 1, "positive": "a", "negative": "b"}],
        [{"query": "q", "positive": "a", "negative": " a "}],
        [dict(PAIRS[0], positive_id="same", negative_id="same")],
    ],
)
def test_invalid_examples_early_error(tmp_path, pairs):
    with pytest.raises(ValueError):
        learning.train(pairs, tmp_path / "model.json")
    with pytest.raises(ValueError):
        neural.train(pairs, tmp_path / "student", base_model=tmp_path / "does-not-exist")


@pytest.mark.parametrize(
    "kwargs",
    [{"epochs": 0}, {"l2": -1.0}, {"learning_rate": 0}, {"temperature": 0}, {"teacher_weight": 2}],
)
def test_invalid_params(tmp_path, kwargs):
    with pytest.raises(ValueError):
        learning.train(PAIRS, tmp_path / "model.json", **kwargs)


def test_neural_refuses_to_overwrite(tmp_path):
    (tmp_path / "file").touch()
    with pytest.raises(ValueError, match="empty model directory"):
        neural.train(PAIRS, tmp_path, base_model=tmp_path)


def test_tiny_transformer_offline(tmp_path):
    pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    base = tmp_path / "bare-encoder"
    base.mkdir()
    vocab = base / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ninstall\ntorch\n.\n1\n2\n学\n习\n率\n过\n大\n小\n",
        encoding="utf8",
    )
    tokenizer = hf.BertTokenizerFast(vocab_file=str(vocab))
    tokenizer.save_pretrained(base)
    config = hf.BertConfig(
        vocab_size=len(tokenizer),
        num_hidden_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=32,
    )
    hf.BertModel(config).save_pretrained(base)
    with pytest.raises(ValueError, match="trained parameters"):
        neural.load_scorer(base, device="cpu", max_length=24)
    student = tmp_path / "student"
    result = neural.train(
        PAIRS,
        student,
        base_model=base,
        max_length=24,
        device="cpu",
        batch_size=1,
        teacher=lambda inputs: [0.0] * len(inputs),
    )
    assert result["distilled"] and math.isfinite(result["last_epoch_loss"])
    scorer = neural.load_scorer(student, device="cpu", batch_size=1)
    pairs = [("install torch", "torch 2.1"), ("学习", "率" * 100)]
    assert scorer([]) == []
    assert len(scorer(pairs)) == 2
    assert scorer(pairs) == pytest.approx(list(reversed(scorer(pairs[::-1]))))
    with pytest.raises(ValueError, match="max_length"):
        neural.load_scorer(student, max_length=1000)

"""Compares with the tokenizer of the transformers package. Needs the original model in data/."""
import pytest
from transformers import AutoTokenizer

from text import MODEL, Text

pytestmark = pytest.mark.skipif(not (MODEL / "tokenizer.json").exists(), reason="no model: make setup")

SAMPLES = [
    "The capital of France is", "Où est la bibliothèque ? Ça coûte 12,50 €.", "Zürich: Grüße aus der Schweiz!",
    "北京是中国的首都。", "日本語のテキストと、カタカナ。", "Привет, как дела?", "مرحبا بالعالم", "नमस्ते दुनिया", "👩‍👩‍👧 🎉🇨🇭",
    "def f(x):\n\treturn x ** 2  # square\n\n\n", "  leading and   inner spaces  ", "1234567890 3.14159 1e-9",
    "e\u0301 and é", "<think>\nno\n</think>", "I'LL don't we've", "",
]
CHATS = [
    [dict(role="user", content="What is 2 + 2?")],
    [dict(role="system", content="Be brief."), dict(role="user", content="Hi"),
     dict(role="assistant", content="Hello!"), dict(role="user", content="Et en français ? 🎉")],
    [dict(role="user", content="a"), dict(role="assistant", content="<think>\nhm\n</think>\n\nb"), dict(role="user", content="c")],
]


@pytest.fixture(scope="module")
def ours():
    return Text()


@pytest.fixture(scope="module")
def reference():
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.mark.parametrize("sample", SAMPLES)
def test_tokens_are_the_same_and_turn_back_into_text(ours, reference, sample):
    tokens = ours.tokens(sample)
    assert tokens == reference(sample).input_ids
    piece = ours.stream()
    assert "".join(map(piece, tokens)) == reference.decode(tokens)


@pytest.mark.parametrize("messages", CHATS)
@pytest.mark.parametrize("thinking", [True, False])
def test_chats_are_the_same(ours, reference, messages, thinking):
    expected = reference.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    assert ours.chat(messages, thinking) == reference(expected).input_ids


def test_special_tokens_stop_the_answer_and_are_not_shown(ours, reference):
    assert ours.stop_tokens == {reference.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    piece = ours.stream()
    assert piece(ours.tokens("<|im_end|>")[0]) == ""

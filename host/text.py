"""Text to tokens and back, and the chat format, from the files that come with Qwen3."""
import json

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from chip import ROOT

MODEL = ROOT / "data" / "qwen3-1.7b"


class Text:
    def __init__(self, folder=MODEL):
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.stop_tokens = set(json.loads((folder / "generation_config.json").read_text())["eos_token_id"])
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        environment.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)
        self.template = environment.from_string(json.loads((folder / "tokenizer_config.json").read_text())["chat_template"])

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def chat(self, messages, thinking=True):
        """The whole conversation as the model expects it, up to where its answer starts."""
        return self.tokens(self.template.render(messages=messages, add_generation_prompt=True, enable_thinking=thinking))

    def stream(self):
        """A function that returns the new text for each token: nothing while a character is incomplete."""
        stream = DecodeStream(skip_special_tokens=True)
        return lambda token: stream.step(self.tokenizer, token) or ""

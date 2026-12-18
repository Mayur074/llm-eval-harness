"""Local Hugging Face transformers client, for small open models on CPU or a free GPU.

transformers and torch are optional (`pip install -e ".[hf]"`) and imported only
when the client is built, so the rest of the harness stays light.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from .base import Completion, GenerationParams, ModelClient
from .errors import ConfigError

log = logging.getLogger(__name__)


def generate_kwargs(params: GenerationParams, pad_token_id: int | None) -> dict[str, Any]:
    """Translate GenerationParams into model.generate() keyword arguments.

    temperature=0 means greedy decoding. transformers warns (and some versions
    error) if you pass temperature=0 with do_sample=True, so sampling knobs are
    only sent when actually sampling.
    """
    kwargs: dict[str, Any] = {"max_new_tokens": params.max_tokens, "pad_token_id": pad_token_id}
    if params.temperature == 0.0:
        kwargs["do_sample"] = False
    else:
        kwargs.update(do_sample=True, temperature=params.temperature, top_p=params.top_p)
    return kwargs


def truncate_at_stop(text: str, stop: tuple[str, ...]) -> tuple[str, bool]:
    """Cut text at the earliest stop sequence. Returns (text, stopped)."""
    cut = min((i for s in stop if s and (i := text.find(s)) != -1), default=-1)
    return (text[:cut], True) if cut != -1 else (text, False)


class HuggingFaceClient(ModelClient):
    """Runs a causal LM locally with model.generate().

    Uses the tokenizer's chat template when it has one, so instruct models get
    the prompt format they were trained on. Generation is serialized with a lock
    because a single model instance is not safe to call from several threads,
    and `max_concurrency = 1` tells the runner not to start calls that would only queue on it.
    """

    max_concurrency = 1

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cpu",
        tokenizer: Any = None,
        model: Any = None,
        seed_fn: Callable[[int], None] | None = None,
    ):
        self.model_id = model_id
        self.name = f"hf:{model_id}"
        self._lock = threading.Lock()
        if tokenizer is None or model is None:
            tokenizer, model, seed_fn = _load(model_id, device)
        self._tokenizer = tokenizer
        self._model = model
        self._seed_fn = seed_fn

    def _format(self, prompt: str) -> str:
        if getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        return prompt

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        params = params or GenerationParams()
        text_in = self._format(prompt)
        with self._lock:
            if params.seed is not None:
                if self._seed_fn is None:
                    raise ConfigError("seed requested but no seed function is available")
                self._seed_fn(params.seed)
            inputs = self._tokenizer(text_in, return_tensors="pt").to(self._model.device)
            n_in = inputs["input_ids"].shape[-1]
            output = self._model.generate(**inputs, **generate_kwargs(params, self._tokenizer.pad_token_id))
        new_tokens = output[0][n_in:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        text, stopped = truncate_at_stop(text, params.stop)
        finish = "stop" if stopped or len(new_tokens) < params.max_tokens else "length"
        return Completion(text=text, input_tokens=int(n_in), output_tokens=len(new_tokens), finish_reason=finish)


def _load(model_id: str, device: str) -> tuple[Any, Any, Callable[[int], None]]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    except ImportError as e:
        raise ConfigError('the hf backend needs transformers and torch: pip install -e ".[hf]"') from e
    log.info("loading %s on %s", model_id, device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()
    return tokenizer, model, set_seed

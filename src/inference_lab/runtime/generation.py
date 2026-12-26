"""Translate Transformers generation into counted streaming events."""

from collections.abc import Callable
from typing import Literal

from inference_lab.contracts import (
    Failure, GenerationError, GenerationEvent, GenerationFinished, PreparedPrompt, TextDelta, Usage,
)


def generate_tokens(
    torch,
    transformers,
    model,
    tokenizer,
    prompt: PreparedPrompt,
    max_tokens: int,
    device: str,
    is_cancelled: Callable[[], bool],
    publish: Callable[[GenerationEvent], None],
) -> GenerationFinished:
    class StopWhenCancelled(transformers.StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full(
                (input_ids.shape[0],), is_cancelled(),
                device=input_ids.device, dtype=torch.bool,
            )

    class CountedTextStreamer(transformers.TextStreamer):
        def __init__(self):
            super().__init__(
                tokenizer, skip_prompt=True, skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            self.token_ids: list[int] = []
            self._prompt_pending = True
            self._published_tokens = 0

        def put(self, value):
            # Transformers sends the original prompt before sending generated tokens.
            if self._prompt_pending:
                self._prompt_pending = False
            else:
                self.token_ids.extend(value.reshape(-1).tolist())
            super().put(value)

        def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
            count = len(self.token_ids)
            if text or count != self._published_tokens:
                publish(TextDelta(text, count))
                self._published_tokens = count

    streamer = CountedTextStreamer()
    eos = model.generation_config.eos_token_id
    eos_ids = (eos,) if isinstance(eos, int) else tuple(eos or ())
    pad = model.generation_config.pad_token_id
    if pad is None and eos_ids:
        pad = eos_ids[0]
    generation_config = transformers.GenerationConfig(
        max_new_tokens=max_tokens, do_sample=False, num_beams=1, use_cache=True,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=eos, pad_token_id=pad, return_dict_in_generate=False,
    )

    input_ids = torch.tensor(
        [prompt.token_ids], device=device, dtype=torch.long,
    )
    with torch.inference_mode():
        result = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            generation_config=generation_config,
            use_model_defaults=False,
            streamer=streamer,
            stopping_criteria=transformers.StoppingCriteriaList([StopWhenCancelled()]),
        )
    tokens = result[0, prompt.prompt_tokens:].tolist()
    if is_cancelled():
        raise GenerationError(Failure.CANCELLED)
    if tokens != streamer.token_ids:
        raise GenerationError(Failure.BACKEND)
    reason: Literal["stop", "length"] = "stop" if tokens and tokens[-1] in eos_ids else "length"
    if len(tokens) > max_tokens or (reason == "length" and len(tokens) != max_tokens):
        raise GenerationError(Failure.BACKEND)
    return GenerationFinished(reason, Usage(prompt.prompt_tokens, len(tokens)))

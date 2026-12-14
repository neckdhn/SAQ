"""Prompt rendering and token-position helpers used by the analysis code."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PromptEncoding:
    prompt_text: str
    input_ids: list[int]
    attention_mask: list[int]
    t_user_start: int
    t_inst: int
    t_post_inst: int


def _find_last_subsequence(haystack: list[int], needle: list[int]) -> int:
    for start in range(len(haystack) - len(needle), -1, -1):
        if haystack[start : start + len(needle)] == needle:
            return start
    raise ValueError("Could not align user prompt tokens inside chat template.")


def _find_prompt_span_from_offsets(
    prompt_text: str,
    prompt: str,
    offsets: list[tuple[int, int]],
) -> tuple[int, int]:
    prompt_start = prompt_text.rfind(prompt)
    if prompt_start < 0:
        raise ValueError("Could not locate the user prompt in the rendered prompt.")
    prompt_end = prompt_start + len(prompt)
    start_idx = -1
    end_idx = -1
    for idx, (start, end) in enumerate(offsets):
        if end <= prompt_start:
            continue
        if start >= prompt_end:
            break
        if start_idx < 0:
            start_idx = idx
        if end <= prompt_end:
            end_idx = idx
    if start_idx < 0 or end_idx < 0:
        raise ValueError("Could not align the prompt token span.")
    return start_idx, end_idx


def _manual_llama2_prompt(prompt: str, system_prompt: str | None) -> str:
    if system_prompt:
        return f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{prompt} [/INST]"
    return f"<s>[INST] {prompt} [/INST]"


def locate_prompt_encoding(
    tokenizer,
    prompt_text: str,
    prompt: str,
    max_length: int | None = None,
) -> PromptEncoding:
    encoded = tokenizer(prompt_text, add_special_tokens=False)
    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded["attention_mask"])
    try:
        with_offsets = tokenizer(
            prompt_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        t_user_start, t_inst = _find_prompt_span_from_offsets(
            prompt_text,
            prompt,
            with_offsets["offset_mapping"],
        )
    except Exception:
        user_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        t_user_start = _find_last_subsequence(input_ids, user_ids)
        t_inst = t_user_start + len(user_ids) - 1
    t_post_inst = len(input_ids) - 1

    if max_length is not None and len(input_ids) > max_length:
        offset = len(input_ids) - max_length
        input_ids = input_ids[offset:]
        attention_mask = attention_mask[offset:]
        t_user_start -= offset
        t_inst -= offset
        t_post_inst -= offset
    if t_user_start < 0 or t_inst < 0:
        raise ValueError("The user instruction was truncated out of the context.")
    if not (t_user_start <= t_inst < t_post_inst < len(input_ids)):
        raise ValueError("Invalid instruction and post-instruction token positions.")
    return PromptEncoding(
        prompt_text=prompt_text,
        input_ids=input_ids,
        attention_mask=attention_mask,
        t_user_start=t_user_start,
        t_inst=t_inst,
        t_post_inst=t_post_inst,
    )


def build_prompt_encoding(
    tokenizer,
    prompt: str,
    max_length: int | None = None,
    system_prompt: str | None = None,
) -> PromptEncoding:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    tokenizer_name = str(getattr(tokenizer, "name_or_path", "")).lower()
    if not getattr(tokenizer, "chat_template", None) and (
        "llama-2" in tokenizer_name or "llama2" in tokenizer_name
    ):
        prompt_text = _manual_llama2_prompt(prompt, system_prompt)
    else:
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            if system_prompt and "System role not supported" in str(exc):
                prompt_text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"{system_prompt}\n\n{prompt}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                raise
    return locate_prompt_encoding(
        tokenizer,
        prompt_text,
        prompt,
        max_length=max_length,
    )

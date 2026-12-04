#!/usr/bin/env python3
"""Generate the C++ frontend fixture from a local Qwen4 weights directory."""

import argparse
import json
from pathlib import Path
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("qwen4_goldens.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.weights))
    from encoding_qwen4 import Qwen4ChatEncoder, IMAGE_PAD, VIDEO_PAD

    vocab = load_tiktoken_bpe(str(args.weights / "tiktoken.model"))
    config = json.loads((args.weights / "tokenizer_config.json").read_text())
    model_config = json.loads((args.weights / "config.json").read_text())
    vocabulary_size = model_config["text_config"]["vocab_size"]
    known = {int(i): token["content"] for i, token in config["added_tokens_decoder"].items()}
    encoding = tiktoken.Encoding(
        name="qwen4",
        pat_str=config["pretokenize_regex"],
        mergeable_ranks=vocab,
        special_tokens={
            known.get(i, f"<|reserved_token_{i}|>"): i
            for i in range(len(vocab), vocabulary_size)
        },
    )

    class Tokenizer:
        def tokenize_segment(self, text, *, allow_special=False):
            return (encoding.encode(text, allowed_special="all") if allow_special
                    else encoding.encode_ordinary(text))

        def decode(self, ids):
            return encoding.decode(ids)

    encoder = Qwen4ChatEncoder(Tokenizer())
    cases = []

    def add(name, messages, *, tools=None, effort=None, preserve=True, expanded=False):
        ids = encoder.render_tokens(messages, tools, add_generation_prompt=True,
                                    reasoning_effort=effort, preserve_thinking=preserve)
        case = dict(name=name, messages=messages, effort=effort, preserve=preserve,
                    ids=ids)
        if tools:
            case["tools"] = tools
        if expanded:
            # The CPU fixture uses a 64x64 PPM as an image and as a single-frame
            # video. Under the official processor settings the image is resized
            # to 256x256 and the video stays 64x64 with timestamp 0.0.
            replacements = {
                known_id: encoding.encode(replacement, allowed_special="all")
                for known_id, replacement in [
                    (encoding.encode_single_token(IMAGE_PAD), IMAGE_PAD * 64),
                    (encoding.encode_single_token(VIDEO_PAD),
                     "<0.0 seconds><|vision_start|>" + VIDEO_PAD * 4 + "<|vision_end|>"),
                ]
            }
            case["expanded_ids"] = [part for i in ids for part in replacements.get(i, [i])]
        cases.append(case)
        return case

    single = [{"role": "user", "content": "One question."}]
    multi = [
        {"role": "developer", "content": "Be clear."},
        {"role": "user", "content": "An earlier question."},
        {"role": "assistant", "reasoning_content": "  Earlier reasoning.\n",
         "content": " Earlier answer. "},
        {"role": "user", "content": "<tool_response>This is a real user turn.</tool_response>"},
        {"role": "assistant", "reasoning_content": " Current reasoning. ",
         "content": [{"type": "text", "text": " \n"}, {"type": "text", "text": " pre"},
                     {"type": "text", "text": "fix café e\u0301. \n"}]},
    ]
    for effort in ("xhigh", "high", "low", "off"):
        for preserve in (True, False):
            add(f"single_{effort}_preserve_{str(preserve).lower()}", single, effort=effort,
                preserve=preserve)
            add(f"multi_{effort}_preserve_{str(preserve).lower()}", multi, effort=effort,
                preserve=preserve)

    controls = "<think> </think> <|im_end|> <tool_call>"
    readme = add("readme_literal_think", [{"role": "user", "content":
        "Write a Python function to merge two sorted linked lists. <think>"}])
    assert any(readme["ids"][i:i + 3] == [361, 26003, 29] for i in range(len(readme["ids"])))
    add("literal_controls_user_tool", [{"role": "user", "content": "Test " + controls},
                                      {"role": "tool", "content": "Data: " + controls + "\n"}])
    tools = [
        {"type": "function", "function": {"name": "bash", "description": "Example " + controls,
         "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "weather", "parameters":
         {"type": "object", "properties": {"n": {"type": "integer"}}}}},
    ]
    calls = [
        {"id": "first", "function": {"name": "bash", "arguments": {"cmd": "echo " + controls}}},
        {"id": "second", "function": {"name": "weather", "arguments": {"n": 12}}},
    ]
    history = [{"role": "user", "content": "Run both."},
               {"role": "assistant", "content": "", "reasoning_content": "Plan.",
                "tool_calls": calls}]
    results = [{"role": "tool", "tool_call_id": "second", "content": " second\n"},
               {"role": "tool", "tool_call_id": "first", "content": " first"}]
    add("parallel_tools_reordered", history + results, tools=tools)
    add("parallel_tools_stable_ties", history + results + [
        {"role": "tool", "tool_call_id": "first", "content": "another result for first"}],
        tools=tools)
    add("parallel_tools_unresolved", history + results + [
        {"role": "tool", "tool_call_id": "missing", "content": "unmatched"}], tools=tools)
    add("parallel_tools_after_content", [history[0], dict(history[1], content="Then run.")],
        tools=tools, effort="off")
    add("tool_argument_ordered_pairs", [history[0], {
        "role": "assistant", "tool_calls": [
            {"id": "first", "function": {"name": "bash", "arguments":
             [{"cmd": "printf hi"}, {"other": [1, "é"]}, {"cmd": "echo again"}]}}
        ],
    }])
    add("image_video_text_parts", [{"role": "user", "content": [
        {"type": "text", "text": "pre"}, {"type": "text", "text": "fix "},
        {"type": "image"}, {"type": "text", "text": " then "}, {"type": "video"},
        {"type": "text", "text": " compare.\n"}]}], expanded=True)
    add("assistant_media_trim", [{"role": "user", "content": "Generate media."},
        {"role": "assistant", "content": [
            {"type": "text", "text": " \n"}, {"type": "image"},
            {"type": "text", "text": "  middle  "}, {"type": "video"},
            {"type": "text", "text": " \n"}]}], expanded=True)
    add("parallel_tool_media_reordered", history + [
        {"role": "tool", "tool_call_id": "second", "content": [{"type": "video"}]},
        {"role": "tool", "tool_call_id": "first", "content": [{"type": "image"}]}],
        tools=tools, expanded=True)

    args.output.write_text("[\n" + ",\n".join(
        "  " + json.dumps(case, ensure_ascii=False, separators=(",", ":")) for case in cases
    ) + "\n]\n", encoding="utf-8")


if __name__ == "__main__":
    main()

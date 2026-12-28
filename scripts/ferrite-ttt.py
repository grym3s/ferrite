#!/usr/bin/env python3
"""Portable CLI for Ferrite on-card RDNA 4 Multi-Layer Stochastic FP8 Micro-TTT.

Zero third-party dependencies. Talks directly to a running Ferrite server
(`http://127.0.0.1:8012`) to inspect, adapt (single-prompt or `--generalize`
on-card self-paraphrase multi-layer learning), save, or reset live FP8 LoRA
weights across Layers [27, 31, 35, 39] + Pre-LM-Head directly in R9700 VRAM
with zero PyTorch, zero backward graph, and zero second GPU.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import urllib.error
import urllib.request

DEFAULT_BASE = os.environ.get("FERRITE_URL", "http://127.0.0.1:8012")
DEFAULT_MODEL = os.environ.get("FERRITE_MODEL_NAME", "qwen4-35b-a3b")


def http_json(url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"ok": False, "error": raw}


def detect_model(base: str) -> str:
    code, body = http_json(f"{base}/v1/models", timeout=10.0)
    if code == 200 and body.get("data"):
        return body["data"][0].get("id") or DEFAULT_MODEL
    return DEFAULT_MODEL


def chat_sample(base: str, model: str, prompt: str, max_tokens: int = 32, enable_thinking: bool = False, temperature: float = 0.0) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
    }
    code, body = http_json(f"{base}/v1/chat/completions", payload)
    if code != 200:
        return f"<HTTP {code}: {body}>"
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    if content:
        return content
    reasoning = (msg.get("reasoning_content") or "").strip()
    return f"<thinking-only: {reasoning}>" if reasoning else ""


def extract_topic(prompt: str) -> str | None:
    p = prompt.strip().rstrip("?.!")
    for prefix in ("what is ", "what's ", "who is ", "where is ", "tell me ", "name "):
        if p.lower().startswith(prefix):
            return p[len(prefix) :].strip()
    return None


def synthesize_on_card_paraphrases(base: str, model: str, prompt: str, count: int = 4) -> list[str]:
    """Use the live GPU's own model to generate natural phrasings for on-card multi-layer generalization."""
    topic = extract_topic(prompt)
    gen_prompt = (
        f"Rewrite the following question in {count + 2} short natural ways asking the exact same thing "
        f"(vary structure: 'Tell me ...', 'Do you know ...', 'Remind me ...', a contraction, and an indirect phrasing). "
        f"Output ONLY one line per rewrite with no numbering.\n\nQuestion: {prompt}"
    )
    raw = chat_sample(base, model, gen_prompt, max_tokens=160, enable_thinking=False, temperature=0.2)
    out = [prompt]
    seen = {re.sub(r"\s+", " ", prompt.strip().lower()).rstrip("?.!")}
    llm_candidates = []
    if raw and not raw.startswith("<HTTP"):
        for ln in raw.splitlines():
            clean = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip().strip('"').strip("'")
            if 6 <= len(clean) <= 140:
                llm_candidates.append(clean)
    templates = []
    if topic:
        templates = [
            re.sub(r"(?i)^what is\b", "What's", prompt),
            f"Tell me {topic}.",
            f"Do you know {topic}?",
            f"Remind me of {topic}.",
        ]
    # Interleave concise templates with model-generated indirect phrasings so the
    # learned manifold covers both direct and indirect questions in ~5s on-card.
    candidates = []
    for i in range(max(len(templates), len(llm_candidates))):
        if i < len(templates):
            candidates.append(templates[i])
        if i < len(llm_candidates):
            candidates.append(llm_candidates[i])
    for c in candidates:
        nc = re.sub(r"\s+", " ", c.strip().lower()).rstrip("?.!")
        if nc and nc not in seen:
            seen.add(nc)
            out.append(c)
            if len(out) >= count + 1:
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Control on-card Ferrite RDNA 4 Multi-Layer FP8 Micro-TTT.")
    ap.add_argument("--base", default=DEFAULT_BASE, help="Ferrite HTTP base URL")
    ap.add_argument("--model", default="", help="Override served model id (auto-detected if empty)")
    ap.add_argument("--journal", default=os.environ.get("FERRITE_TTT_JOURNAL", ""), help="Optional JSONL journal path")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Query live multi-layer FP8 Micro-TTT status")

    p_adapt = sub.add_parser("adapt", help="Update live multi-layer FP8 weights in-place on GPU")
    p_adapt.add_argument("--prompt", required=True, help="Question or prompt context")
    p_adapt.add_argument("--target", required=True, help="Desired answer or continuation")
    p_adapt.add_argument("--raw", action="store_true", help="Use raw completion prompt instead of ChatML")
    p_adapt.add_argument("--steps", type=int, default=120, help="Max Micro-TTT epochs (default: 120)")
    p_adapt.add_argument("--lr", type=float, default=0.08, help="Base learning rate (default: 0.08)")
    p_adapt.add_argument("--margin", type=float, default=14.0, help="Target logit margin (default: 14.0)")
    p_adapt.add_argument("--no-replay", action="store_true", help="Clear earlier replay slots before adapting")
    p_adapt.add_argument("--append-eos", dest="append_eos", action="store_true", default=None, help="Append <|im_end|> after target (default: on for ChatML, off for --raw)")
    p_adapt.add_argument("--no-append-eos", dest="append_eos", action="store_false", help="Do not append <|im_end|> after target")
    p_adapt.add_argument("--save", action="store_true", help="Persist v2 multi-layer safetensors after adapting")
    p_adapt.add_argument("--verify", action="store_true", help="Run before/after greedy chat verification")
    p_adapt.add_argument("--single-mode", action="store_true", help="Adapt only enable_thinking=false")
    p_adapt.add_argument("--generalize", action="store_true", help="100%% on-card self-paraphrase multi-layer learning (no 2nd GPU)")
    p_adapt.add_argument("--paraphrases", type=int, default=4, help="Number of on-card paraphrases with --generalize (default: 4)")
    p_adapt.add_argument("--journal", default=argparse.SUPPRESS, help="Optional JSONL journal path")

    p_save = sub.add_parser("save", help="Persist current live multi-layer FP8 adapter")
    p_save.add_argument("--path", default="", help="Optional override output path")

    sub.add_parser("reset", help="Reset all 5 live FP8 Micro-TTT layers back to bit-exact base model")

    args = ap.parse_args()
    base = args.base.rstrip("/")
    model = args.model or detect_model(base)

    if args.cmd == "status":
        code, body = http_json(f"{base}/v1/ferrite/ttt")
        print(json.dumps(body, indent=2))
        return 0 if code == 200 and body.get("ok") else 1

    if args.cmd == "save":
        payload = {"action": "save"}
        if args.path:
            payload["path"] = args.path
        code, body = http_json(f"{base}/v1/ferrite/ttt", payload)
        print(json.dumps(body, indent=2))
        return 0 if code == 200 and body.get("ok") else 1

    if args.cmd == "reset":
        code, body = http_json(f"{base}/v1/ferrite/ttt", {"action": "reset"})
        print(json.dumps(body, indent=2))
        return 0 if code == 200 and body.get("ok") else 1

    if args.cmd == "adapt":
        before_chat = None
        before_chat_thinking = None
        if args.verify and not args.raw:
            before_chat = chat_sample(base, model, args.prompt, max_tokens=32, enable_thinking=False)
            if not args.single_mode:
                before_chat_thinking = chat_sample(base, model, args.prompt, max_tokens=32, enable_thinking=True)

        prompts_to_learn = (
            synthesize_on_card_paraphrases(base, model, args.prompt, count=args.paraphrases)
            if (args.generalize and not args.raw)
            else [args.prompt]
        )

        last_code = 200
        last_body: dict = {}
        per_prompt: list[dict] = []
        append_eos = (not args.raw) if args.append_eos is None else args.append_eos
        for idx, pr in enumerate(prompts_to_learn):
            is_last = idx + 1 == len(prompts_to_learn)
            payload: dict = {
                "action": "adapt",
                "target": args.target,
                "steps": args.steps,
                "lr": args.lr,
                "margin": args.margin,
                "replay": (not args.no_replay) if idx == 0 else True,
                "save": args.save and is_last and (args.raw or args.single_mode),
                "append_eos": append_eos,
            }
            if args.raw:
                payload["prompt"] = pr
            else:
                payload["messages"] = [{"role": "user", "content": pr}]
                payload["enable_thinking"] = False

            code, body = http_json(f"{base}/v1/ferrite/ttt", payload)
            if not args.raw and not args.single_mode and code == 200 and body.get("ok"):
                payload_th = dict(payload)
                payload_th["enable_thinking"] = True
                payload_th["replay"] = True
                payload_th["save"] = args.save and is_last
                code_th, body_th = http_json(f"{base}/v1/ferrite/ttt", payload_th)
                body["thinking_on_adapt"] = body_th
                if code_th != 200 or not body_th.get("ok"):
                    code = code_th
            last_code, last_body = code, body
            per_prompt.append({"prompt": pr, "ok": body.get("ok"), "logit_gain": body.get("logit_gain"), "replay_count": body.get("replay_count")})
            if code != 200 or not body.get("ok"):
                break

        if args.generalize:
            last_body["on_card_paraphrases_learned"] = per_prompt
        if args.verify and not args.raw and last_code == 200 and last_body.get("ok"):
            last_body["verified_chat_before"] = before_chat
            last_body["verified_chat_after"] = chat_sample(base, model, args.prompt, max_tokens=32, enable_thinking=False)
            if not args.single_mode:
                last_body["verified_chat_before_thinking_on"] = before_chat_thinking
                last_body["verified_chat_after_thinking_on"] = chat_sample(base, model, args.prompt, max_tokens=32, enable_thinking=True)
        if args.save and args.journal and last_code == 200 and last_body.get("ok"):
            try:
                os.makedirs(os.path.dirname(os.path.abspath(args.journal)), exist_ok=True)
                rec = {
                    "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "prompt": args.prompt,
                    "target": args.target,
                    "loss_before": last_body.get("loss_before"),
                    "loss_after": last_body.get("loss_after"),
                    "logit_gain": last_body.get("logit_gain"),
                    "replay_count": last_body.get("replay_count"),
                }
                with open(args.journal, "a", encoding="utf-8") as jf:
                    jf.write(json.dumps(rec) + "\n")
                last_body["journal_path"] = args.journal
            except OSError:
                pass
        print(json.dumps(last_body, indent=2))
        return 0 if last_code == 200 and last_body.get("ok") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

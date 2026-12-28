#!/usr/bin/env python3
"""Regression checks for Ferrite on-card paraphrase selection."""

import importlib.util
import pathlib


REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "ferrite-ttt.py"
SPEC = importlib.util.spec_from_file_location("ferrite_ttt", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_templates_precede_llm_candidates():
    MODULE.chat_sample = lambda *args, **kwargs: "\n".join(
        [
            "What is the hangar Z9 unlock code?",
            "Tell me what the hangar Z9 unlock code is.",
            "Do you know the hangar Z9 unlock code?",
            "Remind me of the hangar Z9 unlock code.",
        ]
    )
    result = MODULE.synthesize_on_card_paraphrases(
        "unused",
        "unused",
        "What is the hangar Z9 unlock code?",
        count=4,
    )
    assert result == [
        "What is the hangar Z9 unlock code?",
        "What's the hangar Z9 unlock code?",
        "Tell me the hangar Z9 unlock code.",
        "Do you know the hangar Z9 unlock code?",
        "Remind me of the hangar Z9 unlock code.",
    ]


if __name__ == "__main__":
    test_templates_precede_llm_candidates()
    print("PARAPHRASE_REGRESSION=PASS")
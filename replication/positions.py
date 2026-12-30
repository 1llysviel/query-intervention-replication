"""Fixed template components. No generated list, prompt, random sample or study results."""

SITES = ((7, 5), (5, 7), (6, 4), (4, 6))
WORDS = {4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh"}
NAME_PATTERN = r"[a-z]{5}[A-Z]"
DEV_PATTERN = r"[a-z]{3}[A-Z]{3}"
TAIL = " Answer:"


def templates(first, target):
    if (first, target) not in SITES:
        raise ValueError("unregistered pair")
    lead = "Answer with one word. What color is the {}th one?"
    return (
        lead.format(first),
        lead.format(target),
        f" Which color appears in {target}th position?",
        f" Which color appears in the {WORDS[target]} position here?",
    )

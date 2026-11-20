"""Dataset-specific behavioral state codebooks (used for LLM labeling and state-controlled generation).

AnnoMI uses the corpus's own client talk types. ESConv has no seeker behavior labels, so a
4-state seeker-response scheme is defined here; it is NOT interchangeable with MI talk types.
Few-shot examples are invented for illustration and are not drawn from either corpus.
"""

ANNOMI_STATES = {
    "change": "Change talk: the client says something in favor of changing the target behavior "
              "(desire, ability, reasons, need, commitment, or steps taken toward change).",
    "sustain": "Sustain talk: the client says something in favor of the status quo / against change "
               "(defending the behavior, reasons not to change, low confidence or unwillingness).",
    "neutral": "Neutral: the client's talk is neither for nor against changing the target behavior "
               "(information, small talk, acknowledgements, talk about unrelated matters).",
}

ESCONV_STATES = {
    "disclose": "Disclose: the seeker describes their problem, situation, or negative feelings, or elaborates "
                "on them (venting, explaining what happened, expressing sadness, worry, anger).",
    "accept": "Accept: the seeker responds positively to the supporter: agrees with or takes up a suggestion "
              "or perspective, expresses relief, hope, gratitude, feeling better, or an intention to act.",
    "resist": "Resist: the seeker pushes back on the supporter: rejects, doubts, or argues against a suggestion "
              "or perspective ('yes, but...', 'I already tried that'), or says nothing will help.",
    "neutral": "Neutral: greetings, closings, small talk, brief acknowledgements without clear acceptance, "
               "purely factual answers, or questions to the supporter, with no clear emotional disclosure.",
}

LETTERS = {
    "annomi": {"C": "change", "S": "sustain", "N": "neutral"},
    "esconv": {"D": "disclose", "A": "accept", "R": "resist", "N": "neutral"},
}

ROLE = {
    "annomi": ("Counselor", "Client", "a motivational interviewing counseling session"),
    "esconv": ("Supporter", "Seeker", "an online emotional support chat between a peer supporter and a help-seeker"),
}


def labeler_system(ds):
    defs = ANNOMI_STATES if ds == "annomi" else ESCONV_STATES
    inv = {v: k for k, v in LETTERS[ds].items()}
    co, us, setting = ROLE[ds]
    lines = "\n".join(f"{inv[s]} = {d}" for s, d in defs.items())
    ex = (
        "Examples:\nCounselor: What would be different if you cut back?\nClient: I'd probably sleep better and my wife would stop worrying. -> C\n"
        "Counselor: You're thinking about quitting.\nClient: Honestly, smoking is the only thing that calms me down. -> S\n"
        "Counselor: How old are your kids?\nClient: Seven and nine. -> N"
        if ds == "annomi" else
        "Examples:\nSupporter: Maybe you could talk to your manager about it?\nSeeker: That's a good idea, I think I'll try that tomorrow. -> A\n"
        "Supporter: Have you thought about joining a club to meet people?\nSeeker: I've tried, it never works for someone like me. -> R\n"
        "Supporter: What's been going on?\nSeeker: My girlfriend left me last week and I can't stop thinking about it. -> D\n"
        "Supporter: Hi, how are you today?\nSeeker: Hello, I'm ok thanks. -> N"
    )
    return (f"You annotate the {us.lower()}'s turn in {setting}. Read the last {co.lower()} turn for context, "
            f"then classify ONLY the final {us} turn into exactly one category:\n{lines}\n\n{ex}\n\n"
            f"Answer with the single letter only.")


def labeler_user(ds, prev_counselor, text):
    co, us, _ = ROLE[ds]
    return f"{co}: {prev_counselor.strip() or '(conversation start)'}\n{us}: {text.strip()}"

"""Factuality-operator lexicon: negation (NEG), conditionals (CON), epistemic modality (EPI).

Keys are the operator roots shown to the generator; values are regexes that also cover
inflected/derived forms. The same lexicon is used to build the operator-free candidate pool,
so detection and generation share one vocabulary (NEG 46, CON 22, EPI 32 roots).
"""
import re

# Negation
NEG_PATTERNS = {
    # Syntactic markers
    "n't": r"n't\b",
    "cannot": r"\bcannot\b",
    "not": r"\bnot\b",
    "no": r"\bno\b",
    "never": r"\bnever\b",
    "neither": r"\bneither\b",
    "nor": r"\bnor\b",
    "nobody": r"\bnobody\b",
    "nothing": r"\bnothing\b",
    "nowhere": r"\bnowhere\b",
    "none": r"\bnone\b",
    "hardly": r"\bhardly\b",
    "scarcely": r"\bscarcely\b",
    "barely": r"\bbarely\b",
    "seldom": r"\bseldom\b",
    "rarely": r"\brarely\b",
    # Semantic / lexical markers
    "fail": r"\bfail(?:ed|s|ing|ure|ures)?\b",
    "lack": r"\black(?:ed|s|ing)?\b",
    "deny": r"\bden(?:y|ied|ies|ying|ial|ials)\b",
    "refuse": r"\brefus(?:e|ed|es|ing|al|als)\b",
    "reject": r"\breject(?:ed|s|ing|ion)?\b",
    "decline": r"\bdeclin(?:e|ed|es|ing)\b",
    "withhold": r"\bwithhold(?:s|ing)?\b|\bwithheld\b",
    "block": r"\bblock(?:ed|s|ing)?\b",
    "prohibit": r"\bprohibit(?:ed|s|ing|ion)?\b",
    "prevent": r"\bprevent(?:ed|s|ing|ion)?\b",
    "cancel": r"\bcancell?(?:ed|s|ing|ation|ations)?\b",
    "revoke": r"\brevok(?:e|ed|es|ing)\b|\brevocation(?:s)?\b",
    "remove": r"\bremov(?:e|ed|es|ing|al|als)\b",
    "omit": r"\bomit(?:ted|s|ting)?\b",
    "exclude": r"\bexclud(?:e|ed|es|ing)\b|\bexclusion(?:s)?\b",
    "contradict": r"\bcontradict(?:ed|s|ing|ion)?\b",
    "nullify": r"\bnullif(?:y|ied|ies|ying)\b",
    "missing": r"\bmissing\b",
    "absent": r"\babsent\b",
    "unavailable": r"\bunavailable\b",
    "unable": r"\bunable\b",
    "incapable": r"\bincapable\b",
    "impossible": r"\bimpossibl(?:e|y)\b",
    "invalid": r"\binvalid(?:ly)?\b",
    "incorrect": r"\bincorrect(?:ly)?\b",
    "inaccurate": r"\binaccurate(?:ly)?\b",
    "wrong": r"\bwrong(?:ly|ful|fully)?\b",
    "false": r"\bfalse(?:ly)?\b",
    "without": r"\bwithout\b",
    "unsuccessful": r"\bunsuccessful(?:ly)?\b",
}

# Conditionals
CON_PATTERNS = {
    # Syntactic markers (multi-word forms must precede the bare "if")
    "only if": r"\bonly\s+if\b",
    "even if": r"\beven\s+if\b",
    "provided that": r"\bprovided\s+that\b",
    "on condition that": r"\bon\s+condition\s+that\b",
    "as long as": r"\bas\s+long\s+as\b",
    "so long as": r"\bso\s+long\s+as\b",
    "in the event that": r"\bin\s+the\s+event\s+that\b",
    "in case": r"\bin\s+case\b",
    "if": r"\bif\b",
    "unless": r"\bunless\b",
    # Semantic / lexical markers
    "depend on": r"\bdepend(?:s|ed|ing)?\s+on\b",
    "dependent on": r"\bdependent\s+on\b",
    "rely on": r"\b(?:rely|relies|relied|relying)\s+on\b",
    "reliant on": r"\breliant\s+on\b",
    "hinge on": r"\bhinge(?:s|ed|ing)?\s+on\b",
    "conditional on": r"\bconditional\s+on\b",
    "contingent on": r"\bcontingent\s+on\b",
    "subject to": r"\bsubject\s+to\b",
    "require": r"\brequire(?:s|d|ing)?\b|\brequirement(?:s)?\b",
    "necessitate": r"\bnecessitat(?:e|es|ed|ing)\b|\bnecessit(?:y|ies)\b",
    "necessary for": r"\bnecessary\s+for\b",
    "prerequisite for": r"\bprerequisite(?:s)?(?:\s+for)?\b",
}

# Epistemic modality
EPI_PATTERNS = {
    # 1. Modal auxiliaries (polite requests such as "could you" are excluded)
    "may": r"\bmay\b",
    "might": r"\bmight\b",
    "could": r"\bcould\b(?!\s+(?:I|you|we)\b)",
    "would": r"\bwould\b(?!\s+(?:like|I|you|we)\b)",
    # 2. Epistemic verbs
    "think": r"\bthink(?:s|ing)?\b|\bthought\b",
    "believe": r"\bbeliev(?:e|es|ed|ing)\b",
    "guess": r"\bguess(?:es|ed|ing)?\b",
    "suppose": r"\bsuppos(?:e|es|ed|ing)\b",
    "assume": r"\bassum(?:e|es|ed|ing)\b|\bassumption(?:s)?\b",
    "presume": r"\bpresum(?:e|es|ed|ing)\b|\bpresumption(?:s)?\b",
    "doubt": r"\bdoubt(?:s|ed|ing)?\b",
    "suspect": r"\bsuspect(?:s|ed|ing)?\b",
    "seem": r"\bseem(?:s|ed|ing)?\b",
    "appear": r"\bappear(?:s|ed|ing)?\b",
    "wonder": r"\bwonder(?:s|ed|ing)?\b",
    # 3. Perception verbs used evidentially
    "look like": r"\blook(?:s|ed|ing)?\s+like\b",
    "sound": r"\bsound(?:s|ed|ing)?\b",
    "feel": r"\bfeel(?:s|ing)?\b|\bfelt\b",
    # 4. Epistemic adjectives (and their nominalisations)
    "possible": r"\bpossible\b|\bpossibilit(?:y|ies)\b",
    "probable": r"\bprobable\b|\bprobabilit(?:y|ies)\b",
    "likely": r"\blikely\b",
    "unlikely": r"\bunlikely\b",
    "uncertain": r"\buncertain\b|\buncertaint(?:y|ies)\b",
    "unsure": r"\bunsure\b",
    # 5. Epistemic adverbs
    "perhaps": r"\bperhaps\b",
    "maybe": r"\bmaybe\b",
    "possibly": r"\bpossibly\b",
    "probably": r"\bprobably\b",
    "presumably": r"\bpresumably\b",
    "supposedly": r"\bsupposedly\b",
    "apparently": r"\bapparently\b",
    "reportedly": r"\breportedly\b",
}

OPERATOR_PATTERNS = {"NEG": NEG_PATTERNS, "CON": CON_PATTERNS, "EPI": EPI_PATTERNS}
OPERATOR_ROOTS = {family: list(patterns) for family, patterns in OPERATOR_PATTERNS.items()}

# One capture group per root, so the matched group index tells us which root fired.
_REGEX = {
    family: re.compile("|".join(f"({p})" for p in patterns.values()), re.IGNORECASE)
    for family, patterns in OPERATOR_PATTERNS.items()
}


def find_operator_roots(text, family):
    """Roots of `family` found in `text`, or None if there are none."""
    roots = OPERATOR_ROOTS[family]
    found = [roots[m.lastindex - 1] for m in _REGEX[family].finditer(text)]
    return found or None

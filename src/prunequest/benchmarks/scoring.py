"""
Shared mathematical answer extraction and verification utilities.
Consolidates boxed parsing, number cleaning, and answer verification
across all benchmark evaluators (native GSM8K and FLAP GSM8K).
"""

import re
import math
from typing import Optional, Tuple

try:
    from math_verify import parse as mv_parse, verify as mv_verify
    HAS_MATH_VERIFY = True
except ImportError:
    HAS_MATH_VERIFY = False


def extract_boxed_content(text: str) -> Optional[str]:
    """
    Extract content from LaTeX \\boxed{...}, properly handling arbitrarily nested braces.
    Returns the last boxed expression if multiple exist.
    Handles unclosed/truncated braces gracefully.
    """
    if not text:
        return None

    results = []
    idx = 0
    text_len = len(text)

    while idx < text_len:
        pos = text.find(r"\boxed{", idx)
        if pos == -1:
            break
        brace_count = 1
        i = pos + len(r"\boxed{")
        start_content = i
        while i < text_len and brace_count > 0:
            if text[i] == "{":
                brace_count += 1
            elif text[i] == "}":
                brace_count -= 1
            i += 1
        if brace_count == 0:
            content = text[start_content : i - 1].strip()
            results.append(content)
            idx = i
        else:
            # Unclosed brace (e.g. truncated generation)
            content = text[start_content:].strip()
            if content:
                results.append(content)
            break

    return results[-1] if results else None


def clean_math_answer(raw_str: str) -> str:
    """
    Clean math string by stripping LaTeX text wrappers, currencies, percentages,
    commas, units, and trailing punctuation.
    """
    if not raw_str:
        return ""
    s = raw_str.strip().strip("$")
    # Remove text wrappers like \text{...}, \mathrm{...}, \mathbf{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("%", "").replace(",", "")
    s = s.rstrip(".")
    # Remove common trailing measurement units
    s = re.sub(
        r"(?:kg|km|miles|meters|hours|mins|minutes|seconds|days|weeks|dollars|cents|points|degrees)$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    return s


def extract_gsm8k_gold_answer(answer_str: str) -> str:
    """
    Extract the answer after '####', or the last number or fraction if unmarked.
    """
    if not answer_str:
        return ""
    if "####" in answer_str:
        ans = answer_str.split("####")[-1].strip().replace(",", "")
        return clean_math_answer(ans)
    # Keep each fraction together when selecting the last numeric answer.
    decimal = r"(?:\d+(?:\.\d+)?|\.\d+)"
    signed = rf"(?:[-−]\s*)?{decimal}"
    latex = rf"\\frac\{{{signed}\}}\{{{signed}\}}"
    slash = rf"{decimal}\s*/\s*{signed}"
    nums = re.findall(rf"(?:[-−]\s*)?(?:{latex}|{slash})|-?\d+(?:\.\d+)?", answer_str.replace(",", ""))
    if not nums:
        return clean_math_answer(answer_str)
    # Normalize fraction components for parse_numeric_value, including an outer minus.
    answer = re.sub(r"[-−]\s*", "-", nums[-1])
    answer = re.sub(r"(?<!\d)\.", "0.", answer)
    if answer.startswith(r"-\frac{"):
        rest = answer.removeprefix(r"-\frac{")
        return r"\frac{" + (rest[1:] if rest.startswith("-") else "-" + rest)
    return clean_math_answer(answer)


def parse_numeric_value(s: str) -> Optional[float]:
    """
    Parses a string into a float, supporting LaTeX fractions (\\frac{a}{b}),
    slash fractions (a/b), integers, and decimals.
    """
    if not s:
        return None
    s = s.strip()
    # Match LaTeX fraction: \frac{num}{denom}
    frac_match = re.match(r"^\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}$", s)
    if frac_match:
        num, denom = float(frac_match.group(1)), float(frac_match.group(2))
        return num / denom if denom != 0 else None

    # Match standard slash fraction: num / denom
    slash_frac = re.match(r"^(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)$", s)
    if slash_frac:
        num, denom = float(slash_frac.group(1)), float(slash_frac.group(2))
        return num / denom if denom != 0 else None

    try:
        return float(s)
    except ValueError:
        return None


def verify_gsm8k_answer(prediction_text: str, gold_str: str) -> Tuple[bool, str, str]:
    """
    Robust verification of model prediction against gold GSM8K answer.
    Returns: (is_correct, extracted_prediction, cleaned_gold).
    """
    gold_cleaned = extract_gsm8k_gold_answer(gold_str)
    if not prediction_text or not gold_cleaned:
        return False, "", gold_cleaned

    # An explicit final answer overrides earlier work, even when that work
    # contains a number that the symbolic parser would otherwise accept.
    boxed = extract_boxed_content(prediction_text)
    hash_pos = prediction_text.rfind("####")
    use_hash = hash_pos >= 0 and (boxed is None or hash_pos > prediction_text.rfind(r"\boxed{"))
    if use_hash:
        candidate = prediction_text[hash_pos + len("####"):].strip()
        verification_text = candidate
    elif boxed is not None:
        candidate = boxed
        verification_text = rf"\boxed{{{boxed}}}"
    else:
        candidate = None
        verification_text = ""

    if HAS_MATH_VERIFY and verification_text:
        try:
            parsed = mv_parse(verification_text)
            parsed_gold = mv_parse(gold_cleaned)
            if parsed and parsed_gold and mv_verify(parsed_gold, parsed):
                return True, str(parsed[-1]), gold_cleaned
        except Exception:
            pass

    if candidate is not None:
        cleaned = clean_math_answer(candidate)
        extracted = candidate if use_hash else cleaned
        candidate_value = parse_numeric_value(cleaned)
        gold_value = parse_numeric_value(gold_cleaned)
        if candidate_value is not None and gold_value is not None:
            if math.isclose(candidate_value, gold_value, rel_tol=1e-5, abs_tol=1e-5):
                return True, extracted, gold_cleaned
        return cleaned.lower() == gold_cleaned.lower(), extracted, gold_cleaned

    # Check explicit prose declarations when there is no answer delimiter.
    ans_expr = r"([\$]?-?\d+(?:,\d+)*(?:\.\d+)?|\$?-?\d+/\d+|\\frac\{[^}]+\}\{[^}]+\})"
    patterns = [
        rf"(?:the\s+answer\s+is|final\s+answer\s+is|total\s+is|result\s+is)[\s:]*{ans_expr}",
        rf"(?:equals|equal\s+to)[\s:]*{ans_expr}\s*\.?\s*$",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, prediction_text, flags=re.IGNORECASE)
        if matches:
            last_match = matches[-1]
            cand = clean_math_answer(last_match)
            if HAS_MATH_VERIFY:
                try:
                    parsed = mv_parse(last_match)
                    parsed_gold = mv_parse(gold_cleaned)
                    if parsed and parsed_gold and mv_verify(parsed_gold, parsed):
                        return True, str(parsed[-1]), gold_cleaned
                except Exception:
                    pass
            cand_val = parse_numeric_value(cand)
            gold_val = parse_numeric_value(gold_cleaned)
            if cand_val is not None and gold_val is not None:
                if math.isclose(cand_val, gold_val, rel_tol=1e-5, abs_tol=1e-5):
                    return True, cand, gold_cleaned
            if cand.strip().lower() == gold_cleaned.strip().lower():
                return True, cand, gold_cleaned
            return False, cand, gold_cleaned

    # Only fall back to math_verify on a bare single-line answer expression (never a full trace).
    stripped = prediction_text.strip()
    if HAS_MATH_VERIFY and stripped and "\n" not in stripped and len(stripped) <= 32:
        try:
            parsed = mv_parse(stripped)
            parsed_gold = mv_parse(gold_cleaned)
            if parsed and parsed_gold and mv_verify(parsed_gold, parsed):
                return True, str(parsed[-1]), gold_cleaned
        except Exception:
            pass

    # Avoid broad regex matching that marks answers correct merely because a number appears in reasoning
    return False, "", gold_cleaned

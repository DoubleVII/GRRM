"""Prediction JSON extraction and compact span normalization."""
import json
import re
import unicodedata

from utils.candidate_error_protocol import locate


def _response_candidates(text):
    if not isinstance(text, str):
        return
    try:
        text.encode('utf-8')
    except UnicodeEncodeError:
        return
    fences = list(re.finditer(r'```[ \t]*(?:json)?[ \t]*\r?\n(.*?)```', text, re.I | re.S))
    if fences:
        if '```' not in text[fences[-1].end():]:
            yield fences[-1][1].strip()
    elif '```' not in text:
        text = text.strip()
        yield text
        # Only accept an object ending at the response's end.
        yield from (text[i:].strip() for i, c in enumerate(text) if i and c == '{')


def parse_response(text):
    """Read a final JSON object containing spans from a prediction answer.

    A malformed final fence takes precedence over earlier examples or analysis.
    """
    for candidate in _response_candidates(text):
        try:
            value = json.loads(candidate)
            json.dumps(value, ensure_ascii=False).encode('utf-8')
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and any(key(k) == 'spans' for k in value):
            return value
    return None


def parse_fallback_response(text):
    """Return whether the final answer contains complete JSON and its decoded value."""
    for candidate in _response_candidates(text):
        try:
            value = json.loads(candidate)
            json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
        except ValueError:
            continue
        return True, value
    return False, None


def key(value):
    return re.sub(r'[\s_\-]+', '', str(value)).casefold()


def fields(value):
    out = {}
    for k, v in value.items():
        k = key(k)
        if k in out:
            raise ValueError('colliding normalized keys')
        out[k] = v
    return out


def _fold(text):
    """Unicode/case/whitespace normalization with a map to original characters."""
    chars, offsets = [], []
    for i, char in enumerate(text):
        for c in unicodedata.normalize('NFKC', char).casefold():
            if not c.isspace():
                chars.append(c)
                offsets.append(i)
    return ''.join(chars), offsets


def grounded_quote(quote, text):
    if not isinstance(quote, str) or not quote.strip():
        raise ValueError('missing quote')
    exact = [i for i in range(len(text)) if text.startswith(quote, i)]
    if len(exact) == 1:
        return quote, None
    if exact:
        raise ValueError('ambiguous quote; include more context')
    folded, positions = _fold(text)
    needle, _ = _fold(quote)
    if not needle:
        raise ValueError('empty normalized quote')
    starts = [i for i in range(len(folded)) if folded.startswith(needle, i)]
    if len(starts) != 1:
        raise ValueError('missing or ambiguous normalized quote')
    a = starts[0]
    start, end = positions[a], positions[a + len(needle) - 1] + 1
    # Never match half of a casefold expansion (e.g. s inside ß).
    if _fold(text[start:end])[0] != needle:
        raise ValueError('partial normalized character')
    canonical = text[start:end]
    if text.count(canonical) != 1:
        raise ValueError('ambiguous canonical quote')
    return canonical, dict(original_quote=quote, source_start=start, source_end=end,
                           normalization='NFKC+casefold+ignore_whitespace')


def validate_compact(value, item, *, scale=10, allow_minor=False, allow_unlocated=False):
    if not isinstance(value, dict):
        return None
    try:
        root = fields(value)
        if not isinstance(root.get('spans'), list):
            return None
        spans, normalizations = [], []
        for index, raw in enumerate(root['spans']):
            if not isinstance(raw, dict):
                return None
            s = fields(raw)
            quote = s.get('sourcespan')
            if not isinstance(quote, str) or not quote.strip():
                return None
            try:
                canonical, adjustment = grounded_quote(quote, item['src_text'])
                location = locate({'source_span': canonical}, 'source', item['src_text'])
            except ValueError:
                if not allow_unlocated:
                    return None
                location = dict(source_span=quote, source_start=None, source_end=None)
                adjustment = None
            score = s.get('score')
            if isinstance(score, str):
                score = float(score.strip())
            if type(score) not in (int, float) or not 0 <= score <= scale:
                return None
            if scale == 10 and int(score) != score:
                return None
            reason = s.get('reason')
            if not isinstance(reason, str) or not reason.strip():
                return None
            severity = s.get('severity') if allow_minor else 'major'
            if allow_minor:
                if not isinstance(severity, str) or severity.strip().casefold() not in ('major', 'minor'):
                    return None
                severity = severity.strip().casefold()
            spans.append(dict(location, severity=severity, confidence=score / scale,
                              explanation=reason, error_type='other', external_info_need='unclear'))
            if adjustment:
                normalizations.append(dict(span_index=index, **adjustment))
        return dict(spans=spans, quote_normalizations=normalizations)
    except (ValueError, TypeError, KeyError, OverflowError):
        return None

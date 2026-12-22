"""Resolution-rule comparison for a Kalshi and a Polymarket market.

``same_event`` in :mod:`oracle3.arbitrage` assumes both contracts resolve
identically. This module reads each venue's rule text and flags the terms that
can make a pair pay differently. It is a clause-bound keyword heuristic, not a
reading of the full contract. Each term is read only from the clause that
states it; when a clause is missing or ambiguous the term is ``unspecified``.

``source``
    Publishing agency, as registered domains (``bls.gov``). Structured fields
    win (Kalshi ``settlement_sources``, Polymarket ``resolution_source``): a
    link there, or a known agency name there. Only when they name nothing does
    the text fallback run, and then only on clauses that name a source
    ("source", "according to", "published by", "reported by"). Agency acronyms
    (``BLS``, ``BEA``) match upper case only and never inside a URL.
``cutoff``
    The instant the rules or the venue's close field name, in UTC. A date and
    time zone bound to a closing, last-eligible or scheduled-release clause
    wins over ``close_time`` / ``endDate``; a stated window ("between X and Y",
    "from X to Y") counts by its end. Several different instants, a time in a
    daylight-saving gap or overlap with no explicit offset, or a missing time
    zone leave the rules without a cut-off, and the venue field is used.
``ties``
    How an exact boundary is treated, read only from settlement clauses and
    only when the comparator is attached to the threshold number: ``strict``
    ("above 3.8"), ``inclusive`` ("at or above 3.8", "4.0% or higher"),
    ``bracket`` ("between 60-61 degrees": a range, edges not stated) and
    ``higher_bracket`` or ``lower_bracket`` ("falls exactly between two
    brackets, it resolves to the higher bracket").
``delay``
    What the rules do when data is not released, is delayed, a shutdown or
    correction intervenes, or the event is cancelled. The trigger and the
    settlement action must sit in one clause. Actions stay distinct:
    ``prior_period``, ``extended_expiry``, ``50_50``, ``void`` (void or
    refund), ``resolves_no`` and ``fair_price``.
``revisions``
    ``first_release`` (later revisions do not count) or ``revised``.

A term the rules do not state is ``unspecified``. :func:`resolution_mismatches`
keeps two cases apart: both venues state a term and the terms differ
(``differs``), or only one venue states it (``one_side_unspecified``). A term
both venues leave out is not reported, so an empty result means "no stated
disagreement", not "verified identical". Use :func:`extract_kalshi_terms` and
:func:`extract_polymarket_terms` to see what was found on each side.

Known limits: the keyword rules only cover the phrasings in
``tests/fixtures/resolution_pairs.json``; the outcome each side's YES stands
for is not compared (check that the two contracts ask the same question
first); thresholds stated outside a settlement clause are not read.

The inputs are the dicts returned by the MCP ``get_market`` tool (or the raw
venue API objects). Only the listed keys are read.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

__all__ = [
    'UNSPECIFIED',
    'ResolutionMismatch',
    'ResolutionTerms',
    'extract_kalshi_terms',
    'extract_polymarket_terms',
    'resolution_mismatches',
]

UNSPECIFIED = 'unspecified'
_FIELDS = ('source', 'cutoff', 'ties', 'delay', 'revisions')

# Kalshi closes trading one minute before the scheduled data release, so a
# Kalshi close and a Polymarket release time differ by about a minute. Gaps up
# to this tolerance (two minutes, to allow for rounding) are the documented
# convention, not a disagreement. Callers can pass their own tolerance.
_CLOSE_VS_RELEASE_TOLERANCE = timedelta(minutes=2)

MismatchKind = Literal['differs', 'one_side_unspecified']

# ── Source ───────────────────────────────────────────────────────────────

# Agency name (any case), acronym (upper case only) and registered domain.
_AGENCIES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf'(?i:\b(?:{names})\b)' + (rf'|\b{acronym}\b' if acronym else '')), d)
    for names, acronym, d in (
        ('bureau of labor statistics', 'BLS', 'bls.gov'),
        ('bureau of economic analysis', 'BEA', 'bea.gov'),
        ('federal reserve', 'FOMC', 'federalreserve.gov'),
        ('census bureau', '', 'census.gov'),
        ('energy information administration', 'EIA', 'eia.gov'),
        ('national weather service', 'NWS', 'weather.gov'),
        ('national oceanic and atmospheric administration', 'NOAA', 'noaa.gov'),
    )
)

_URL = re.compile(r'https?://([^/\s)>\]\'",;]+)\S*', re.IGNORECASE)
_SOURCE_CLAUSE = re.compile(
    r'\bsource\b|\baccording to\b'
    r'|\b(?:published|reported|released|provided|issued)\s+(?:by|at|on)\b',
    re.IGNORECASE,
)

# ── Dates and times ──────────────────────────────────────────────────────

_MONTHS = ('jan', 'feb', 'mar', 'apr', 'may', 'jun') + (
    'jul',
    'aug',
    'sep',
    'oct',
    'nov',
    'dec',
)
_DATE = re.compile(
    r'\b(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|'
    r'July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|'
    r'Dec(?:ember)?)\.?\s+(?P<day>\d{1,2})(?:[sn]t|[nr]d|th)?,?\s+(?P<year>\d{4})\b',
    re.IGNORECASE,
)
_ZONE = (
    r'(?P<zone>(?:UTC|GMT)(?:\s?[+\u2212-]\s?\d{1,2}(?::?\d{2})?)?'
    r'|[ECMP][SD]?T)'
)
# 12-hour clock ("8:30 AM ET", "8:30 a.m. ET") and 24-hour clock ("12:30 UTC").
_TIME_12 = re.compile(
    r'\b(?P<h>\d{1,2})(?::(?P<m>\d{2})(?::(?P<s>\d{2}))?)?\s*'
    rf'(?P<ap>(?i:[ap])\.?(?i:m)\.?)\s*{_ZONE}\b'
)
_TIME_24 = re.compile(
    rf'(?<![\d:])(?P<h>\d{{1,2}}):(?P<m>\d{{2}})(?::(?P<s>\d{{2}}))?\s*{_ZONE}\b'
)

_FIXED_OFFSETS = {
    'EST': -5,
    'EDT': -4,
    'CST': -6,
    'CDT': -5,
    'MST': -7,
    'MDT': -6,
    'PST': -8,
    'PDT': -7,
}
_ZONES = {
    'ET': 'America/New_York',
    'CT': 'America/Chicago',
    'MT': 'America/Denver',
    'PT': 'America/Los_Angeles',
}
_UTC_OFFSET = re.compile(r'(?:UTC|GMT)(?:\s?([+\u2212-])\s?(\d{1,2})(?::?(\d{2}))?)?$')

# A clause that states when the market closes or the data is due.
_CUTOFF_CLAUSE = re.compile(
    r'\b(?:closing|close[sd]?|expir\w*|deadline|last eligible|last valid|'
    r'no later than|not later than|on or before)\b'
    r'|\b(?:published|released|reported|announced|available|posted)\s+by\b'
    r'|\bscheduled\b[^;]*\b(?:release[ds]?|publication|publish\w*|announce\w*|'
    r'data|figures?|report)\b'
    r'|\b(?:release|publication|data|figures?|report)\b[^;]*\b(?:scheduled|'
    r'expected|due)\b',
    re.IGNORECASE,
)
_WINDOW_OPEN = re.compile(r'\b(?:between|from)\s+$', re.IGNORECASE)
_WINDOW_JOIN = re.compile(r'^\s*(?:and|to|through|until|till|[-\u2013\u2014])\s*$')

# ── Ties ─────────────────────────────────────────────────────────────────

# A clause that states how the market resolves.
_SETTLEMENT_CLAUSE = re.compile(
    r'(?i:\b(?:resolv\w*|settl\w*|pays?|payouts?)\b)|\b(?:Yes|YES)\b'
)
# A threshold number, with an optional sign, currency, thousands separators and
# decimals. Counts of sources, days and the like are not thresholds.
_NUM = (
    r'[-\u2212\u2013+]?\$?\d[\d,]*(?:\.\d+)?'
    r'(?!\d)(?!(?:[sn]t|[nr]d|th)\b)'
    r'(?!\s*(?:sources?|sites?|outlets?|reports?|days?|hours?|minutes?|'
    r'seconds?|weeks?|months?|years?|times?|votes?|[ap]\.?m\b))'
)
_STRICT_WORDS = (
    r'above|below|over|under|more than|less than|fewer than|greater than|'
    r'higher than|lower than|exceeds?|exceeding'
)
_INCLUSIVE_WORDS = (
    r'at or (?:above|below|over|under)|'
    r'(?:greater|less|more|higher|lower|fewer) than or equal to|'
    r'at (?:least|most)|no (?:more|less|fewer) than|not (?:more|less) than'
)
_INCLUSIVE_BEFORE = re.compile(
    rf'\b(?:{_INCLUSIVE_WORDS})\s+(?:the\s+)?{_NUM}', re.IGNORECASE
)
_INCLUSIVE_AFTER = re.compile(
    r'\d[\d,]*(?:\.\d+)?\s?(?:%|\u00b0[CF]?|k|m|bps)?\s+or\s+'
    r'(?:higher|lower|more|less|greater|above|below|fewer)\b',
    re.IGNORECASE,
)
_STRICT = re.compile(rf'\b(?:{_STRICT_WORDS})\s+(?:the\s+)?{_NUM}', re.IGNORECASE)
_RANGE = re.compile(
    rf'\bbetween\s+{_NUM}\s*(?:%|\u00b0[CF]?|degrees)?\s*'
    rf'(?:-|\u2013|\u2014|and|to)\s*{_NUM}',
    re.IGNORECASE,
)
_HIGHER_BRACKET = re.compile(
    r'\bexactly\b[^;]*\b(?:higher|upper|greater)\b[^;]*\b(?:bracket|range)\b',
    re.IGNORECASE,
)
_LOWER_BRACKET = re.compile(
    r'\bexactly\b[^;]*\blower\b[^;]*\b(?:bracket|range)\b', re.IGNORECASE
)

# ── Delay and cancellation ───────────────────────────────────────────────

# What sets the fallback off: data not released or available, a delay, a
# shutdown, a data error or correction, or a cancellation.
_TRIGGER = re.compile(
    r'(?<!to )(?<!as )\bno\b\s+(?:[\w\'-]+\s+){0,6}?(?:(?:is|are|was|were|has|have|'
    r'had|been|be)\s+)*(?:released|published|available|issued|announced|reported)\b'
    r'|\bnot\s+(?:(?:be|been|yet)\s+)*(?:release|released|publish|published|'
    r'available|issue|issued|announce|announced|report|reported)\b'
    r'|\bdelay(?:s|ed|ing)?\b|\bshut\s?down\b|\bunavailable\b'
    r'|\bcancel+(?:ed|ation|ing|s)?\b|\bmaterial error\b|\berroneous\b'
    r'|\bcorrection\b',
    re.IGNORECASE,
)
_PRIOR_PERIOD = re.compile(
    r'\bresolv\w*\b[^;]*\b(?:last|most recent|previous|prior)'
    r'(?:\s+(?:previous|available|published))*\s+'
    r'(?:month|period|quarter|release|reading|data)\b',
    re.IGNORECASE,
)
_EXTENDED = re.compile(
    r'\bextend(?:ed|s)?\b|\bexpir\w*[^;]*\bheld\b'
    r'|\bremains?\s+open\b|\bstays?\s+open\b|\bheld\s+(?:until|open)\b',
    re.IGNORECASE,
)
_EXPIRY_WORDS = re.compile(
    r'\b(?:expir\w*|settle\w*|resolution|closing|close\w*|market|deadline)\b',
    re.IGNORECASE,
)
_FIFTY_FIFTY = re.compile(r'\b50\s*[-/\u2013]\s*50\b|\bfifty[- ]fifty\b', re.IGNORECASE)
_VOID = re.compile(r'\bvoid(?:ed)?\b|\brefund(?:ed|s)?\b|\bannul\w*', re.IGNORECASE)
_RESOLVES_NO = re.compile(r'(?i:\bresolv\w*)\s+(?:to\s+|as\s+)?["\u201c]?No\b')
_FAIR_PRICE = re.compile(r'\bfair price\b', re.IGNORECASE)

# ── Revisions ────────────────────────────────────────────────────────────

_FIRST_RELEASE = re.compile(
    r'\brevisions?\b[^;]*\b(?:will|do|does|shall) not\b[^;]*'
    r'\b(?:count|considered|used|included|apply|matter)\b'
    r'|\b(?:first|initial) (?:release|print|publication|estimate|reading)\b'
    r'|\bnot (?:be )?subject to (?:later )?revisions?\b',
    re.IGNORECASE,
)
_REVISED = re.compile(
    r'\b(?:final )?revised (?:value|figure|data|estimate|number)\b'
    r'|\brevisions?\b[^;]*\b(?:will|shall) (?:be )?(?:count|considered|used|'
    r'included|applied)\b',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ResolutionTerms:
    """Resolution terms found for one market; ``unspecified`` when not stated."""

    source: str = UNSPECIFIED
    cutoff: str = UNSPECIFIED
    ties: str = UNSPECIFIED
    delay: str = UNSPECIFIED
    revisions: str = UNSPECIFIED
    # The cut-off as an aware UTC datetime, and where it came from
    # ('rules' for stated rule text, 'field' for close_time / endDate).
    cutoff_at: datetime | None = None
    cutoff_from: str = UNSPECIFIED

    def as_dict(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in _FIELDS}


@dataclass(frozen=True)
class ResolutionMismatch:
    """One field on which the two venues' rules differ or are not both stated."""

    field: str
    kalshi: str
    polymarket: str
    kind: MismatchKind
    reason: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


# ── Text helpers ─────────────────────────────────────────────────────────


def _text(*parts: Any) -> str:
    return '\n'.join(str(p).strip() for p in parts if p and str(p).strip())


def _clauses(text: str) -> list[str]:
    """Split ``text`` into sentences, keeping "8:30 a.m. ET" and "e.g." whole."""
    text = re.sub(
        r'\b([ap])\.m\.(?!\s+(?-i:[A-Z][a-z]))',
        lambda m: f'{m[1]}\x00m\x00',
        text,
        flags=re.I,
    )
    text = re.sub(r'\b(e\.g|i\.e|U\.S|vs)\.', lambda m: m[0].replace('.', '\x00'), text)
    parts = re.split(r'(?<=[.!?])\s+|\n+|;\s*', text)
    return [p.replace('\x00', '.').strip() for p in parts if p.strip()]


def _join(found: set[str]) -> str:
    return ','.join(sorted(found)) if found else UNSPECIFIED


def _registered_domain(host: str) -> str:
    labels = host.lower().split(':')[0].strip('.').split('.')
    if labels and labels[0] == 'www':
        labels = labels[1:]
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in {'co', 'com', 'org'}:
        return '.'.join(labels[-3:])
    return '.'.join(labels[-2:])


# ── Source ───────────────────────────────────────────────────────────────


def _domains_in(text: str) -> set[str]:
    """Registered domains of links in ``text``, plus agencies named outside links."""
    found = {_registered_domain(h) for h in _URL.findall(text)}
    bare = _URL.sub(' ', text)
    found.update(domain for pattern, domain in _AGENCIES if pattern.search(bare))
    return found


def _source(rules: str, explicit: str = '') -> str:
    """Domains of the explicit source field, else of source clauses in ``rules``."""
    found = _domains_in(explicit)
    if not found:
        for clause in _clauses(rules):
            if _SOURCE_CLAUSE.search(clause):
                found |= _domains_in(clause)
    return _join(found)


# ── Ties ─────────────────────────────────────────────────────────────────


def _ties(rules: str) -> str:
    """Boundary treatment, from settlement clauses and bound to a number."""
    found: set[str] = set()
    for clause in _clauses(rules):
        if not _SETTLEMENT_CLAUSE.search(clause):
            continue
        if _HIGHER_BRACKET.search(clause):
            found.add('higher_bracket')
        if _LOWER_BRACKET.search(clause):
            found.add('lower_bracket')
        if _RANGE.search(clause):
            found.add('bracket')
        # Consume inclusive phrases first so "at or above 4" is not also strict.
        rest = clause
        for pattern in (_INCLUSIVE_BEFORE, _INCLUSIVE_AFTER):
            if pattern.search(rest):
                found.add('inclusive')
                rest = pattern.sub(' ', rest)
        if _STRICT.search(rest):
            found.add('strict')
    return _join(found)


# ── Delay and cancellation ───────────────────────────────────────────────


def _delay(rules: str) -> str:
    """Fallback actions, each paired with its trigger in the same clause."""
    found: set[str] = set()
    for clause in _clauses(rules):
        if not _TRIGGER.search(clause):
            continue
        if _PRIOR_PERIOD.search(clause):
            found.add('prior_period')
        if _EXTENDED.search(clause) and _EXPIRY_WORDS.search(clause):
            found.add('extended_expiry')
        if _FIFTY_FIFTY.search(clause):
            found.add('50_50')
        if _VOID.search(clause):
            found.add('void')
        if _RESOLVES_NO.search(clause):
            found.add('resolves_no')
        if _FAIR_PRICE.search(clause):
            found.add('fair_price')
    return _join(found)


def _revisions(rules: str) -> str:
    found: set[str] = set()
    for clause in _clauses(rules):
        if _FIRST_RELEASE.search(clause):
            found.add('first_release')
        if _REVISED.search(clause):
            found.add('revised')
    return _join(found)


# ── Cut-off ──────────────────────────────────────────────────────────────


def _zone_instant(name: str, naive: datetime) -> datetime | None:
    """Return ``naive`` read in the zone ``name`` as aware UTC.

    ``None`` when the zone is unknown, or when a generic ET/CT/MT/PT time falls
    in a daylight-saving gap (it never happened) or overlap (it happened twice).
    An explicit offset (EST, EDT, UTC-5) is always accepted.
    """
    if name in _FIXED_OFFSETS:
        offset = timezone(timedelta(hours=_FIXED_OFFSETS[name]))
        return naive.replace(tzinfo=offset).astimezone(timezone.utc)
    utc_form = _UTC_OFFSET.match(name)
    if utc_form:
        sign, hours, minutes = utc_form.groups()
        delta = timedelta(hours=int(hours or 0), minutes=int(minutes or 0))
        if sign in {'-', '\u2212'}:
            delta = -delta
        return naive.replace(tzinfo=timezone(delta)).astimezone(timezone.utc)
    try:
        zone = ZoneInfo(_ZONES[name])
    except ZoneInfoNotFoundError:  # no tz database installed
        return None
    early = naive.replace(tzinfo=zone, fold=0)
    late = naive.replace(tzinfo=zone, fold=1)
    # A gap and an overlap both read differently with fold=0 and fold=1.
    if early.utcoffset() != late.utcoffset():
        return None
    return early.astimezone(timezone.utc)


@dataclass(frozen=True)
class _Stamp:
    start: int
    end: int
    instant: datetime | None


def _stamps(clause: str) -> list[_Stamp] | None:
    """Pair each date with its clock time in ``clause``; ``None`` if they do not."""
    tokens: list[tuple[int, int, str, Any]] = []
    for match in _DATE.finditer(clause):
        month = _MONTHS.index(match['mon'][:3].lower()) + 1
        tokens.append((match.start(), match.end(), 'date', (match, month)))
    for pattern in (_TIME_12, _TIME_24):
        for match in pattern.finditer(clause):
            tokens.append((match.start(), match.end(), 'time', match))
    tokens.sort(key=lambda t: t[:2])
    stamps: list[_Stamp] = []
    index = 0
    while index < len(tokens):
        if index + 1 >= len(tokens) or tokens[index][2] == tokens[index + 1][2]:
            return None  # a date without a time, or a time without a date
        pair = sorted(tokens[index : index + 2], key=lambda t: t[2])
        (date_match, month), time_match = pair[0][3], pair[1][3]
        stamps.append(
            _Stamp(
                tokens[index][0],
                tokens[index + 1][1],
                _build_instant(date_match, month, time_match),
            )
        )
        index += 2
    return stamps


def _build_instant(
    date: re.Match[str], month: int, time: re.Match[str]
) -> datetime | None:
    hour, minute = int(time['h']), int(time['m'] or 0)
    second = int(time['s'] or 0)
    if time.groupdict().get('ap'):
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if time['ap'][0].lower() == 'p' else 0)
    if hour > 23 or minute > 59 or second > 59:
        return None
    try:
        naive = datetime(
            int(date['year']), month, int(date['day']), hour, minute, second
        )
    except ValueError:
        return None
    return _zone_instant(time['zone'], naive)


def _clause_instant(clause: str) -> tuple[bool, datetime | None]:
    """``(is_cutoff_clause, instant)``; a clause with no single answer gives None."""
    stamps = _stamps(clause)
    if stamps is None:
        return bool(_CUTOFF_CLAUSE.search(clause)), None
    window = (
        len(stamps) == 2
        and bool(_WINDOW_OPEN.search(clause[: stamps[0].start]))
        and bool(_WINDOW_JOIN.match(clause[stamps[0].end : stamps[1].start]))
    )
    if not (window or (stamps and _CUTOFF_CLAUSE.search(clause))):
        return False, None
    if window:
        return True, stamps[1].instant
    if len(stamps) == 1:
        return True, stamps[0].instant
    return True, None


def _stated_instant(rules: str) -> datetime | None:
    """The one cut-off the rules state, or ``None`` if absent or ambiguous."""
    found: set[datetime] = set()
    for clause in _clauses(rules):
        is_cutoff, instant = _clause_instant(clause)
        if not is_cutoff:
            continue
        if instant is None:
            return None  # an unreadable cut-off clause: do not pick another
        found.add(instant)
    return found.pop() if len(found) == 1 else None


def _field_instant(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace('Z', '+00:00'))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _terms(rules: str, source: str, field_time: Any) -> ResolutionTerms:
    instant, origin = _stated_instant(rules), 'rules'
    if instant is None:
        instant, origin = _field_instant(field_time), 'field'
    if instant is None:
        origin = UNSPECIFIED
    return ResolutionTerms(
        source=source,
        cutoff=instant.strftime('%Y-%m-%dT%H:%M:%SZ') if instant else UNSPECIFIED,
        ties=_ties(rules),
        delay=_delay(rules),
        revisions=_revisions(rules),
        cutoff_at=instant,
        cutoff_from=origin,
    )


def extract_kalshi_terms(market: dict[str, Any]) -> ResolutionTerms:
    """Terms from a Kalshi market (rules_primary, rules_secondary, close_time).

    A ``settlement_sources`` list (``[{'name': ..., 'url': ...}]``), when present
    and recognized, decides the source before the rule text is read. Rule text
    with a stated close or release time decides the cut-off before
    ``close_time``.
    """
    rules = _text(market.get('rules_primary'), market.get('rules_secondary'))
    sources = market.get('settlement_sources') or []
    explicit = _text(
        *[
            f'{s.get("name", "")} {s.get("url", "")}'
            for s in sources
            if isinstance(s, dict)
        ]
    )
    return _terms(rules, _source(rules, explicit), market.get('close_time'))


def extract_polymarket_terms(market: dict[str, Any]) -> ResolutionTerms:
    """Terms from a Polymarket market (rules, resolution_source, end_date).

    Raw Gamma keys (``description``, ``resolutionSource``, ``endDate``) are also
    accepted.
    """
    rules = _text(market.get('rules') or market.get('description'))
    explicit = str(
        market.get('resolution_source') or market.get('resolutionSource') or ''
    )
    end_date = market.get('end_date') or market.get('endDate')
    return _terms(rules, _source(rules, explicit), end_date)


# ── Comparison ───────────────────────────────────────────────────────────


def _both_stated_reason(name: str, kalshi: str, polymarket: str) -> str:
    return f'both venues state {name} and they differ: {kalshi} vs {polymarket}'


def resolution_mismatches(
    kalshi_market: dict[str, Any],
    polymarket_market: dict[str, Any],
    *,
    cutoff_tolerance: timedelta = _CLOSE_VS_RELEASE_TOLERANCE,
) -> list[ResolutionMismatch]:
    """List the resolution terms where a Kalshi and a Polymarket market differ.

    ``differs`` means both venues state the term and the values are different;
    ``one_side_unspecified`` means one venue states it and the other is silent.
    A term neither venue states is not reported. An empty list means no stated
    disagreement was found, not that the rules are identical.

    Two cut-offs closer than ``cutoff_tolerance`` count as equal. The default is
    two minutes: Kalshi closes trading one minute before the scheduled release
    that Polymarket states, so a one-minute gap is the venues' convention. Pass
    ``timedelta(0)`` to require identical instants.
    """
    left = extract_kalshi_terms(kalshi_market)
    right = extract_polymarket_terms(polymarket_market)
    found: list[ResolutionMismatch] = []
    for name in _FIELDS:
        a, b = getattr(left, name), getattr(right, name)
        if a == UNSPECIFIED and b == UNSPECIFIED:
            continue
        if a == UNSPECIFIED or b == UNSPECIFIED:
            silent = 'Kalshi' if a == UNSPECIFIED else 'Polymarket'
            reason = f'{silent} rules do not state {name}'
            kind: MismatchKind = 'one_side_unspecified'
        elif name == 'cutoff' and left.cutoff_at and right.cutoff_at:
            gap = abs(left.cutoff_at - right.cutoff_at)
            if gap <= cutoff_tolerance:
                continue
            kind = 'differs'
            reason = _both_stated_reason(name, a, b)
            reason += (
                f' (Kalshi from {left.cutoff_from}, Polymarket from '
                f'{right.cutoff_from}; {gap} apart)'
            )
        else:
            if a == b:
                continue
            kind = 'differs'
            reason = _both_stated_reason(name, a, b)
        found.append(ResolutionMismatch(name, a, b, kind, reason))
    return found

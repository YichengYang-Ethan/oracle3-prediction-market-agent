"""Tests for oracle3.market.resolution (offline; no venue calls)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

import pytest

from oracle3.market import resolution
from oracle3.market.resolution import (
    UNSPECIFIED,
    ResolutionTerms,
    extract_kalshi_terms,
    extract_polymarket_terms,
    resolution_mismatches,
)

FIXTURE = Path(__file__).parent / 'fixtures' / 'resolution_pairs.json'
DATA = json.loads(FIXTURE.read_text(encoding='utf-8'))
PAIRS = DATA['pairs']
MARKETS = DATA['markets']
FIELDS = ('source', 'cutoff', 'ties', 'delay', 'revisions')


def _got(pair):
    found = resolution_mismatches(pair['kalshi'], pair['polymarket'])
    return [(m.field, m.kind, m.kalshi, m.polymarket) for m in found]


def _expected(pair):
    return [
        (e['field'], e['kind'], e['kalshi'], e['polymarket']) for e in pair['expected']
    ]


def _pair(pair_id):
    return next(p for p in PAIRS if p['id'] == pair_id)


def _values(terms: ResolutionTerms) -> dict[str, str]:
    return {**terms.as_dict(), 'cutoff_from': terms.cutoff_from}


def _poly(text: str, **extra):
    return extract_polymarket_terms({'rules': text, **extra})


# ── Fixture: pairs and markets ───────────────────────────────────────────


@pytest.mark.parametrize('pair', PAIRS, ids=[p['id'] for p in PAIRS])
def test_labelled_pairs(pair):
    assert _got(pair) == _expected(pair)


@pytest.mark.parametrize('pair', PAIRS, ids=[p['id'] for p in PAIRS])
def test_labelled_pairs_extracted_values(pair):
    assert _values(extract_kalshi_terms(pair['kalshi'])) == pair['terms']['kalshi']
    assert (
        _values(extract_polymarket_terms(pair['polymarket']))
        == pair['terms']['polymarket']
    )


def test_agreeing_pair_extracts_the_same_stated_values_on_both_sides():
    pair = _pair('agree-all-stated')
    assert resolution_mismatches(pair['kalshi'], pair['polymarket']) == []
    kalshi = extract_kalshi_terms(pair['kalshi'])
    poly = extract_polymarket_terms(pair['polymarket'])
    assert kalshi.as_dict() == {
        'source': 'bls.gov',
        'cutoff': '2026-10-02T12:29:00Z',
        'ties': 'strict',
        'delay': 'prior_period',
        'revisions': 'first_release',
    }
    assert poly.as_dict() == {**kalshi.as_dict(), 'cutoff': '2026-10-02T12:30:00Z'}
    assert (kalshi.cutoff_from, poly.cutoff_from) == ('rules', 'rules')


def test_agreeing_time_zone_pair_reads_et_and_utc_to_one_instant():
    pair = _pair('agree-time-zones')
    kalshi = extract_kalshi_terms(pair['kalshi'])
    poly = extract_polymarket_terms(pair['polymarket'])
    assert (kalshi.cutoff, poly.cutoff) == (
        '2026-12-10T13:29:00Z',
        '2026-12-10T13:30:00Z',
    )
    assert resolution_mismatches(pair['kalshi'], pair['polymarket']) == []


def test_fixture_marks_provenance_sources_and_outcome_mapping():
    ids = {p['id'] for p in PAIRS}
    assert {'sept-unemployment', 'nov-cpi', 'nov-payrolls', 'fully-unspecified'} <= ids
    for pair in PAIRS:
        assert pair['provenance'] in {'live', 'synthetic'}
        if pair['provenance'] == 'live':
            assert pair['fetched'] and pair['sources']['kalshi']
            assert pair['sources']['polymarket']
            assert pair['pair_kind'] in {'matched_yes', 'rule_extraction_example'}
            assert pair['outcome_mapping']
    assert _pair('sept-unemployment')['pair_kind'] == 'rule_extraction_example'
    assert _pair('nov-cpi')['pair_kind'] == 'rule_extraction_example'
    assert 'complementary' in _pair('nov-cpi')['outcome_mapping']
    assert 'KXCPI' in _pair('nov-cpi')['note']  # source gap is a payload gap


@pytest.mark.parametrize('market', MARKETS, ids=[m['id'] for m in MARKETS])
def test_live_markets_have_no_false_positive_terms(market):
    extract = {
        'kalshi': extract_kalshi_terms,
        'polymarket': extract_polymarket_terms,
    }[market['venue']]
    assert market['provenance'] == 'live'
    assert market['fetched'] == '2026-12-06'
    assert market['source'].startswith('https://')
    assert _values(extract(market['market'])) == market['terms']


def test_live_counterexamples_state_the_correct_values():
    by_id = {m['id']: m['terms'] for m in MARKETS}
    weather = by_id['kalshi-nyc-high-60-61']
    # "between 60-61" is a bracket, "exempt from the above" is not a threshold
    assert weather['ties'] == 'bracket'
    assert weather['delay'] == 'extended_expiry,fair_price'
    assert weather['revisions'] == UNSPECIFIED
    esports = by_id['polymarket-cs2-nip-legacy']
    assert (esports['ties'], esports['delay']) == (UNSPECIFIED, '50_50')
    assert esports['source'] == 'hltv.org'
    assert esports['cutoff_from'] == 'field'
    satoshi = by_id['polymarket-satoshi-2026']
    # the end of the window, not its start (January 9, 2026, 1:00 PM ET)
    assert satoshi['cutoff'] == '2027-01-01T04:59:00Z'
    assert satoshi['cutoff_from'] == 'rules'
    assert satoshi['source'] == 'arkm.com'


# ── Ties ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('Resolves Yes if the value is above 3.7%.', 'strict'),
        ('The market resolves to Yes if CPI rises by more than -0.3%.', 'strict'),
        ('Resolves Yes if the value is less than 100.', 'strict'),
        ('Resolves Yes if the price exceeds $1,250.50.', 'strict'),
        ('Resolves Yes if the rate is at or above 3.7%.', 'inclusive'),
        ('Resolves Yes if the rate is 4.0% or higher.', 'inclusive'),
        ('Resolves Yes if the rate is -0.3% or lower.', 'inclusive'),
        ('Resolves Yes if payrolls are at least 150k.', 'inclusive'),
        (
            'Resolves Yes if the rate is at or above 3.7% and below 3.9%.',
            'inclusive,strict',
        ),
        ('Resolves Yes if the high is between 60-61 degrees.', 'bracket'),
        ('Resolves Yes if the high is between 60–61°.', 'bracket'),
        ('Resolves Yes if the rate is between 3.7% and 3.9%.', 'bracket'),
        (
            'If the value falls exactly between two brackets, it resolves to the '
            'higher range bracket.',
            'higher_bracket',
        ),
        (
            'If the value falls exactly between two brackets, it resolves to the '
            'lower bracket.',
            'lower_bracket',
        ),
        ('Resolves to the reported value.', UNSPECIFIED),
    ],
)
def test_ties_bind_the_comparator_to_the_threshold(text, expected):
    assert _poly(text).ties == expected


@pytest.mark.parametrize(
    'text',
    [
        # a comparator word with no threshold number behind it
        'This market resolves Yes, exempt from the above.',
        'Resolves Yes as described above.',
        'The market resolves over the period of the match.',
        'Resolves Yes under these rules.',
        'Resolves Yes per the rules below.',
        'Resolves Yes per the above-mentioned source.',
        # a number elsewhere in the sentence is not a threshold
        'Resolves Yes if the winner is above the 2nd seed in 2026.',
        'Resolves Yes if at least two sources agree.',
        'Resolves Yes if at least 2 sources agree.',
        'Resolves Yes if the data is published over 3 days.',
        # outside settlement clauses
        'The chart shows values above 3.8% in 2025.',
        'Please read the rules above 3.8% carefully.',
    ],
)
def test_ties_ignore_comparator_words_that_are_not_boundaries(text):
    assert _poly(text).ties == UNSPECIFIED


def test_ties_full_rules_with_incidental_comparators_stay_exact():
    rules = (
        'If the maximum is between 60-61° according to the source, the market '
        'resolves to Yes. A final status is exempt from the above. Resolves '
        'under these rules, as described above, over the period, per the rules '
        'below and the above-mentioned terms, with at least two sources.'
    )
    assert extract_kalshi_terms({'rules_primary': rules}).ties == 'bracket'


# ── Delay and cancellation ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        (
            'If no data is released, the market will resolve based on data from '
            'the last available month.',
            'prior_period',
        ),
        (
            'If the release is delayed, it will resolve according to the figures '
            'of the most recent previous month with available data.',
            'prior_period',
        ),
        (
            'In case of a shutdown the latest Expiration Date will be extended to '
            'six months later.',
            'extended_expiry',
        ),
        (
            'If the BLS does not release the figures, this market may remain open '
            'until the next release.',
            'extended_expiry',
        ),
        ('If the event is cancelled, the market is void.', 'void'),
        ('If the match is canceled, all positions are refunded.', 'void'),
        ('If the match is cancelled, this market will resolve 50-50.', '50_50'),
        ('If no data is released, the market resolves to No.', 'resolves_no'),
        (
            'If no data is available at the end of this period, all markets will '
            'resolve to the last fair price.',
            'fair_price',
        ),
        # actions stay distinct when several are stated
        (
            'If the data is delayed, the expiration is extended. If it is '
            'cancelled, the market is void. If no data is available, it resolves '
            'to the last fair price.',
            'extended_expiry,fair_price,void',
        ),
        # a trigger without a supported action, and an action without a trigger
        ('If the site is unavailable, a consensus of sources decides.', UNSPECIFIED),
        ('Any previously cancelled entries are excluded.', UNSPECIFIED),
        ('If the data is delayed, the panel extends its review.', UNSPECIFIED),
        ('Resolves on the change from the previous month.', UNSPECIFIED),
        ('The change is measured from the previous month.', UNSPECIFIED),
        ('Ties resolve 50-50.', UNSPECIFIED),
        ('The market closes at 8:29 AM ET.', UNSPECIFIED),
    ],
)
def test_delay_needs_trigger_and_action_in_one_clause(text, expected):
    assert extract_kalshi_terms({'rules_secondary': text}).delay == expected


def test_delay_trigger_in_one_sentence_does_not_borrow_another_action():
    text = 'If the release is cancelled, see the notice. The market is void for fraud.'
    assert extract_kalshi_terms({'rules_secondary': text}).delay == UNSPECIFIED


def test_delay_pair_with_different_actions_differs():
    kalshi = {'rules_secondary': 'If the release is cancelled, the market is void.'}
    poly = {'rules': 'If the release is cancelled, the market resolves 50-50.'}
    found = resolution_mismatches(kalshi, poly)
    assert [(m.field, m.kalshi, m.polymarket) for m in found] == [
        ('delay', 'void', '50_50')
    ]


# ── Revisions ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('Any revisions after the first release will not count.', 'first_release'),
        ('The initial print is used.', 'first_release'),
        ('The final revised figure is used.', 'revised'),
        ('Later revisions will be considered.', 'revised'),
        ('The official and final value is used.', UNSPECIFIED),
        ('The value is published monthly.', UNSPECIFIED),
    ],
)
def test_revisions(text, expected):
    assert _poly(text).revisions == expected


# ── Source ───────────────────────────────────────────────────────────────


def test_source_prefers_the_structured_field_over_the_text():
    both = extract_polymarket_terms(
        {
            'rules': 'Per the Bureau of Economic Analysis, see https://nasdaq.com/x.',
            'resolutionSource': 'https://www.bls.gov/cpi',
        }
    )
    assert both.source == 'bls.gov'
    kalshi = extract_kalshi_terms(
        {
            'rules_primary': 'Resolves per the Bureau of Economic Analysis.',
            'settlement_sources': [{'name': 'Federal Reserve', 'url': ''}],
        }
    )
    assert kalshi.source == 'federalreserve.gov'


def test_source_accepts_a_known_agency_name_in_the_explicit_field():
    assert (
        _poly('x', resolution_source='Bureau of Labor Statistics').source == 'bls.gov'
    )
    assert _poly('x', resolution_source='BLS').source == 'bls.gov'
    assert _poly('x', resolution_source='https://example.com/bea/').source == (
        'example.com'
    )
    assert _poly('x', resolution_source='see the bls site').source == UNSPECIFIED


def test_source_text_fallback_reads_only_source_clauses():
    named = extract_kalshi_terms(
        {'rules_primary': 'Per the Bureau of Labor Statistics. Resolves Yes.'}
    )
    assert named.source == UNSPECIFIED  # "per" is not a source clause
    cases = [
        ('Reported by the Bureau of Labor Statistics.', 'bls.gov'),
        ('As published by the BEA.', 'bea.gov'),
        ('The resolution source is https://data.example.org/gdp.', 'example.org'),
        ('Published at https://www.nasdaq.com/market-activity.', 'nasdaq.com'),
        ('According to the Census Bureau.', 'census.gov'),
        # linked or named, but not as the source
        ('See https://www.example.com/rules for the bracket table.', UNSPECIFIED),
        ('The BLS schedule is at https://www.bls.gov/schedule.', UNSPECIFIED),
        ('Bea will announce the winner.', UNSPECIFIED),
        ('The source is Bea, who will announce the winner.', UNSPECIFIED),
        ('Source Agency', UNSPECIFIED),
    ]
    for text, expected in cases:
        assert extract_kalshi_terms({'rules_primary': text}).source == expected, text


def test_source_acronyms_are_case_sensitive_and_ignore_url_paths():
    assert _poly('According to bls.').source == UNSPECIFIED
    assert _poly('According to the BLS.').source == 'bls.gov'
    # /bea/ inside a URL is a path, not the agency; the host is the domain
    linked = _poly('The source is https://example.com/bea/report.')
    assert linked.source == 'example.com'
    assert _poly('The source is https://example.com/BLS/report.').source == (
        'example.com'
    )


# ── Cut-off ──────────────────────────────────────────────────────────────


def test_cutoff_uses_rule_text_over_end_date_field():
    pair = _pair('sept-unemployment')
    poly = extract_polymarket_terms(pair['polymarket'])
    assert pair['polymarket']['end_date'] == '2026-10-02T08:30:00Z'
    assert (poly.cutoff, poly.cutoff_from) == ('2026-10-02T12:30:00Z', 'rules')
    kalshi = extract_kalshi_terms(pair['kalshi'])
    assert (kalshi.cutoff, kalshi.cutoff_from) == ('2026-10-02T12:29:00Z', 'field')
    assert not [m for m in _got(pair) if m[0] == 'cutoff']


def test_kalshi_rule_text_takes_precedence_over_a_conflicting_close_time():
    market = {
        'rules_primary': 'Resolves Yes if above 5.',
        'rules_secondary': 'The market closes at 8:29 AM ET on October 2, 2026.',
        'close_time': '2026-10-02T23:00:00Z',  # deliberately conflicting
    }
    terms = extract_kalshi_terms(market)
    assert (terms.cutoff, terms.cutoff_from) == ('2026-10-02T12:29:00Z', 'rules')
    # without a stated time the same field is used
    market['rules_secondary'] = 'The market closes on the day of the release.'
    terms = extract_kalshi_terms(market)
    assert (terms.cutoff, terms.cutoff_from) == ('2026-10-02T23:00:00Z', 'field')


def test_cutoff_falls_back_to_fields_when_rules_have_no_time():
    pair = dict(_pair('sept-unemployment'))
    poly = dict(pair['polymarket'], rules='Resolves on the BLS release.')
    found = resolution_mismatches(pair['kalshi'], poly)
    cutoff = next(m for m in found if m.field == 'cutoff')
    assert cutoff.kind == 'differs'
    assert (cutoff.kalshi, cutoff.polymarket) == (
        '2026-10-02T12:29:00Z',
        '2026-10-02T08:30:00Z',
    )
    assert 'from field' in cutoff.reason


@pytest.mark.parametrize('undated', ['Resolves Yes if above 5.', ''])
def test_raw_and_normalized_polymarket_fields_agree_on_undated_rules(undated):
    raw = {
        'description': undated,
        'resolutionSource': 'https://www.bls.gov/',
        'endDate': '2026-10-02T08:30:00Z',
    }
    normalized = {
        'rules': undated,
        'resolution_source': raw['resolutionSource'],
        'end_date': raw['endDate'],
    }
    terms = extract_polymarket_terms(raw)
    assert terms == extract_polymarket_terms(normalized)
    assert (terms.cutoff, terms.cutoff_from) == ('2026-10-02T08:30:00Z', 'field')
    assert terms.source == 'bls.gov'


def test_raw_and_normalized_dated_rules_agree():
    text = 'The data release is scheduled for October 2, 2026, at 8:30 AM ET.'
    raw = {'description': text, 'endDate': '2026-01-01T00:00:00Z'}
    terms = extract_polymarket_terms(raw)
    assert terms == extract_polymarket_terms(
        {'rules': text, 'end_date': raw['endDate']}
    )
    assert (terms.cutoff, terms.cutoff_from) == ('2026-10-02T12:30:00Z', 'rules')


def test_cutoff_time_zone_follows_daylight_saving():
    rules = 'The data release is scheduled for {date}, at 8:30 AM ET.'
    summer = _poly(rules.format(date='October 2, 2026'))
    winter = _poly(rules.format(date='December 4, 2026'))
    assert summer.cutoff == '2026-10-02T12:30:00Z'
    assert winter.cutoff == '2026-12-04T13:30:00Z'


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('Closes at 8:30 a.m. ET on October 2, 2026.', '2026-10-02T12:30:00Z'),
        ('Closes at 8:30 A.M. ET on October 2, 2026.', '2026-10-02T12:30:00Z'),
        ('Closes at 8 p.m. ET on Oct 2, 2026.', '2026-10-03T00:00:00Z'),
        ('Closes at 12:30 UTC on October 2, 2026.', '2026-10-02T12:30:00Z'),
        ('Closes at 18:00 ET on October 2, 2026.', '2026-10-02T22:00:00Z'),
        ('Closes at 08:00:30 UTC on October 2, 2026.', '2026-10-02T08:00:30Z'),
        ('Closes at 12:00 PM UTC on October 2, 2026.', '2026-10-02T12:00:00Z'),
        ('Closes at 12:00 AM UTC on October 2, 2026.', '2026-10-02T00:00:00Z'),
        ('Closes at 9:00 AM GMT+2 on October 2, 2026.', '2026-10-02T07:00:00Z'),
        ('Closes at 9:00 AM EST on October 2, 2026.', '2026-10-02T14:00:00Z'),
        ('Closes at 9:00 AM PT on October 2nd, 2026.', '2026-10-02T16:00:00Z'),
    ],
)
def test_cutoff_clock_forms(text, expected):
    assert _poly(text).cutoff == expected


def test_cutoff_dotted_meridiem_does_not_split_the_clause():
    text = 'Closes at 8:30 a.m. ET on October 2, 2026. Resolves Yes if above 4.'
    terms = _poly(text)
    assert (terms.cutoff, terms.ties) == ('2026-10-02T12:30:00Z', 'strict')


@pytest.mark.parametrize(
    'text',
    [
        'Closes at 2:30 AM ET on March 8, 2026.',  # skipped by the spring gap
        'Closes at 1:30 AM ET on November 1, 2026.',  # happens twice in the fall
        'Closes at 2:30 AM PT on March 8, 2026.',
        'Closes at 13:00 on October 2, 2026 UTC.',
        'Closes at 25:00 UTC on October 2, 2026.',
        'Closes at 8:30 AM ET on February 30, 2026.',
        'Closes at 8:30 AM XYZ on October 2, 2026.',
        'Closes at 8:30 AM on October 2, 2026.',
        'Closes at 8:30 AM ET.',
        'Closes on October 2, 2026.',
    ],
)
def test_cutoff_rejects_unreadable_or_ambiguous_local_times(text):
    assert _poly(text).cutoff == UNSPECIFIED
    # the venue field is used instead when there is one
    fallback = _poly(text, end_date='2026-05-05T00:00:00Z')
    assert (fallback.cutoff, fallback.cutoff_from) == (
        '2026-05-05T00:00:00Z',
        'field',
    )


def test_cutoff_accepts_the_same_local_times_with_an_explicit_offset():
    gap = 'Closes at 2:30 AM EST on March 8, 2026.'
    overlap_first = 'Closes at 1:30 AM EDT on November 1, 2026.'
    overlap_second = 'Closes at 1:30 AM EST on November 1, 2026.'
    assert _poly(gap).cutoff == '2026-03-08T07:30:00Z'
    assert _poly(overlap_first).cutoff == '2026-11-01T05:30:00Z'
    assert _poly(overlap_second).cutoff == '2026-11-01T06:30:00Z'
    assert _poly('Closes at 1:30 AM UTC-5 on November 1, 2026.').cutoff == (
        '2026-11-01T06:30:00Z'
    )


def test_cutoff_missing_tz_database_leaves_et_unspecified(monkeypatch):
    def missing(key):
        raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(resolution, 'ZoneInfo', missing)
    text = 'Closes at 8:30 AM ET on October 2, 2026.'
    assert _poly(text).cutoff == UNSPECIFIED
    assert _poly('Closes at 8:30 AM EDT on October 2, 2026.').cutoff == (
        '2026-10-02T12:30:00Z'
    )


def test_cutoff_other_zone_errors_are_not_swallowed(monkeypatch):
    def broken(key):
        raise RuntimeError(key)

    monkeypatch.setattr(resolution, 'ZoneInfo', broken)
    with pytest.raises(RuntimeError):
        _poly('Closes at 8:30 AM ET on October 2, 2026.')


def test_cutoff_window_uses_its_end():
    for text in (
        'Resolves Yes if X happens between January 9, 2026, 1:00 PM ET and '
        'December 31, 2026, 11:59 PM ET.',
        'Counts transactions from January 9, 2026, 1:00 PM ET to December 31, '
        '2026, 11:59 PM ET.',
        'Observed from 1:00 PM ET on January 9, 2026 until 11:59 PM ET on '
        'December 31, 2026.',
    ):
        assert _poly(text).cutoff == '2027-01-01T04:59:00Z', text


@pytest.mark.parametrize(
    'rules',
    [
        'The match was initially scheduled for December 6, 2026 at 1:00 AM ET.',
        'The previous report was published on September 4, 2026 at 8:30 AM ET.',
    ],
)
def test_cutoff_only_reads_closing_and_release_clauses(rules):
    terms = _poly(rules, end_date='2026-12-06T12:00:00Z')
    assert (terms.cutoff, terms.cutoff_from) == ('2026-12-06T12:00:00Z', 'field')


def test_cutoff_unreadable_clause_does_not_defer_to_a_later_one():
    rules = (
        'The market closes at 2:30 AM ET on March 8, 2026. The data release is '
        'scheduled for March 9, 2026, at 8:30 AM ET.'
    )
    terms = _poly(rules, end_date='2026-03-08T07:00:00Z')
    assert (terms.cutoff, terms.cutoff_from) == ('2026-03-08T07:00:00Z', 'field')


def test_cutoff_with_two_different_stated_instants_is_ambiguous():
    rules = (
        'The market closes at 8:29 AM ET on October 2, 2026. The data release '
        'is scheduled for October 2, 2026, at 8:35 AM ET.'
    )
    terms = _poly(rules, end_date='2026-10-02T12:31:00Z')
    assert (terms.cutoff, terms.cutoff_from) == ('2026-10-02T12:31:00Z', 'field')
    # one clause that names two instants, with no window, is ambiguous too
    one_clause = (
        'The market closes at 8:29 AM ET on October 2, 2026, or at 9:00 AM ET on '
        'October 9, 2026 if postponed.'
    )
    assert _poly(one_clause).cutoff == UNSPECIFIED
    # the same instant stated twice is not ambiguous
    twice = (
        'Closes at 8:29 AM ET on October 2, 2026. Expires 12:29 UTC on October 2, 2026.'
    )
    assert _poly(twice).cutoff == '2026-10-02T12:29:00Z'


# ── Comparison and tolerance ─────────────────────────────────────────────


def _cutoff_pair(kalshi_close: str):
    kalshi = {'rules_primary': 'x', 'close_time': kalshi_close}
    poly = {
        'rules': 'The data release is scheduled for October 2, 2026, at 8:30 AM ET.'
    }
    return kalshi, poly  # release 12:30:00Z


@pytest.mark.parametrize(
    ('close', 'reported'),
    [
        ('2026-10-02T12:30:00Z', False),  # same instant
        ('2026-10-02T12:29:00Z', False),  # the documented one-minute convention
        ('2026-10-02T12:28:59Z', False),  # 1:01, within the two-minute tolerance
        ('2026-10-02T12:28:00Z', False),  # exactly two minutes
        ('2026-10-02T12:27:59Z', True),  # 2:01
        ('2026-10-02T12:25:00Z', True),  # five minutes is no longer ignored
        ('2026-10-02T12:31:30Z', False),  # 1:30 after the release
        ('2026-10-02T12:32:01Z', True),
    ],
)
def test_cutoff_tolerance_boundary(close, reported):
    found = resolution_mismatches(*_cutoff_pair(close))
    assert [m.field for m in found] == (['cutoff'] if reported else [])


def test_cutoff_reports_keep_seconds_and_the_gap():
    found = resolution_mismatches(*_cutoff_pair('2026-10-02T12:27:59Z'))
    assert (found[0].kalshi, found[0].polymarket) == (
        '2026-10-02T12:27:59Z',
        '2026-10-02T12:30:00Z',
    )
    assert '0:02:01 apart' in found[0].reason


def test_cutoff_tolerance_is_a_documented_keyword_parameter():
    kalshi, poly = _cutoff_pair('2026-10-02T12:29:00Z')
    strict = resolution_mismatches(kalshi, poly, cutoff_tolerance=timedelta(0))
    assert [m.field for m in strict] == ['cutoff']
    wide = _cutoff_pair('2026-10-02T12:25:00Z')
    assert resolution_mismatches(*wide, cutoff_tolerance=timedelta(minutes=5)) == []
    with pytest.raises(TypeError):
        resolution_mismatches(kalshi, poly, timedelta(0))  # keyword only
    assert 'two minutes' in (resolution_mismatches.__doc__ or '')


def test_two_distinct_stated_deadlines_are_reported():
    kalshi = {'rules_secondary': 'The market closes at 8:29 AM ET on October 2, 2026.'}
    for later in ('8:33 AM', '8:35 AM', '9:30 AM'):
        poly = {
            'rules': f'Resolution uses data published by {later} ET on October 2, 2026.'
        }
        found = resolution_mismatches(kalshi, poly)
        assert [(m.field, m.kind) for m in found] == [('cutoff', 'differs')], later
        assert 'from rules' in found[0].reason
    near = {
        'rules': 'The data release is scheduled for October 2, 2026, at 8:30 AM ET.'
    }
    assert resolution_mismatches(kalshi, near) == []


# ── Mismatch kinds and public surface ────────────────────────────────────


def test_one_sided_and_both_stated_are_kept_apart():
    kalshi = {'rules_primary': 'Resolves Yes if above 5.', 'close_time': ''}
    silent = {'rules': 'Resolves Yes if the value is high.'}
    found = resolution_mismatches(kalshi, silent)
    assert [(m.field, m.kind) for m in found] == [('ties', 'one_side_unspecified')]
    assert 'Polymarket rules do not state ties' in found[0].reason

    inclusive = {'rules': 'Resolves Yes if at or above 5.'}
    found = resolution_mismatches(kalshi, inclusive)
    assert [(m.field, m.kind) for m in found] == [('ties', 'differs')]
    assert found[0].as_dict()['polymarket'] == 'inclusive'


def test_empty_markets_report_nothing_and_terms_are_unspecified():
    assert resolution_mismatches({}, {}) == []
    terms = extract_kalshi_terms({})
    assert all(getattr(terms, name) == UNSPECIFIED for name in FIELDS)
    assert terms.as_dict() == dict.fromkeys(FIELDS, UNSPECIFIED)


def test_public_api_keeps_helpers_private():
    assert sorted(resolution.__all__) == sorted(
        [
            'UNSPECIFIED',
            'ResolutionMismatch',
            'ResolutionTerms',
            'extract_kalshi_terms',
            'extract_polymarket_terms',
            'resolution_mismatches',
        ]
    )
    assert not hasattr(resolution, 'FIELDS')
    assert not hasattr(resolution, 'CUTOFF_TOLERANCE')

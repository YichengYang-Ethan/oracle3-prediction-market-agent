"""Tests for LivePolyMarketDataSource order book diffing and refresh batching."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from oracle3.data.live.live_data_source import LivePolyMarketDataSource
from oracle3.data.market_data_manager import MarketDataManager
from oracle3.events.events import OrderBookEvent


def _level(
    price: str | Decimal | float, size: str | Decimal | float
) -> SimpleNamespace:
    return SimpleNamespace(price=price, size=size)


def _book(
    bids: list[tuple[str | Decimal | float, str | Decimal | float]],
    asks: list[tuple[str | Decimal | float, str | Decimal | float]],
) -> SimpleNamespace:
    return SimpleNamespace(
        bids=[_level(p, s) for p, s in bids],
        asks=[_level(p, s) for p, s in asks],
    )


def _make_source(tmp_path, monkeypatch) -> LivePolyMarketDataSource:
    monkeypatch.setattr(
        'oracle3.data.live.live_data_source.ClobClient',
        lambda *args, **kwargs: MagicMock(),
    )
    return LivePolyMarketDataSource(
        event_cache_file=str(tmp_path / 'events_cache.jsonl'),
        polling_interval=60.0,
        orderbook_refresh_interval=0.0,
    )


class TestOrderBookDiffing:
    """Verify full-snapshot diffing, stale level removal, and price canonicalization."""

    def test_emits_zero_size_events_for_removed_levels(self, tmp_path, monkeypatch):
        source = _make_source(tmp_path, monkeypatch)
        mdm = MarketDataManager()

        first_events = source._process_order_book_to_events(
            'tok_yes',
            'Test Market',
            _book(
                bids=[('0.52', '100'), ('0.50', '200')],
                asks=[('0.55', '80'), ('0.58', '150')],
            ),
            no_token_id='tok_no',
        )
        for ev in first_events:
            mdm.process_orderbook_event(ev)
        assert len(first_events) == 4

        # Second snapshot removes bid@0.50 and ask@0.58, and updates ask@0.55 size
        second_events = source._process_order_book_to_events(
            'tok_yes',
            'Test Market',
            _book(
                bids=[('0.52', '100')],
                asks=[('0.55', '120')],
            ),
            no_token_id='tok_no',
        )
        for ev in second_events:
            mdm.process_orderbook_event(ev)

        by_key = {(e.side, e.price): e for e in second_events}
        assert set(by_key) == {
            ('bid', Decimal('0.50')),
            ('ask', Decimal('0.58')),
            ('ask', Decimal('0.55')),
        }
        assert by_key[('bid', Decimal('0.50'))].size == Decimal('0')
        assert by_key[('bid', Decimal('0.50'))].size_delta == Decimal('-200')
        assert by_key[('ask', Decimal('0.58'))].size == Decimal('0')
        assert by_key[('ask', Decimal('0.58'))].size_delta == Decimal('-150')
        assert by_key[('ask', Decimal('0.55'))].size == Decimal('120')
        assert by_key[('ask', Decimal('0.55'))].size_delta == Decimal('40')

        # No ghost keys remain in last_order_book_state
        assert source.last_order_book_state == {
            'tok_yes:0.52:bid': Decimal('100'),
            'tok_yes:0.55:ask': Decimal('120'),
        }
        # Downstream MarketDataManager order book has no stale levels
        ticker = second_events[0].ticker
        ob = mdm.order_books[ticker]
        assert [(lv.price, lv.size) for lv in ob.get_bids()] == [
            (Decimal('0.52'), Decimal('100'))
        ]
        assert [(lv.price, lv.size) for lv in ob.get_asks()] == [
            (Decimal('0.55'), Decimal('120'))
        ]

    def test_clears_entire_side_and_full_book_when_empty(self, tmp_path, monkeypatch):
        source = _make_source(tmp_path, monkeypatch)
        mdm = MarketDataManager()

        initial = source._process_order_book_to_events(
            'tok_empty',
            'Empty Test',
            _book(bids=[('0.50', '100'), ('0.49', '50')], asks=[('0.55', '75')]),
        )
        for ev in initial:
            mdm.process_orderbook_event(ev)

        # Bids completely cleared
        bid_clear = source._process_order_book_to_events(
            'tok_empty',
            'Empty Test',
            _book(bids=[], asks=[('0.55', '75')]),
        )
        for ev in bid_clear:
            mdm.process_orderbook_event(ev)

        bid_clear_map = {e.price: e for e in bid_clear}
        assert set(bid_clear_map) == {Decimal('0.50'), Decimal('0.49')}
        assert bid_clear_map[Decimal('0.50')].size == Decimal('0')
        assert bid_clear_map[Decimal('0.50')].size_delta == Decimal('-100')
        assert bid_clear_map[Decimal('0.49')].size == Decimal('0')
        assert bid_clear_map[Decimal('0.49')].size_delta == Decimal('-50')
        assert all(':bid' not in k for k in source.last_order_book_state)
        assert mdm.order_books[bid_clear[0].ticker].get_bids() == []

        # Asks also cleared (completely empty book snapshot)
        ask_clear = source._process_order_book_to_events(
            'tok_empty',
            'Empty Test',
            _book(bids=[], asks=[]),
        )
        for ev in ask_clear:
            mdm.process_orderbook_event(ev)

        assert len(ask_clear) == 1
        assert ask_clear[0].side == 'ask'
        assert ask_clear[0].price == Decimal('0.55')
        assert ask_clear[0].size == Decimal('0')
        assert ask_clear[0].size_delta == Decimal('-75')
        assert source.last_order_book_state == {}
        assert mdm.order_books[ask_clear[0].ticker].get_asks() == []

    @pytest.mark.asyncio
    async def test_price_string_normalization_across_poll_and_refresh(
        self, tmp_path, monkeypatch
    ):
        """'0.5' and '0.50' must map to one canonical key without spurious deletes."""
        source = _make_source(tmp_path, monkeypatch)
        mdm = MarketDataManager()

        first = source._process_order_book_to_events(
            'tok_norm',
            'Norm Market',
            _book(bids=[('0.5', '100')], asks=[('0.60', '50')]),
        )
        for ev in first:
            mdm.process_orderbook_event(ev)

        # Refresh uses trailing/stripped zeros for the exact same price levels
        await source._process_refresh_result(
            'tok_norm',
            first[0].ticker,
            _book(bids=[('0.50', '100')], asks=[('0.6', '70')]),
        )

        emitted: list[OrderBookEvent] = []
        while not source.event_queue.empty():
            emitted.append(source.event_queue.get_nowait())

        # Bid was unchanged (no spurious delete!); ask grew by +20
        assert len(emitted) == 1
        assert emitted[0].side == 'ask'
        assert emitted[0].price == Decimal('0.6')
        assert emitted[0].size == Decimal('70')
        assert emitted[0].size_delta == Decimal('20')
        for ev in emitted:
            mdm.process_orderbook_event(ev)
        assert source.last_order_book_state == {
            'tok_norm:0.5:bid': Decimal('100'),
            'tok_norm:0.6:ask': Decimal('70'),
        }

        ob = mdm.order_books[first[0].ticker]
        assert [(lv.price, lv.size) for lv in ob.get_bids()] == [
            (Decimal('0.5'), Decimal('100'))
        ]
        assert [(lv.price, lv.size) for lv in ob.get_asks()] == [
            (Decimal('0.6'), Decimal('70'))
        ]

    def test_zero_size_level_and_duplicate_price_entries_in_snapshot(
        self, tmp_path, monkeypatch
    ):
        source = _make_source(tmp_path, monkeypatch)

        source._process_order_book_to_events(
            'tok_dup',
            'Dup Market',
            _book(bids=[('0.50', '100')], asks=[]),
        )
        # Explicit zero size deletes the level and leaves no ghost key
        cleared = source._process_order_book_to_events(
            'tok_dup',
            'Dup Market',
            _book(bids=[('0.50', '0')], asks=[]),
        )
        assert len(cleared) == 1
        assert cleared[0].size == Decimal('0')
        assert cleared[0].size_delta == Decimal('-100')
        assert source.last_order_book_state == {}

        # Duplicate equivalent prices in one snapshot emit only one delta
        deduped = source._process_order_book_to_events(
            'tok_dup',
            'Dup Market',
            _book(bids=[('0.5', '30'), ('0.50', '40')], asks=[]),
        )
        assert len(deduped) == 1
        assert deduped[0].size == Decimal('40')
        assert deduped[0].size_delta == Decimal('40')
        assert source.last_order_book_state == {'tok_dup:0.5:bid': Decimal('40')}


class TestRefreshBatchRotation:
    """Verify rotating non-priority refresh never duplicates tokens."""

    @pytest.mark.asyncio
    async def test_fewer_non_priority_tokens_than_batch_size_fetches_each_once(
        self, tmp_path, monkeypatch
    ):
        source = _make_source(tmp_path, monkeypatch)
        for i in range(5):
            tid = f'tok_{i}'
            source._known_tickers[tid] = MagicMock(symbol=tid)
        source._refresh_offset = (
            2  # Non-zero starting offset must not cause wrap duplicates
        )

        fetched: list[str] = []
        done = asyncio.Event()

        async def fake_fetch(token_id: str):
            fetched.append(token_id)
            if len(fetched) >= 5:
                done.set()
            return None

        source._fetch_order_book = fake_fetch  # type: ignore[method-assign]

        task = asyncio.create_task(source._refresh_loop())
        await asyncio.wait_for(done.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(fetched) == 5
        assert set(fetched) == {f'tok_{i}' for i in range(5)}

    @pytest.mark.asyncio
    async def test_multi_round_rotation_covers_all_tokens_without_duplicates(
        self, tmp_path, monkeypatch
    ):
        source = _make_source(tmp_path, monkeypatch)
        all_ids = [f'tok_{i}' for i in range(25)]
        for tid in all_ids:
            source._known_tickers[tid] = MagicMock(symbol=tid)

        rounds: list[list[str]] = []
        current_round: list[str] = []
        rounds_done = asyncio.Event()

        async def fake_fetch(token_id: str):
            nonlocal current_round
            current_round.append(token_id)
            if len(rounds) == 0 and len(current_round) == 20:
                rounds.append(list(current_round))
                current_round = []
            elif len(rounds) == 1 and len(current_round) == 20:
                rounds.append(list(current_round))
                rounds_done.set()
            return None

        source._fetch_order_book = fake_fetch  # type: ignore[method-assign]

        task = asyncio.create_task(source._refresh_loop())
        await asyncio.wait_for(rounds_done.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(rounds) == 2
        assert len(rounds[0]) == len(set(rounds[0])) == 20
        assert len(rounds[1]) == len(set(rounds[1])) == 20
        assert rounds[0] == all_ids[:20]
        assert rounds[1] == all_ids[20:] + all_ids[:15]
        assert set(rounds[0]) | set(rounds[1]) == set(all_ids)
        assert source._refresh_offset == 15

    @pytest.mark.asyncio
    async def test_priority_and_non_priority_tokens_never_duplicated(
        self, tmp_path, monkeypatch
    ):
        source = _make_source(tmp_path, monkeypatch)
        for i in range(5):
            tid = f'tok_{i}'
            source._known_tickers[tid] = MagicMock(symbol=tid)
        source.watch_token('tok_0')
        source.watch_token('tok_1')

        fetched: list[str] = []
        done = asyncio.Event()

        async def fake_fetch(token_id: str):
            fetched.append(token_id)
            if len(fetched) >= 5:
                done.set()
            return None

        source._fetch_order_book = fake_fetch  # type: ignore[method-assign]

        task = asyncio.create_task(source._refresh_loop())
        await asyncio.wait_for(done.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(fetched) == 5
        assert set(fetched[:2]) == {'tok_0', 'tok_1'}
        assert set(fetched[2:]) == {'tok_2', 'tok_3', 'tok_4'}

"""Tests for DFlowDataSource."""

import json
from decimal import Decimal

import pytest

from oracle3.data.live.dflow_data_source import DFlowDataSource
from oracle3.data.live.kalshi_data_source import LiveKalshiDataSource
from oracle3.data.market_data_manager import MarketDataManager
from oracle3.events.events import OrderBookEvent
from oracle3.ticker.ticker import KalshiTicker, SolanaTicker


@pytest.fixture
def data_source(tmp_path):
    cache = str(tmp_path / 'test_cache.jsonl')
    return DFlowDataSource(
        polling_interval=1.0,
        event_cache_file=cache,
        reprocess_on_start=True,
    )


def test_init(data_source):
    assert data_source.polling_interval == 1.0
    assert len(data_source.processed_event_tickers) == 0


def test_market_to_order_book_events(data_source):
    market = {
        'ticker': 'TEST_MKT',
        'title': 'Will X happen?',
        'yesBid': 0.45,
        'yesAsk': 0.55,
        '_event_ticker': 'EVT1',
        '_series_ticker': 'SER1',
    }
    events = data_source._market_to_order_book_events(market)
    assert len(events) == 2
    assert all(isinstance(e, OrderBookEvent) for e in events)
    assert isinstance(events[0].ticker, SolanaTicker)
    assert events[0].ticker.symbol == 'TEST_MKT'


def test_market_to_order_book_no_price_change(data_source):
    market = {
        'ticker': 'TEST_MKT',
        'yesBid': 0.50,
        'yesAsk': 0.60,
        '_event_ticker': 'EVT1',
        '_series_ticker': 'SER1',
    }
    # First call populates
    events1 = data_source._market_to_order_book_events(market)
    assert len(events1) == 2
    # Same prices → still emits events but with size_delta=0
    events2 = data_source._market_to_order_book_events(market)
    assert len(events2) == 2
    assert all(e.size_delta == 0 for e in events2)


def test_cache_loading(tmp_path):
    cache = tmp_path / 'cache.jsonl'
    cache.write_text(json.dumps({'event_ticker': 'EVT_CACHED'}) + '\n')
    ds = DFlowDataSource(
        event_cache_file=str(cache),
        reprocess_on_start=False,
    )
    assert 'EVT_CACHED' in ds.processed_event_tickers
    assert 'EVT_CACHED' in ds._news_fetched_events


@pytest.mark.asyncio
async def test_start_stop(data_source):
    await data_source.start()
    assert data_source._poll_task is not None
    await data_source.stop()
    assert data_source._poll_task.done()


@pytest.mark.asyncio
async def test_get_next_event_timeout(data_source):
    result = await data_source.get_next_event()
    assert result is None


def test_dflow_repricing_evicts_superseded_levels_without_crossing_book(data_source):
    manager = MarketDataManager()
    ticker = SolanaTicker(
        symbol='SOL_MKT',
        name='Will SOL hit target?',
        market_ticker='SOL_MKT',
        event_ticker='EVT1',
        series_ticker='SER1',
    )

    for bid, ask in ((0.60, 0.62), (0.45, 0.47), (0.70, 0.72)):
        events = data_source._market_to_order_book_events(
            {
                'ticker': 'SOL_MKT',
                'title': 'Will SOL hit target?',
                'yesBid': bid,
                'yesAsk': ask,
                '_event_ticker': 'EVT1',
                '_series_ticker': 'SER1',
            }
        )
        for ev in events:
            manager.process_orderbook_event(ev)
            best_bid = manager.get_best_bid(ticker)
            best_ask = manager.get_best_ask(ticker)
            if best_bid is not None and best_ask is not None:
                assert best_bid.price < best_ask.price

        best_bid = manager.get_best_bid(ticker)
        best_ask = manager.get_best_ask(ticker)
        assert best_bid is not None and best_bid.price == Decimal(str(bid))
        assert best_ask is not None and best_ask.price == Decimal(str(ask))
        assert len(manager.order_books[ticker].bids) == 1
        assert len(manager.order_books[ticker].asks) == 1


def test_kalshi_repricing_and_zero_quote_evict_stale_levels():
    kalshi_ds = LiveKalshiDataSource.__new__(LiveKalshiDataSource)
    kalshi_ds.last_prices = {}
    manager = MarketDataManager()
    ticker = KalshiTicker(
        symbol='KXBTC',
        name='BTC above threshold',
        market_ticker='KXBTC',
        event_ticker='EVTBTC',
        series_ticker='SERBTC',
    )

    for bid_c, ask_c in ((60, 62), (45, 47), (70, 72)):
        events = kalshi_ds._market_to_order_book_events(
            {
                'ticker': 'KXBTC',
                'title': 'BTC above threshold',
                'event_ticker': 'EVTBTC',
                'series_ticker': 'SERBTC',
                'yes_bid': bid_c,
                'yes_ask': ask_c,
            }
        )
        for ev in events:
            manager.process_orderbook_event(ev)
            best_bid = manager.get_best_bid(ticker)
            best_ask = manager.get_best_ask(ticker)
            if best_bid is not None and best_ask is not None:
                assert best_bid.price < best_ask.price

        best_bid = manager.get_best_bid(ticker)
        best_ask = manager.get_best_ask(ticker)
        assert best_bid is not None and best_bid.price == Decimal(bid_c) / Decimal(
            '100'
        )
        assert best_ask is not None and best_ask.price == Decimal(ask_c) / Decimal(
            '100'
        )
        assert len(manager.order_books[ticker].bids) == 1
        assert len(manager.order_books[ticker].asks) == 1

    # Pulled bid (yes_bid=0) clears resting bid level instead of stranding stale quote
    clear_events = kalshi_ds._market_to_order_book_events(
        {
            'ticker': 'KXBTC',
            'title': 'BTC above threshold',
            'event_ticker': 'EVTBTC',
            'series_ticker': 'SERBTC',
            'yes_bid': 0,
            'yes_ask': 72,
        }
    )
    for ev in clear_events:
        manager.process_orderbook_event(ev)
    assert manager.get_best_bid(ticker) is None
    best_ask = manager.get_best_ask(ticker)
    assert best_ask is not None and best_ask.price == Decimal('0.72')

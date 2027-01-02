"""Tests for PremiumDecayStrategy.

Uses mock traders and synthetic PriceChangeEvents to verify NO-side pricing,
ticker routing, position-quantity tracking, and exit decision logging.
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from oracle3.events.events import PriceChangeEvent
from oracle3.strategy.contrib.premium_decay_strategy import PremiumDecayStrategy
from oracle3.ticker.ticker import PolyMarketTicker, Ticker
from oracle3.trader.types import (
    Order,
    OrderStatus,
    PlaceOrderResult,
    TradeSide,
)


def _make_ticker(symbol: str = 'DECAY_YES', no_symbol: str | None = None) -> Ticker:
    ticker = MagicMock(spec=Ticker)
    ticker.symbol = symbol
    ticker.name = f'Test Market {symbol}'
    if no_symbol is None:
        ticker.get_no_ticker = MagicMock(return_value=None)
    else:
        ticker.get_no_ticker = MagicMock(
            return_value=PolyMarketTicker(
                symbol=no_symbol,
                name=f'Test Market {symbol}',
                token_id=no_symbol,
            )
        )
    return ticker


def _make_event(ticker: Ticker, price: float) -> PriceChangeEvent:
    return PriceChangeEvent(ticker=ticker, price=Decimal(str(price)))


def _make_order_result(
    side: TradeSide,
    ticker: Ticker,
    limit_price: Decimal,
    filled_qty: Decimal,
    requested_qty: Decimal | None = None,
) -> PlaceOrderResult:
    qty = requested_qty if requested_qty is not None else filled_qty
    if filled_qty <= 0:
        order = Order(
            status=OrderStatus.PLACED,
            side=side,
            ticker=ticker,
            limit_price=limit_price,
            filled_quantity=Decimal('0'),
            average_price=Decimal('0'),
            trades=[],
            remaining=qty,
            commission=Decimal('0'),
        )
        return PlaceOrderResult(order=order)
    remaining = max(Decimal('0'), qty - filled_qty)
    status = OrderStatus.FILLED if remaining == 0 else OrderStatus.PARTIALLY_FILLED
    order = Order(
        status=status,
        side=side,
        ticker=ticker,
        limit_price=limit_price,
        filled_quantity=filled_qty,
        average_price=limit_price,
        trades=[],
        remaining=remaining,
        commission=Decimal('0'),
    )
    return PlaceOrderResult(order=order)


def _make_trader() -> MagicMock:
    trader = MagicMock()
    trader.place_order = AsyncMock(
        side_effect=lambda side, t, p, q: _make_order_result(side, t, p, q)
    )
    trader.market_data = MagicMock()
    return trader


class TestPremiumDecayStrategy:
    """Regression and lifecycle tests for PremiumDecayStrategy."""

    @pytest.mark.asyncio
    async def test_buy_no_skips_when_no_ticker_unavailable(self, monkeypatch):
        """Entry must skip rather than silently buy YES when no NO ticker exists."""
        now = 1_000_000.0
        monkeypatch.setattr(
            'oracle3.strategy.contrib.premium_decay_strategy.time.time', lambda: now
        )
        s = PremiumDecayStrategy(
            min_premium=0.03,
            trade_size=Decimal('25'),
            cooldown_seconds=0,
        )
        ticker = _make_ticker('YES_ONLY', no_symbol=None)
        trader = _make_trader()

        # First observation sets _first_seen; advance 2 days so tau ~= 0.933 in [0.4, 0.95]
        await s.process_event(_make_event(ticker, price=0.65), trader)
        now += 2 * 86400
        await s.process_event(_make_event(ticker, price=0.65), trader)

        trader.place_order.assert_not_called()
        assert s._positions['YES_ONLY'] == 'flat'
        decisions = s.get_decisions()
        assert len(decisions) == 1
        assert decisions[0].action == 'BUY_NO'
        assert decisions[0].executed is False

    @pytest.mark.asyncio
    async def test_buy_no_uses_no_ticker_complement_price_and_quantity(
        self, monkeypatch
    ):
        """Entry must place BUY on the NO ticker at (1 - yes_price) and size by NO price."""
        now = 1_000_000.0
        monkeypatch.setattr(
            'oracle3.strategy.contrib.premium_decay_strategy.time.time', lambda: now
        )
        s = PremiumDecayStrategy(
            min_premium=0.03,
            trade_size=Decimal('25'),
            cooldown_seconds=0,
        )
        yes_ticker = PolyMarketTicker(
            symbol='DECAY_YES',
            name='Decay Market',
            token_id='DECAY_YES',
            no_token_id='DECAY_NO',
        )
        no_ticker = yes_ticker.get_no_ticker()
        assert no_ticker is not None
        trader = _make_trader()

        await s.process_event(_make_event(yes_ticker, price=0.65), trader)
        now += 2 * 86400
        await s.process_event(_make_event(yes_ticker, price=0.65), trader)

        trader.place_order.assert_awaited_once()
        side, trade_ticker, limit_price, qty = trader.place_order.call_args.args
        assert side == TradeSide.BUY
        assert trade_ticker == no_ticker
        assert limit_price == Decimal('0.35')
        assert qty == Decimal('25') / Decimal('0.35')
        assert s._positions['DECAY_YES'] == 'decay_long'

    @pytest.mark.asyncio
    async def test_exit_uses_no_complement_price_actual_qty_and_records_entry_premium(
        self, monkeypatch
    ):
        """Exit must sell NO at (1 - yes_price) for actual filled qty and log real entry_premium."""
        now = 1_000_000.0
        monkeypatch.setattr(
            'oracle3.strategy.contrib.premium_decay_strategy.time.time', lambda: now
        )
        s = PremiumDecayStrategy(
            min_premium=0.03,
            min_exit_tau=0.05,
            trade_size=Decimal('25'),
            cooldown_seconds=0,
        )
        yes_ticker = PolyMarketTicker(
            symbol='DECAY_YES',
            name='Decay Market',
            token_id='DECAY_YES',
            no_token_id='DECAY_NO',
        )
        no_ticker = yes_ticker.get_no_ticker()
        assert no_ticker is not None

        calls: list[tuple[TradeSide, Ticker, Decimal, Decimal]] = []
        partial_entry_qty: Decimal | None = None

        async def fake_place_order(side, t, p, q):
            nonlocal partial_entry_qty
            calls.append((side, t, p, q))
            if len(calls) == 1:
                partial_entry_qty = q * Decimal('0.6')
                return _make_order_result(
                    side, t, p, partial_entry_qty, requested_qty=q
                )
            return _make_order_result(side, t, p, q)

        trader = _make_trader()
        trader.place_order = AsyncMock(side_effect=fake_place_order)

        # Enter BUY_NO at YES = 0.65 (NO = 0.35) with 60% partial fill
        await s.process_event(_make_event(yes_ticker, price=0.65), trader)
        now += 2 * 86400
        await s.process_event(_make_event(yes_ticker, price=0.65), trader)
        assert s._positions['DECAY_YES'] == 'decay_long'
        assert partial_entry_qty is not None
        entry_premium = s._entry_premiums['DECAY_YES']
        assert entry_premium > 0.0

        # Advance past min_exit_tau and exit at asymmetric YES = 0.55 (NO = 0.45)
        now += 29 * 86400
        await s.process_event(_make_event(yes_ticker, price=0.55), trader)

        assert len(calls) == 2
        exit_side, exit_ticker, exit_price, exit_qty = calls[1]
        assert exit_side == TradeSide.SELL
        assert exit_ticker == no_ticker
        assert exit_price == Decimal('0.45')
        assert exit_qty == partial_entry_qty
        assert s._positions['DECAY_YES'] == 'flat'

        exit_decision = s.get_decisions()[-1]
        assert exit_decision.action == 'CLOSE_DECAY_LONG'
        assert exit_decision.executed is True
        assert exit_decision.signal_values['entry_premium'] == pytest.approx(
            entry_premium
        )

    @pytest.mark.asyncio
    async def test_exit_never_falls_back_to_selling_yes_when_no_ticker_missing(
        self, monkeypatch
    ):
        """Exit must refuse to sell YES if no NO ticker is available and keep entry_premium."""
        now = 1_000_000.0
        monkeypatch.setattr(
            'oracle3.strategy.contrib.premium_decay_strategy.time.time', lambda: now
        )
        s = PremiumDecayStrategy(cooldown_seconds=0)
        s._positions['YES_ONLY'] = 'decay_long'
        s._entry_times['YES_ONLY'] = now - 100
        s._entry_premiums['YES_ONLY'] = 0.075

        ticker = _make_ticker('YES_ONLY', no_symbol=None)
        trader = _make_trader()

        # Premium reversal triggers exit attempt
        await s.process_event(_make_event(ticker, price=0.85), trader)

        trader.place_order.assert_not_called()
        assert s._positions['YES_ONLY'] == 'decay_long'
        decision = s.get_decisions()[-1]
        assert decision.action == 'CLOSE_DECAY_LONG'
        assert decision.executed is False
        assert decision.signal_values['entry_premium'] == pytest.approx(0.075)

    @pytest.mark.asyncio
    async def test_partial_exit_updates_remaining_qty_and_preserves_entry_premium(
        self, monkeypatch
    ):
        """Partial exits must keep remaining position open and still record entry_premium."""
        now = 1_000_000.0
        monkeypatch.setattr(
            'oracle3.strategy.contrib.premium_decay_strategy.time.time', lambda: now
        )
        s = PremiumDecayStrategy(
            min_premium=0.03,
            min_exit_tau=0.05,
            trade_size=Decimal('25'),
            cooldown_seconds=0,
        )
        yes_ticker = PolyMarketTicker(
            symbol='PART_DECAY',
            name='Partial Decay Market',
            token_id='PART_DECAY',
            no_token_id='PART_DECAY_NO',
        )
        calls: list[tuple[TradeSide, Ticker, Decimal, Decimal]] = []

        async def fake_place_order(side, t, p, q):
            calls.append((side, t, p, q))
            if len(calls) == 2:
                return _make_order_result(
                    side, t, p, q * Decimal('0.4'), requested_qty=q
                )
            return _make_order_result(side, t, p, q)

        trader = _make_trader()
        trader.place_order = AsyncMock(side_effect=fake_place_order)

        await s.process_event(_make_event(yes_ticker, price=0.65), trader)
        now += 2 * 86400
        await s.process_event(_make_event(yes_ticker, price=0.65), trader)
        entry_qty = calls[0][3]
        entry_premium = s._entry_premiums['PART_DECAY']

        # First exit partially closes 40%
        now += 29 * 86400
        await s.process_event(_make_event(yes_ticker, price=0.55), trader)
        assert len(calls) == 2
        assert calls[1][3] == entry_qty
        assert s._positions['PART_DECAY'] == 'decay_long'
        assert s._entry_quantities['PART_DECAY'] == entry_qty * Decimal('0.6')
        first_exit = s.get_decisions()[-1]
        assert first_exit.executed is True
        assert first_exit.signal_values['entry_premium'] == pytest.approx(entry_premium)

        # Second exit closes remaining 60%
        now += 10
        await s.process_event(_make_event(yes_ticker, price=0.55), trader)
        assert len(calls) == 3
        assert calls[2][3] == entry_qty * Decimal('0.6')
        assert s._positions['PART_DECAY'] == 'flat'
        assert 'PART_DECAY' not in s._entry_quantities
        second_exit = s.get_decisions()[-1]
        assert second_exit.executed is True
        assert second_exit.signal_values['entry_premium'] == pytest.approx(
            entry_premium
        )

    @pytest.mark.asyncio
    async def test_unfilled_exit_preserves_position_and_logs_entry_premium(
        self, monkeypatch
    ):
        """An unfilled exit attempt must keep position state and record real entry_premium."""
        now = 1_000_000.0
        monkeypatch.setattr(
            'oracle3.strategy.contrib.premium_decay_strategy.time.time', lambda: now
        )
        s = PremiumDecayStrategy(
            min_premium=0.03,
            min_exit_tau=0.05,
            trade_size=Decimal('25'),
            cooldown_seconds=0,
        )
        yes_ticker = PolyMarketTicker(
            symbol='UNFILLED_YES',
            name='Unfilled Market',
            token_id='UNFILLED_YES',
            no_token_id='UNFILLED_NO',
        )
        calls = 0

        async def fake_place_order(side, t, p, q):
            nonlocal calls
            calls += 1
            if calls == 2:
                return _make_order_result(side, t, p, Decimal('0'), requested_qty=q)
            return _make_order_result(side, t, p, q)

        trader = _make_trader()
        trader.place_order = AsyncMock(side_effect=fake_place_order)

        await s.process_event(_make_event(yes_ticker, price=0.65), trader)
        now += 2 * 86400
        await s.process_event(_make_event(yes_ticker, price=0.65), trader)
        entry_premium = s._entry_premiums['UNFILLED_YES']

        now += 29 * 86400
        await s.process_event(_make_event(yes_ticker, price=0.55), trader)

        assert calls == 2
        assert s._positions['UNFILLED_YES'] == 'decay_long'
        decision = s.get_decisions()[-1]
        assert decision.action == 'CLOSE_DECAY_LONG'
        assert decision.executed is False
        assert decision.signal_values['entry_premium'] == pytest.approx(entry_premium)

    @pytest.mark.asyncio
    async def test_ignores_extreme_prices_and_paused_state(self, monkeypatch):
        """Extreme prices and paused state must never submit orders."""
        now = 1_000_000.0
        monkeypatch.setattr(
            'oracle3.strategy.contrib.premium_decay_strategy.time.time', lambda: now
        )
        ticker = PolyMarketTicker(
            symbol='EXTREME', name='Extreme', token_id='EXTREME', no_token_id='EXT_NO'
        )
        trader = _make_trader()

        s = PremiumDecayStrategy(cooldown_seconds=0)
        for extreme_price in (0.005, 0.995):
            await s.process_event(_make_event(ticker, price=extreme_price), trader)
        trader.place_order.assert_not_called()

        s.set_paused(True)
        await s.process_event(_make_event(ticker, price=0.65), trader)
        now += 2 * 86400
        await s.process_event(_make_event(ticker, price=0.65), trader)
        trader.place_order.assert_not_called()

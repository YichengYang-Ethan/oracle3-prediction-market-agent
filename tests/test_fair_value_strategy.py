"""Tests for FairValueStrategy and PremiumDecayStrategy.

Uses mock traders and events to verify strategy logic without
requiring live market connections.
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from oracle3.events.events import PriceChangeEvent
from oracle3.pricing.fair_value import FairValueEstimate
from oracle3.pricing.greeks import kelly_fraction as model_kelly
from oracle3.strategy.contrib.fair_value_strategy import FairValueStrategy
from oracle3.strategy.contrib.premium_decay_strategy import PremiumDecayStrategy
from oracle3.ticker.ticker import PolyMarketTicker, Ticker
from oracle3.trader.types import (
    Order,
    OrderStatus,
    PlaceOrderResult,
    TradeSide,
)


def _make_ticker(symbol: str = 'TEST_YES') -> Ticker:
    """Create a minimal mock ticker."""
    ticker = MagicMock(spec=Ticker)
    ticker.symbol = symbol
    ticker.name = f'Test Market {symbol}'
    ticker.get_no_ticker = MagicMock(return_value=None)
    return ticker


def _make_event(ticker: Ticker, price: float = 0.55) -> PriceChangeEvent:
    """Create a price change event."""
    return PriceChangeEvent(ticker=ticker, price=Decimal(str(price)))


def _make_trader(bid: float = 0.54, ask: float = 0.56) -> MagicMock:
    """Create a mock trader with basic market data."""
    trader = MagicMock()
    trader.place_order = AsyncMock(return_value=True)

    # Mock market data
    market_data = MagicMock()
    bid_obj = MagicMock()
    bid_obj.price = Decimal(str(bid))
    bid_obj.size = Decimal('100')
    ask_obj = MagicMock()
    ask_obj.price = Decimal(str(ask))
    ask_obj.size = Decimal('100')
    market_data.get_best_bid = MagicMock(return_value=bid_obj)
    market_data.get_best_ask = MagicMock(return_value=ask_obj)
    trader.market_data = market_data

    return trader


class TestFairValueStrategy:
    """Test the fair value divergence strategy."""

    def test_initialization(self):
        s = FairValueStrategy(min_edge=0.01)
        assert s.name == 'fair_value_divergence'
        assert s._min_edge == 0.01

    @pytest.mark.asyncio
    async def test_ignores_extreme_prices(self):
        """Prices near 0 or 1 should be skipped."""
        s = FairValueStrategy()
        ticker = _make_ticker()
        trader = _make_trader()

        event_low = _make_event(ticker, price=0.005)
        await s.process_event(event_low, trader)
        trader.place_order.assert_not_called()

        event_high = _make_event(ticker, price=0.995)
        await s.process_event(event_high, trader)
        trader.place_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_records_decisions(self):
        """Strategy should record decisions even on HOLD."""
        s = FairValueStrategy(min_edge=100.0)  # very high threshold
        ticker = _make_ticker()
        trader = _make_trader()
        event = _make_event(ticker, price=0.55)

        await s.process_event(event, trader)
        # With very high threshold, should hold

    @pytest.mark.asyncio
    async def test_paused_does_nothing(self):
        s = FairValueStrategy()
        s.set_paused(True)
        ticker = _make_ticker()
        trader = _make_trader()
        event = _make_event(ticker, price=0.55)

        await s.process_event(event, trader)
        trader.place_order.assert_not_called()

    def test_supports_auto_tune(self):
        assert FairValueStrategy.supports_auto_tune() is True

    def test_param_schema(self):
        schema = FairValueStrategy.param_schema()
        assert 'min_edge' in schema
        assert 'max_kelly' in schema
        assert 'base_trade_size' in schema

    @staticmethod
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

    @pytest.mark.asyncio
    async def test_buy_no_skips_when_no_ticker_unavailable(self):
        """BUY_NO must not silently fall back to buying the YES ticker."""
        s = FairValueStrategy(min_edge=0.01, min_confidence=0.0, cooldown_seconds=0)
        ticker = _make_ticker('YES_ONLY')
        ticker.get_no_ticker = MagicMock(return_value=None)
        trader = _make_trader(bid=0.79, ask=0.81)
        trader.place_order = AsyncMock(
            side_effect=lambda side, t, p, q: self._make_order_result(side, t, p, q)
        )

        event = _make_event(ticker, price=0.80)
        await s.process_event(event, trader)

        trader.place_order.assert_not_called()
        assert s._positions[ticker.symbol] == 'flat'
        decisions = s.get_decisions()
        assert len(decisions) == 1
        assert decisions[0].action == 'BUY_NO'
        assert decisions[0].executed is False

    @pytest.mark.asyncio
    async def test_buy_no_uses_complement_price_and_quantity(self):
        """BUY_NO must price and size using (1 - market_price) on the NO ticker."""
        s = FairValueStrategy(
            min_edge=0.01,
            min_confidence=0.0,
            max_kelly=0.05,
            base_trade_size=Decimal('25'),
            cooldown_seconds=0,
        )
        yes_ticker = PolyMarketTicker(
            symbol='MKT_YES',
            name='Test Market',
            token_id='MKT_YES',
            no_token_id='MKT_NO',
        )
        no_ticker = yes_ticker.get_no_ticker()
        assert no_ticker is not None

        trader = _make_trader(bid=0.79, ask=0.81)
        trader.place_order = AsyncMock(
            side_effect=lambda side, t, p, q: self._make_order_result(side, t, p, q)
        )

        # At YES = 0.80, risk_premium > 0 (market overpriced -> BUY_NO at 0.20)
        event = _make_event(yes_ticker, price=0.80)
        await s.process_event(event, trader)

        trader.place_order.assert_awaited_once()
        side, trade_ticker, limit_price, qty = trader.place_order.call_args.args
        assert side == TradeSide.BUY
        assert trade_ticker == no_ticker
        assert limit_price == Decimal('0.2')
        est = s._entry_estimates['MKT_YES']
        expected_kelly = min(
            abs(model_kelly(0.80, est.lambda_adjusted, float(s._fee_rate))),
            s._max_kelly,
        )
        expected_size = Decimal('25') * Decimal(str(max(expected_kelly, 0.01)))
        expected_qty = expected_size / Decimal('0.2')
        assert qty == expected_qty
        assert s._positions['MKT_YES'] == 'long_no'

    @pytest.mark.asyncio
    async def test_exit_long_no_uses_no_ticker_complement_price_and_actual_qty(
        self, monkeypatch
    ):
        """Closing a LONG_NO position must sell NO at (1 - yes_price) for actual filled qty."""
        now = 1_000_000.0
        monkeypatch.setattr(
            'oracle3.strategy.contrib.fair_value_strategy.time.time', lambda: now
        )
        s = FairValueStrategy(
            min_edge=0.01,
            exit_edge=0.002,
            min_confidence=0.0,
            max_kelly=0.05,
            base_trade_size=Decimal('25'),
            max_hold_seconds=60,
            cooldown_seconds=0,
        )
        yes_ticker = PolyMarketTicker(
            symbol='MKT_YES',
            name='Test Market',
            token_id='MKT_YES',
            no_token_id='MKT_NO',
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
                return self._make_order_result(
                    side, t, p, partial_entry_qty, requested_qty=q
                )
            return self._make_order_result(side, t, p, q)

        trader = _make_trader(bid=0.79, ask=0.81)
        trader.place_order = AsyncMock(side_effect=fake_place_order)

        # Enter LONG_NO at YES = 0.80 (NO = 0.20, risk_premium > min_edge)
        await s.process_event(_make_event(yes_ticker, price=0.80), trader)
        assert s._positions['MKT_YES'] == 'long_no'
        assert partial_entry_qty is not None
        assert partial_entry_qty < calls[0][3]

        # Advance past max_hold_seconds and exit at asymmetric YES = 0.75 (NO = 0.25)
        now += 61.0
        await s.process_event(_make_event(yes_ticker, price=0.75), trader)

        assert len(calls) == 2
        exit_side, exit_ticker, exit_price, exit_qty = calls[1]
        assert exit_side == TradeSide.SELL
        assert exit_ticker == no_ticker
        assert exit_price == Decimal('0.25')
        assert exit_qty == partial_entry_qty
        assert s._positions['MKT_YES'] == 'flat'

    @pytest.mark.asyncio
    async def test_exit_long_no_never_falls_back_to_selling_yes(self):
        """If LONG_NO cannot resolve a NO ticker at exit, it must skip rather than sell YES."""
        s = FairValueStrategy(
            min_edge=0.01, exit_edge=0.12, min_confidence=0.0, cooldown_seconds=0
        )
        s._positions['YES_ONLY'] = 'long_no'

        ticker = _make_ticker('YES_ONLY')
        ticker.get_no_ticker = MagicMock(return_value=None)
        trader = _make_trader(bid=0.49, ask=0.51)
        trader.place_order = AsyncMock(
            side_effect=lambda side, t, p, q: self._make_order_result(side, t, p, q)
        )

        await s.process_event(_make_event(ticker, price=0.50), trader)

        trader.place_order.assert_not_called()
        assert s._positions['YES_ONLY'] == 'long_no'
        decisions = s.get_decisions()
        assert len(decisions) == 1
        assert decisions[-1].action == 'CLOSE_LONG_NO'
        assert decisions[-1].executed is False

    @pytest.mark.asyncio
    async def test_exit_long_yes_uses_clamped_and_kelly_scaled_quantity(self):
        """Closing a LONG_YES position must sell the actual clamped/Kelly entry quantity."""
        s = FairValueStrategy(
            min_edge=0.01,
            exit_edge=0.05,
            min_confidence=0.0,
            max_kelly=0.50,
            base_trade_size=Decimal('500'),
            cooldown_seconds=0,
        )
        ticker = _make_ticker('YES_SCALE')
        calls: list[tuple[TradeSide, Ticker, Decimal, Decimal]] = []

        async def fake_place_order(side, t, p, q):
            calls.append((side, t, p, q))
            return self._make_order_result(side, t, p, q)

        trader = _make_trader(bid=0.39, ask=0.41)
        trader.place_order = AsyncMock(side_effect=fake_place_order)

        estimates = iter(
            [
                FairValueEstimate(
                    market_price=0.40,
                    fair_value=0.55,
                    risk_premium=-0.15,
                    mispricing_signal=0.0,
                    lambda_base=-0.38,
                    lambda_adjusted=-0.38,
                    confidence=0.8,
                    category='default',
                    volume_tier='medium',
                    is_premium_alpha_target=True,
                ),
                FairValueEstimate(
                    market_price=0.60,
                    fair_value=0.60,
                    risk_premium=0.0,
                    mispricing_signal=0.0,
                    lambda_base=0.0,
                    lambda_adjusted=0.0,
                    confidence=0.8,
                    category='default',
                    volume_tier='medium',
                    is_premium_alpha_target=True,
                ),
            ]
        )
        s._estimator.estimate = MagicMock(side_effect=lambda **kwargs: next(estimates))

        # Entry at YES = 0.40 (risk_premium < 0 -> BUY_YES); size clamped to Decimal('100')
        await s.process_event(_make_event(ticker, price=0.40), trader)
        assert len(calls) == 1
        entry_qty = calls[0][3]
        assert entry_qty == Decimal('100') / Decimal('0.4')

        # Exit at YES = 0.60 -> must sell exact entry_qty, not base_size / 0.60
        await s.process_event(_make_event(ticker, price=0.60), trader)
        assert len(calls) == 2
        assert calls[1][0] == TradeSide.SELL
        assert calls[1][1] == ticker
        assert calls[1][2] == Decimal('0.6')
        assert calls[1][3] == entry_qty
        assert s._positions['YES_SCALE'] == 'flat'

    @pytest.mark.asyncio
    async def test_partial_exit_updates_remaining_quantity_until_flat(self):
        """A partial exit must reduce tracked quantity and keep the position open."""
        s = FairValueStrategy(
            min_edge=0.01,
            exit_edge=0.05,
            min_confidence=0.0,
            max_kelly=0.10,
            base_trade_size=Decimal('50'),
            cooldown_seconds=0,
        )
        ticker = _make_ticker('PARTIAL_EXIT')
        calls: list[tuple[TradeSide, Ticker, Decimal, Decimal]] = []

        async def fake_place_order(side, t, p, q):
            calls.append((side, t, p, q))
            if len(calls) == 2:
                # Partially close only 40% of the open position
                return self._make_order_result(
                    side, t, p, q * Decimal('0.4'), requested_qty=q
                )
            return self._make_order_result(side, t, p, q)

        trader = _make_trader(bid=0.39, ask=0.41)
        trader.place_order = AsyncMock(side_effect=fake_place_order)

        estimates = iter(
            [
                FairValueEstimate(
                    market_price=0.40,
                    fair_value=0.50,
                    risk_premium=-0.10,
                    mispricing_signal=0.0,
                    lambda_base=-0.25,
                    lambda_adjusted=-0.25,
                    confidence=0.8,
                    category='default',
                    volume_tier='medium',
                    is_premium_alpha_target=True,
                ),
                FairValueEstimate(
                    market_price=0.60,
                    fair_value=0.60,
                    risk_premium=0.0,
                    mispricing_signal=0.0,
                    lambda_base=0.0,
                    lambda_adjusted=0.0,
                    confidence=0.8,
                    category='default',
                    volume_tier='medium',
                    is_premium_alpha_target=True,
                ),
                FairValueEstimate(
                    market_price=0.60,
                    fair_value=0.60,
                    risk_premium=0.0,
                    mispricing_signal=0.0,
                    lambda_base=0.0,
                    lambda_adjusted=0.0,
                    confidence=0.8,
                    category='default',
                    volume_tier='medium',
                    is_premium_alpha_target=True,
                ),
            ]
        )
        s._estimator.estimate = MagicMock(side_effect=lambda **kwargs: next(estimates))

        # Entry BUY_YES at 0.40
        await s.process_event(_make_event(ticker, price=0.40), trader)
        entry_qty = calls[0][3]
        first_close_qty = entry_qty * Decimal('0.4')
        remaining_qty = entry_qty - first_close_qty

        # First exit partially fills -> position stays open with remaining_qty
        await s.process_event(_make_event(ticker, price=0.60), trader)
        assert s._positions['PARTIAL_EXIT'] == 'long_yes'
        assert calls[1][3] == entry_qty

        # Second exit closes remaining_qty -> position becomes flat
        await s.process_event(_make_event(ticker, price=0.60), trader)
        assert len(calls) == 3
        assert calls[2][3] == remaining_qty
        assert s._positions['PARTIAL_EXIT'] == 'flat'


class TestPremiumDecayStrategy:
    """Test the premium decay strategy."""

    def test_initialization(self):
        s = PremiumDecayStrategy(min_premium=0.05)
        assert s.name == 'premium_decay'
        assert s._min_premium == 0.05

    @pytest.mark.asyncio
    async def test_ignores_extreme_prices(self):
        s = PremiumDecayStrategy()
        ticker = _make_ticker()
        trader = _make_trader()

        event = _make_event(ticker, price=0.005)
        await s.process_event(event, trader)
        trader.place_order.assert_not_called()

    def test_set_contract_duration(self):
        s = PremiumDecayStrategy()
        s.set_contract_duration('TEST', 86400 * 30)
        assert s._estimated_duration['TEST'] == 86400 * 30

    @pytest.mark.asyncio
    async def test_paused_does_nothing(self):
        s = PremiumDecayStrategy()
        s.set_paused(True)
        ticker = _make_ticker()
        trader = _make_trader()
        event = _make_event(ticker, price=0.55)

        await s.process_event(event, trader)
        trader.place_order.assert_not_called()

    def test_param_schema(self):
        schema = PremiumDecayStrategy.param_schema()
        assert 'min_premium' in schema
        assert 'min_entry_tau' in schema
        assert 'trade_size' in schema

"""Kalshi live adapter.

Orders go through Kalshi's V2 order endpoints (``/portfolio/events/orders``);
the V1 ``/portfolio/orders`` write endpoints answer ``410 Gone``. V2 books every
order on the YES side, so buying NO at ``p`` is an ask on YES at ``1 - p``, and
Kalshi reports an order's fill cost on the outcome side the order leaves you
holding (``outcome_side``). Reads such as ``GET /portfolio/orders/{id}`` are
still V1 and lag writes briefly, so they are retried.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from oracle3.data.market_data_manager import MarketDataManager
from oracle3.position.position_manager import PositionManager
from oracle3.risk.risk_manager import RiskManager
from oracle3.ticker.ticker import KalshiTicker, Ticker
from oracle3.trader.trader import Trader
from oracle3.trader.types import (
    Order,
    OrderFailureReason,
    OrderStatus,
    PlaceOrderResult,
    Trade,
    TradeSide,
)

if TYPE_CHECKING:
    from oracle3.alerts.alerter import Alerter

logger = logging.getLogger(__name__)

KALSHI_API_URL = 'https://api.elections.kalshi.com/trade-api/v2'
KALSHI_DEMO_API_URL = 'https://demo-api.kalshi.co/trade-api/v2'
TIME_IN_FORCE = ('good_till_canceled', 'immediate_or_cancel', 'fill_or_kill')

# Statuses after which Kalshi certainly did not accept the order. A timeout, a
# 409 (client order id already in use) or a 5xx leaves the outcome unknown.
_DEFINITE_REJECTIONS = frozenset({400, 401, 403, 404, 410, 422, 429})
# Order reads lag writes and may briefly answer 404, so these are retried.
_RETRY_READ = frozenset({404, 429, 500, 502, 503, 504})
_ORDER_ID = re.compile(r'[A-Za-z0-9-]{1,64}')

_time_in_force: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    'kalshi_time_in_force', default=None
)


class KalshiApiError(RuntimeError):
    """Kalshi answered an authenticated request with an error status."""

    def __init__(self, status: int, body: Any):
        error = body.get('error') if isinstance(body, dict) else None
        if not isinstance(error, dict):
            error = {}
        self.status = status
        self.code = str(error.get('code') or '')
        message = str(error.get('message') or '')[:200]
        text = f'Kalshi HTTP {status}'
        if self.code:
            text += f' {self.code}'
        if message and message != self.code:
            text += f': {message}'
        super().__init__(text)


class KalshiTrader(Trader):
    # Waits between order reads while Kalshi's read side catches up with a write.
    _read_delays: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)

    def __init__(
        self,
        market_data: MarketDataManager,
        risk_manager: RiskManager,
        position_manager: PositionManager,
        api_key_id: str | None = None,
        private_key_path: str | None = None,
        commission_rate: Decimal = Decimal('0.0'),
        alerter: Alerter | None = None,
        journal_path: str | Path | None = None,
        journal_namespace: str = 'kalshi',
        base_url: str = KALSHI_API_URL,
        time_in_force: str = 'good_till_canceled',
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        super().__init__(market_data, risk_manager, position_manager, alerter=alerter)
        if time_in_force not in TIME_IN_FORCE:
            raise ValueError(f'time_in_force must be one of {TIME_IN_FORCE}')
        self.commission_rate = (
            commission_rate  # Legacy argument; actual fees come from fills.
        )
        self.base_url = base_url.rstrip('/')
        self.time_in_force = time_in_force
        self._transport = transport
        self._init_order_journal(journal_path, journal_namespace)

        from kalshi_python import Configuration
        from kalshi_python.api.portfolio_api import PortfolioApi
        from kalshi_python.api_client import ApiClient

        key_id = api_key_id or os.environ.get('KALSHI_API_KEY_ID')
        pk_path = private_key_path or os.environ.get('KALSHI_PRIVATE_KEY_PATH')

        if not key_id or not pk_path:
            raise ValueError(
                'Kalshi API credentials required. '
                'Set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH env vars '
                'or pass api_key_id and private_key_path.'
            )

        self._api_client = ApiClient(configuration=Configuration(host=self.base_url))
        self._api_client.set_kalshi_auth(key_id, os.path.expanduser(pk_path))
        self._auth: Any = self._api_client.kalshi_auth
        # Kept for account reads; the SDK's order writes target the retired V1 paths.
        self._portfolio_api = PortfolioApi(self._api_client)
        self.orders: list[Order] = []

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        """Signed request to the Kalshi API; returns (status, decoded JSON or text)."""
        url = f'{self.base_url}{path}'
        headers = {'Accept': 'application/json'}
        if body is not None:
            headers['Content-Type'] = 'application/json'
        # Kalshi signs timestamp + method + path; the query string is not signed.
        headers.update(self._auth.create_auth_headers(method, url))
        async with httpx.AsyncClient(timeout=15.0, transport=self._transport) as client:
            response = await client.request(
                method,
                url,
                params=params,
                headers=headers,
                content=None if body is None else json.dumps(body),
            )
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, response.text[:300]

    async def _submit_order(
        self,
        action: str,
        side: str,
        ticker: KalshiTicker,
        price_cents: int,
        count: int,
        client_order_id: str,
        time_in_force: str | None = None,
    ) -> dict[str, Any]:
        """Submit one limit order to the V2 endpoint.

        Buying YES or selling NO is a bid on YES; selling YES or buying NO is
        an ask on YES, and a NO price ``p`` becomes the YES price ``1 - p``.
        """
        on_bid = (action == 'buy') == (side == 'yes')
        yes_cents = price_cents if side == 'yes' else 100 - price_cents
        body = {
            'ticker': ticker.market_ticker,
            'client_order_id': client_order_id,
            'side': 'bid' if on_bid else 'ask',
            'count': str(count),
            'price': f'{Decimal(yes_cents) / 100:.2f}',
            'time_in_force': time_in_force or self.time_in_force,
            'self_trade_prevention_type': 'taker_at_cross',
        }
        status, data = await self._request_json(
            'POST', '/portfolio/events/orders', body=body
        )
        if status in (200, 201) and isinstance(data, dict):
            return data
        if status in _DEFINITE_REJECTIONS:
            return {'rejected': str(KalshiApiError(status, data))}
        raise KalshiApiError(status, data)

    @staticmethod
    def _response_order_id(response: dict[str, Any]) -> str:
        data = response.get('order', response)
        return str(data.get('order_id') or '')

    @staticmethod
    def _recovery_response(venue_id: str) -> dict[str, Any]:
        return {'order': {'order_id': venue_id}}

    async def _submit_live_order(
        self,
        side: TradeSide,
        ticker: Ticker,
        price: Decimal,
        quantity: Decimal,
        client_order_id: str,
    ) -> dict[str, Any]:
        if not isinstance(ticker, KalshiTicker):
            raise ValueError('invalid Kalshi ticker')
        return await self._submit_order(
            action=side.value,
            side='no' if ticker.is_no_side else 'yes',
            ticker=ticker,
            price_cents=int(price * 100),
            count=int(quantity),
            client_order_id=client_order_id,
            time_in_force=_time_in_force.get(),
        )

    @staticmethod
    def _fill_count(order: dict[str, Any]) -> Decimal | None:
        value = order.get('fill_count_fp', order.get('fill_count'))
        try:
            return Decimal(str(value)) if value is not None else None
        except InvalidOperation:
            return None

    async def _get_order_status(
        self, order_id: str, *, min_fill: Decimal | None = None
    ) -> dict[str, Any]:
        """Read one order, waiting out the read lag after a write.

        ``min_fill`` is the fill count the write acknowledged; a read showing
        fewer contracts is stale and is read again.
        """
        problem = ''
        for delay in (0.0, *self._read_delays):
            if delay:
                await asyncio.sleep(delay)
            try:
                status, data = await self._request_json(
                    'GET', f'/portfolio/orders/{order_id}'
                )
            except httpx.HTTPError as exc:
                problem = type(exc).__name__
                continue
            if status == 200 and isinstance(data, dict):
                order = data.get('order')
                if not isinstance(order, dict):
                    raise ValueError('order read lacks an order object')
                fill = self._fill_count(order)
                if min_fill is None or (fill is not None and fill >= min_fill):
                    return data
                problem = 'order read is behind the order acknowledgement'
                continue
            if status in _RETRY_READ:
                problem = f'HTTP {status}'
                continue
            raise KalshiApiError(status, data)
        raise TimeoutError(f'Kalshi order {order_id} could not be read: {problem}')

    @staticmethod
    def _decimal(value: Any, name: str) -> Decimal:
        if value is None or isinstance(value, bool):
            raise ValueError(f'missing or invalid {name}')
        parsed = Decimal(str(value))
        if not parsed.is_finite() or parsed < 0:
            raise ValueError(f'invalid {name}')
        return parsed

    @staticmethod
    def _outcome_side(side: TradeSide, ticker: KalshiTicker) -> str:
        """Outcome an order leaves you holding: buy-yes and sell-no give 'yes'."""
        held = 'no' if ticker.is_no_side else 'yes'
        if side == TradeSide.BUY:
            return held
        return 'yes' if held == 'no' else 'no'

    async def _process_order_response(  # noqa: C901
        self,
        response: dict[str, Any],
        side: TradeSide,
        ticker: Ticker,
        limit_price: Decimal,
        quantity: Decimal,
    ) -> Order:
        if not isinstance(ticker, KalshiTicker):
            raise ValueError('invalid Kalshi ticker')
        rejection = response.get('rejected')
        if rejection:
            # Kalshi refused the request outright; nothing reached the book.
            return Order(
                OrderStatus.REJECTED,
                side,
                ticker,
                limit_price,
                Decimal('0'),
                Decimal('0'),
                [],
                Decimal('0'),
                Decimal('0'),
                rejection_reason=str(rejection),
            )
        venue_id = self._response_order_id(response)
        if not venue_id:
            return self._unknown_order(
                side,
                ticker,
                limit_price,
                quantity,
                '',
                reason='submission lacks venue order ID',
            )
        acknowledged = None
        if 'order' not in response and 'fill_count' in response:
            acknowledged = self._decimal(response.get('fill_count'), 'fill_count')
        details = await self._get_order_status(venue_id, min_fill=acknowledged)
        data = details.get('order', details)
        if data.get('order_id') != venue_id:
            raise ValueError('order ID mismatch')
        if data.get('ticker') != ticker.market_ticker:
            raise ValueError('market mismatch')
        outcome = self._outcome_side(side, ticker)
        if data.get('outcome_side') != outcome or data.get('book_side') != (
            'bid' if outcome == 'yes' else 'ask'
        ):
            raise ValueError('order direction mismatch')
        remaining = self._decimal(
            data.get('remaining_count_fp', data.get('remaining_count')),
            'remaining_count',
        )
        initial_value = data.get('initial_count_fp', data.get('count'))
        initial = self._decimal(initial_value, 'initial_count')
        if initial != quantity:
            raise ValueError('requested quantity mismatch')
        fill_value = data.get('fill_count_fp', data.get('fill_count'))
        # Cancellation can make remaining zero without filling the order.
        # Never infer executed contracts from original minus remaining.
        filled = self._decimal(fill_value, 'fill_count')
        if not 0 <= filled <= quantity or not 0 <= remaining <= quantity:
            raise ValueError('invalid filled or remaining quantity')
        status = str(data.get('status', '')).lower()
        if status in {'resting', 'pending'}:
            if filled + remaining != quantity:
                raise ValueError('inconsistent open order quantities')
            internal_status = (
                OrderStatus.PARTIALLY_FILLED if filled else OrderStatus.PLACED
            )
        elif status == 'executed':
            if filled != quantity or remaining != 0:
                raise ValueError('executed order is not fully filled')
            internal_status = OrderStatus.FILLED
        elif status in {'canceled', 'cancelled'}:
            internal_status = OrderStatus.CANCELLED
        elif status == 'rejected' and filled == 0:
            internal_status = OrderStatus.REJECTED
        else:
            return self._unknown_order(
                side,
                ticker,
                limit_price,
                quantity,
                '',
                venue_id,
                'unrecognized venue order state',
            )
        price, fees, trades = Decimal('0'), Decimal('0'), []
        if filled:
            # Cumulative actual execution amounts, priced on the outcome side the
            # order holds: a sale of YES is reported as the cost of the NO bought.
            cost = sum(
                (
                    self._decimal(data.get(key), key)
                    for key in ('maker_fill_cost_dollars', 'taker_fill_cost_dollars')
                ),
                Decimal('0'),
            )
            fees = sum(
                (
                    self._decimal(data.get(key), key)
                    for key in ('maker_fees_dollars', 'taker_fees_dollars')
                ),
                Decimal('0'),
            )
            outcome_price = cost / filled
            price = outcome_price if side == TradeSide.BUY else 1 - outcome_price
            if (
                not 0 < price < 1
                or (side == TradeSide.BUY and price > limit_price)
                or (side == TradeSide.SELL and price < limit_price)
            ):
                raise ValueError(
                    'execution price violates limit or binary price bounds'
                )
            trades = [
                Trade(
                    side,
                    ticker,
                    price,
                    filled,
                    fees,
                    venue_order_id=venue_id,
                    fee_source='venue cumulative execution amounts',
                )
            ]
        return Order(
            internal_status,
            side,
            ticker,
            limit_price,
            filled,
            price,
            trades,
            remaining,
            fees,
            venue_order_id=venue_id,
        )

    async def place_order(
        self,
        side: TradeSide,
        ticker: Ticker,
        limit_price: Decimal,
        quantity: Decimal,
        client_order_id: str | None = None,
        *,
        time_in_force: str | None = None,
    ) -> PlaceOrderResult:
        if not isinstance(ticker, KalshiTicker) or not ticker.market_ticker:
            return PlaceOrderResult(failure_reason=OrderFailureReason.INVALID_ORDER)
        if time_in_force is not None and time_in_force not in TIME_IN_FORCE:
            return PlaceOrderResult(failure_reason=OrderFailureReason.INVALID_ORDER)
        if not self._valid_live_inputs(side, limit_price, quantity):
            return PlaceOrderResult(failure_reason=OrderFailureReason.INVALID_ORDER)
        # Submit integer contracts at whole-cent prices; reject other precision
        # rather than silently truncating the request.
        if (
            quantity != quantity.to_integral_value()
            or limit_price * 100 != (limit_price * 100).to_integral_value()
            or not Decimal('0.01') <= limit_price <= Decimal('0.99')
        ):
            return PlaceOrderResult(failure_reason=OrderFailureReason.INVALID_ORDER)
        token = _time_in_force.set(time_in_force)
        try:
            return await self._place_live_order(
                side, ticker, limit_price, quantity, client_order_id
            )
        finally:
            _time_in_force.reset(token)

    async def get_order(
        self, venue_order_id: str, *, until_closed: bool = False
    ) -> dict[str, Any]:
        """One order as Kalshi reports it; optionally wait until it stops resting."""
        if not _ORDER_ID.fullmatch(venue_order_id or ''):
            raise ValueError('invalid Kalshi order id')
        data = await self._get_order_status(venue_order_id)
        if until_closed:
            for delay in self._read_delays:
                if data['order'].get('status') != 'resting':
                    break
                await asyncio.sleep(delay)
                data = await self._get_order_status(venue_order_id)
        return dict(data['order'])

    async def cancel_order(
        self, venue_order_id: str, market_ticker: str
    ) -> dict[str, Any]:
        """Cancel a resting order; returns Kalshi's ``{order_id, reduced_by}``.

        Cancelling only reduces exposure, so the kill switch does not block it.
        Reconcile afterwards to book any fills that happened before the cancel.
        """
        if not _ORDER_ID.fullmatch(venue_order_id or '') or not market_ticker:
            raise ValueError('invalid Kalshi order id or market ticker')
        status, data = await self._request_json(
            'DELETE',
            f'/portfolio/events/orders/{venue_order_id}',
            params={'market_ticker': market_ticker},
        )
        if status == 200 and isinstance(data, dict):
            return data
        raise KalshiApiError(status, data)

    async def get_balance(self) -> dict[str, Any]:
        """Account balance as Kalshi reports it (``balance_dollars`` and friends)."""
        status, data = await self._request_json('GET', '/portfolio/balance')
        if status == 200 and isinstance(data, dict):
            return data
        raise KalshiApiError(status, data)

    async def get_positions(self, ticker: str | None = None) -> list[dict[str, Any]]:
        """Market positions with a nonzero contract count (YES positive, NO negative)."""
        params: dict[str, Any] = {'limit': 1000}
        if ticker:
            params['ticker'] = ticker
        rows: list[dict[str, Any]] = []
        for _ in range(10):
            status, data = await self._request_json(
                'GET', '/portfolio/positions', params=params
            )
            if status != 200 or not isinstance(data, dict):
                raise KalshiApiError(status, data)
            rows.extend(data.get('market_positions') or [])
            cursor = data.get('cursor')
            if not cursor:
                break
            params['cursor'] = cursor
        return [row for row in rows if self._held(row)]

    @staticmethod
    def _held(row: dict[str, Any]) -> bool:
        """True unless the row reads as a flat position (unreadable rows are kept)."""
        value = row.get('position_fp', row.get('position'))
        try:
            return Decimal(str(value)) != 0
        except InvalidOperation:
            return True

    async def get_orders(
        self, *, status: str | None = None, ticker: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """The account's orders, newest first (one page of at most ``limit``)."""
        params: dict[str, Any] = {'limit': max(1, min(limit, 1000))}
        if status:
            params['status'] = status
        if ticker:
            params['ticker'] = ticker
        code, data = await self._request_json('GET', '/portfolio/orders', params=params)
        if code != 200 or not isinstance(data, dict):
            raise KalshiApiError(code, data)
        return list(data.get('orders') or [])

    async def _recover_venue_order_id(
        self, ticker: Ticker, client_order_id: str
    ) -> str:
        """Find an order Kalshi accepted but never acknowledged, by its client id."""
        if not isinstance(ticker, KalshiTicker) or not ticker.market_ticker:
            return ''
        for order in await self.get_orders(ticker=ticker.market_ticker, limit=200):
            if order.get('client_order_id') == client_order_id:
                return str(order.get('order_id') or '')
        return ''

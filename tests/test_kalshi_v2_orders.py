"""KalshiTrader against Kalshi's V2 order API, over a fake HTTP exchange.

The request shapes and fill-cost conventions follow what the Kalshi demo
exchange returned in December 2026: V2 books every order on the YES side, and
an order's fill cost is reported on the outcome side the order leaves you
holding (``outcome_side``).
"""

from __future__ import annotations

import json
from decimal import Decimal

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from oracle3.data.market_data_manager import MarketDataManager
from oracle3.position.position_manager import Position, PositionManager
from oracle3.risk.risk_manager import NoRiskManager
from oracle3.ticker.ticker import CashTicker, KalshiTicker
from oracle3.trader.kalshi_trader import KALSHI_DEMO_API_URL, KalshiTrader
from oracle3.trader.types import OrderFailureReason, OrderStatus, TradeSide

D = Decimal
YES = KalshiTicker(symbol='MKT', market_ticker='MKT')
NO = KalshiTicker(symbol='MKT_NO', market_ticker='MKT', is_no_side=True)
ORDERS = '/trade-api/v2/portfolio/events/orders'


@pytest.fixture(scope='module')
def pem(tmp_path_factory):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = tmp_path_factory.mktemp('kalshi') / 'key.pem'
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return str(path)


@pytest.fixture(autouse=True)
def no_kill_switch(monkeypatch, tmp_path):
    monkeypatch.delenv('PRED_MARKET_CLI_KILL_SWITCH', raising=False)
    monkeypatch.setenv('PRED_MARKET_CLI_KILL_SWITCH_FILE', str(tmp_path / 'kill'))


class Exchange:
    """Scripted Kalshi portfolio endpoints that record every request."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.create: list[tuple[int, object] | Exception] = []
        self.reads: list[tuple[int, object]] = []
        self.order: dict | None = None
        self.listing: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == 'POST' and path == ORDERS:
            step = self.create.pop(0)
            if isinstance(step, Exception):
                raise step
            return httpx.Response(step[0], json=step[1])
        if request.method == 'GET' and path.startswith(
            '/trade-api/v2/portfolio/orders/'
        ):
            if self.reads:
                status, body = self.reads.pop(0)
                return httpx.Response(status, json=body)
            return httpx.Response(200, json={'order': self.order})
        if request.method == 'GET' and path == '/trade-api/v2/portfolio/orders':
            return httpx.Response(200, json={'orders': self.listing, 'cursor': ''})
        if request.method == 'DELETE' and path.startswith(ORDERS + '/'):
            return httpx.Response(
                200, json={'order_id': path.rsplit('/', 1)[1], 'reduced_by': '2.00'}
            )
        return httpx.Response(404, json={'error': {'code': 'not_found'}})

    def posts(self) -> list[dict]:
        return [
            json.loads(r.content)
            for r in self.requests
            if r.method == 'POST' and r.url.path == ORDERS
        ]


def order(
    *,
    status='executed',
    outcome='yes',
    initial='2',
    filled='2',
    remaining='0',
    cost='0.90',
    fee='0.0348',
    order_id='ord-1',
    client_order_id='',
):
    return {
        'order_id': order_id,
        'client_order_id': client_order_id,
        'ticker': 'MKT',
        'status': status,
        'outcome_side': outcome,
        'book_side': 'bid' if outcome == 'yes' else 'ask',
        'initial_count_fp': initial,
        'fill_count_fp': filled,
        'remaining_count_fp': remaining,
        'taker_fill_cost_dollars': cost,
        'maker_fill_cost_dollars': '0',
        'taker_fees_dollars': fee,
        'maker_fees_dollars': '0',
    }


def ack(filled='2', remaining='0', order_id='ord-1'):
    return (
        201,
        {'order_id': order_id, 'fill_count': filled, 'remaining_count': remaining},
    )


def make_trader(pem, tmp_path, exchange, **kwargs):
    positions = PositionManager()
    positions.update_position(Position(CashTicker.KALSHI_USD, D('100'), D('1'), D('0')))
    positions.update_position(Position(YES, D('5'), D('0.40'), D('0')))
    positions.update_position(Position(NO, D('5'), D('0.50'), D('0')))
    trader = KalshiTrader(
        MarketDataManager(),
        NoRiskManager(),
        positions,
        api_key_id='test-key-id',
        private_key_path=pem,
        journal_path=tmp_path / 'journal.sqlite',
        base_url=KALSHI_DEMO_API_URL,
        transport=httpx.MockTransport(exchange.handler),
        **kwargs,
    )
    trader._read_delays = (0, 0, 0)
    return trader


@pytest.mark.parametrize(
    'side,ticker,limit,book_side,yes_price,outcome,cost,average',
    [
        # Buy YES at 0.45: a YES bid at 0.45; Kalshi reports 2 x 0.45 paid.
        (TradeSide.BUY, YES, '0.45', 'bid', '0.45', 'yes', '0.90', '0.45'),
        # Sell YES at 0.38: a YES ask; Kalshi reports it as 2 NO bought at 0.62.
        (TradeSide.SELL, YES, '0.38', 'ask', '0.38', 'no', '1.24', '0.38'),
        # Buy NO at 0.62: a YES ask at 0.38; Kalshi reports 2 x 0.62 paid.
        (TradeSide.BUY, NO, '0.62', 'ask', '0.38', 'no', '1.24', '0.62'),
        # Sell NO at 0.54: a YES bid at 0.46; Kalshi reports 2 YES bought at 0.46.
        (TradeSide.SELL, NO, '0.54', 'bid', '0.46', 'yes', '0.92', '0.54'),
    ],
)
async def test_orders_map_to_the_yes_book_and_book_outcome_side_costs(
    pem, tmp_path, side, ticker, limit, book_side, yes_price, outcome, cost, average
):
    exchange = Exchange()
    exchange.create = [ack()]
    exchange.order = order(outcome=outcome, cost=cost)
    trader = make_trader(pem, tmp_path, exchange)

    result = await trader.place_order(side, ticker, D(limit), D('2'), 'client-1')

    [body] = exchange.posts()
    assert body == {
        'ticker': 'MKT',
        'client_order_id': 'client-1',
        'side': book_side,
        'count': '2',
        'price': yes_price,
        'time_in_force': 'good_till_canceled',
        'self_trade_prevention_type': 'taker_at_cross',
    }
    headers = exchange.requests[0].headers
    assert headers['KALSHI-ACCESS-KEY'] == 'test-key-id'
    assert headers['KALSHI-ACCESS-SIGNATURE'] and headers['KALSHI-ACCESS-TIMESTAMP']
    assert result.order.status is OrderStatus.FILLED
    assert result.order.average_price == D(average)
    assert result.order.commission == D('0.0348')
    assert not trader.reconciliation_required


async def test_time_in_force_is_sent_per_order(pem, tmp_path):
    exchange = Exchange()
    exchange.create = [ack(filled='1', remaining='0')]
    exchange.order = order(
        status='canceled', filled='1', remaining='0', cost='0.45', fee='0.0174'
    )
    trader = make_trader(pem, tmp_path, exchange)

    result = await trader.place_order(
        TradeSide.BUY, YES, D('0.45'), D('2'), 'c', time_in_force='immediate_or_cancel'
    )

    assert exchange.posts()[0]['time_in_force'] == 'immediate_or_cancel'
    # The unfilled remainder was cancelled: one contract is booked, nothing blocks.
    assert result.order.status is OrderStatus.CANCELLED
    assert result.order.filled_quantity == 1
    assert trader.position_manager.get_position(YES).quantity == D('6')
    assert not trader.reconciliation_required


@pytest.mark.parametrize(
    'status,body',
    [
        (
            400,
            {'error': {'code': 'invalid_parameters', 'message': 'price out of range'}},
        ),
        (410, {'error': {'code': 'deprecated_v1_order_endpoint'}}),
        (429, {'error': {'code': 'too_many_requests'}}),
    ],
)
async def test_definite_rejection_is_rejected_and_does_not_block(
    pem, tmp_path, status, body
):
    exchange = Exchange()
    exchange.create = [(status, body), ack()]
    exchange.order = order()
    trader = make_trader(pem, tmp_path, exchange)

    first = await trader.place_order(TradeSide.BUY, YES, D('0.45'), D('2'), 'a')

    assert first.order.status is OrderStatus.REJECTED
    assert body['error']['code'] in first.order.rejection_reason
    assert not trader.reconciliation_required
    second = await trader.place_order(TradeSide.BUY, YES, D('0.45'), D('2'), 'b')
    assert second.order.status is OrderStatus.FILLED


@pytest.mark.parametrize(
    'step',
    [
        (503, {'error': {'code': 'service_unavailable'}}),
        (409, {'error': {'code': 'duplicate_client_order_id'}}),
        httpx.ReadTimeout('slow'),
    ],
)
async def test_unknown_outcome_blocks_and_never_resubmits(pem, tmp_path, step):
    exchange = Exchange()
    exchange.create = [step]
    trader = make_trader(pem, tmp_path, exchange)

    first = await trader.place_order(TradeSide.BUY, YES, D('0.45'), D('2'), 'a')
    second = await trader.place_order(TradeSide.BUY, YES, D('0.45'), D('2'), 'b')

    assert first.requires_reconciliation
    assert trader.reconciliation_required
    assert second.failure_reason is OrderFailureReason.RECONCILIATION_REQUIRED
    assert len(exchange.posts()) == 1


async def test_unacknowledged_order_is_recovered_by_client_order_id(pem, tmp_path):
    exchange = Exchange()
    exchange.create = [httpx.ReadTimeout('slow')]
    trader = make_trader(pem, tmp_path, exchange)
    first = await trader.place_order(TradeSide.BUY, YES, D('0.45'), D('2'), 'lost-1')
    assert trader.reconciliation_required

    # Kalshi did accept it: the account's order list shows the client id.
    exchange.listing = [order(client_order_id='lost-1', order_id='ord-9')]
    exchange.order = order(order_id='ord-9', client_order_id='lost-1')
    [result] = await trader.reconcile_pending_orders()

    assert first.client_order_id == 'lost-1'
    assert result.order.status is OrderStatus.FILLED
    assert result.venue_order_id == 'ord-9'
    assert trader.order_journal.get('lost-1')['venue_order_id'] == 'ord-9'
    assert trader.position_manager.get_position(YES).quantity == D('7')
    assert not trader.reconciliation_required
    assert len(exchange.posts()) == 1


async def test_reads_retry_through_404_and_stale_fill_counts(pem, tmp_path):
    exchange = Exchange()
    exchange.create = [ack(filled='2')]
    exchange.reads = [
        (404, {'error': {'code': 'not_found'}}),
        (200, {'order': order(status='resting', filled='0', remaining='2', cost='0')}),
    ]
    exchange.order = order()
    trader = make_trader(pem, tmp_path, exchange)

    result = await trader.place_order(TradeSide.BUY, YES, D('0.45'), D('2'), 'a')

    gets = [r for r in exchange.requests if r.method == 'GET']
    assert len(gets) == 3
    assert result.order.status is OrderStatus.FILLED


async def test_read_that_never_appears_leaves_the_order_unknown(pem, tmp_path):
    exchange = Exchange()
    exchange.create = [ack()]
    exchange.reads = [(404, {'error': {'code': 'not_found'}})] * 4
    trader = make_trader(pem, tmp_path, exchange)

    result = await trader.place_order(TradeSide.BUY, YES, D('0.45'), D('2'), 'a')

    assert result.order.status is OrderStatus.UNKNOWN
    assert trader.reconciliation_required


async def test_resting_order_blocks_until_cancelled_and_reconciled(pem, tmp_path):
    exchange = Exchange()
    exchange.create = [ack(filled='0', remaining='2')]
    exchange.order = order(
        status='resting', filled='0', remaining='2', cost='0', fee='0'
    )
    trader = make_trader(pem, tmp_path, exchange)

    placed = await trader.place_order(TradeSide.BUY, YES, D('0.01'), D('2'), 'a')
    assert placed.order.status is OrderStatus.PLACED
    blocked = await trader.place_order(TradeSide.BUY, YES, D('0.01'), D('2'), 'b')
    assert blocked.failure_reason is OrderFailureReason.RECONCILIATION_REQUIRED

    ack_cancel = await trader.cancel_order('ord-1', 'MKT')
    delete = [r for r in exchange.requests if r.method == 'DELETE'][0]
    assert delete.url.path == ORDERS + '/ord-1'
    assert delete.url.params['market_ticker'] == 'MKT'
    assert ack_cancel['reduced_by'] == '2.00'

    exchange.order = order(
        status='canceled', filled='0', remaining='0', cost='0', fee='0'
    )
    await trader.reconcile_pending_orders()
    assert not trader.reconciliation_required


async def test_cancel_refuses_malformed_ids(pem, tmp_path):
    trader = make_trader(pem, tmp_path, Exchange())
    with pytest.raises(ValueError):
        await trader.cancel_order('../balance', 'MKT')
    with pytest.raises(ValueError):
        await trader.cancel_order('ord-1', '')


async def test_kill_switch_blocks_orders_not_cancels(pem, tmp_path, monkeypatch):
    exchange = Exchange()
    trader = make_trader(pem, tmp_path, exchange)
    monkeypatch.setenv('PRED_MARKET_CLI_KILL_SWITCH', '1')

    result = await trader.place_order(TradeSide.BUY, YES, D('0.45'), D('2'), 'a')
    await trader.cancel_order('ord-1', 'MKT')

    assert result.failure_reason is OrderFailureReason.TRADING_DISABLED
    assert exchange.posts() == []


@pytest.mark.parametrize(
    'price,quantity,tif',
    [
        ('0.455', '2', None),
        ('0.45', '1.5', None),
        ('1.00', '2', None),
        ('0.45', '2', 'until_lunch'),
    ],
)
async def test_invalid_orders_are_refused_before_sending(
    pem, tmp_path, price, quantity, tif
):
    exchange = Exchange()
    trader = make_trader(pem, tmp_path, exchange)

    result = await trader.place_order(
        TradeSide.BUY, YES, D(price), D(quantity), 'a', time_in_force=tif
    )

    assert result.failure_reason is OrderFailureReason.INVALID_ORDER
    assert exchange.requests == []


async def test_positions_skip_flat_markets_and_follow_cursors(pem, tmp_path):
    pages = [
        {
            'market_positions': [
                {'ticker': 'A', 'position_fp': '0.00'},
                {'ticker': 'B', 'position_fp': '-3.00'},
            ],
            'cursor': 'next',
        },
        {'market_positions': [{'ticker': 'C', 'position_fp': '2.00'}], 'cursor': ''},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == '/trade-api/v2/portfolio/positions'
        return httpx.Response(200, json=pages.pop(0))

    exchange = Exchange()
    exchange.handler = handler  # type: ignore[method-assign]
    trader = make_trader(pem, tmp_path, exchange)

    rows = await trader.get_positions()

    assert [row['ticker'] for row in rows] == ['B', 'C']

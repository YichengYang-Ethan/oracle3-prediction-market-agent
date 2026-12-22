"""Opt-in live Kalshi tools of the MCP server, against a simulated demo exchange."""

from __future__ import annotations

import contextlib
import json
from decimal import ROUND_CEILING, Decimal

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

mcp_types = pytest.importorskip('mcp.types')
try:  # mcp >= 2
    from mcp import Client
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server  # type: ignore[no-redef]
    from mcp.shared.memory import create_connected_server_and_client_session

    Client = None  # type: ignore[assignment,misc]

from oracle3.mcp_server import live, server, venues  # noqa: E402
from oracle3.trader.kalshi_trader import KALSHI_DEMO_API_URL, KalshiTrader  # noqa: E402

D = Decimal
MARKET = 'KXTEST-26DEC31-T1'
EVENT = 'KXTEST-26DEC31'
KEY_ID = 'test-key-id-7f3a'


def fee(price: Decimal, count: Decimal) -> Decimal:
    raw = D('0.07') * price * (1 - price) * count
    return (raw / D('0.0001')).to_integral_value(ROUND_CEILING) * D('0.0001')


class FakeKalshi:
    """One Kalshi demo market: public data plus a portfolio that matches orders."""

    def __init__(self):
        self.status = 'active'
        self.yes_bids = [['0.40', '10']]  # NO asks at 0.60
        self.no_bids = [['0.55', '10']]  # YES asks at 0.45
        self.cash = D('100')
        self.position = D('0')  # YES positive, NO negative
        self.orders: dict[str, dict] = {}
        self.requests: list[httpx.Request] = []
        self.create_status: int | None = None
        self.order_reads_fail = False

    def bodies(self) -> list[dict]:
        return [
            json.loads(r.content)
            for r in self.requests
            if r.method == 'POST' and r.url.path.endswith('/portfolio/events/orders')
        ]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        method = request.method
        path = request.url.path.removeprefix('/trade-api/v2')
        routes = {
            ('GET', f'/markets/{MARKET}'): lambda: {
                'market': {
                    'ticker': MARKET,
                    'title': 'Test market',
                    'event_ticker': EVENT,
                    'status': self.status,
                }
            },
            ('GET', f'/markets/{MARKET}/orderbook'): lambda: {
                'orderbook_fp': {
                    'yes_dollars': self.yes_bids,
                    'no_dollars': self.no_bids,
                }
            },
            ('GET', f'/events/{EVENT}'): lambda: {'event': {'series_ticker': 'KXTEST'}},
            ('GET', '/series/KXTEST'): lambda: {
                'series': {'fee_type': 'quadratic', 'fee_multiplier': 1}
            },
            ('GET', '/portfolio/balance'): lambda: {
                'balance': int(self.cash * 100),
                'balance_dollars': f'{self.cash:.4f}',
                'portfolio_value_dollars': f'{self.cash:.4f}',
            },
            ('GET', '/portfolio/positions'): lambda: {
                'market_positions': [
                    {
                        'ticker': MARKET,
                        'position_fp': f'{self.position:.2f}',
                        'market_exposure_dollars': '0.9000',
                        'realized_pnl_dollars': '0.0000',
                        'fees_paid_dollars': '0.0347',
                    }
                ],
                'cursor': '',
            },
        }
        if (method, path) in routes:
            return httpx.Response(200, json=routes[(method, path)]())
        if method == 'POST' and path == '/portfolio/events/orders':
            if self.create_status:
                return httpx.Response(self.create_status, json={'error': {'code': 'x'}})
            return self.create(json.loads(request.content))
        if method == 'GET' and path == '/portfolio/orders':
            status = request.url.params.get('status')
            rows = [
                o for o in self.orders.values() if not status or o['status'] == status
            ]
            return httpx.Response(200, json={'orders': rows[::-1], 'cursor': ''})
        if method == 'GET' and path.startswith('/portfolio/orders/'):
            if self.order_reads_fail:
                return httpx.Response(503, json={'error': {'code': 'unavailable'}})
            found = self.orders.get(path.rsplit('/', 1)[1])
            if found is None:
                return httpx.Response(404, json={'error': {'code': 'not_found'}})
            return httpx.Response(200, json={'order': found})
        if method == 'DELETE' and path.startswith('/portfolio/events/orders/'):
            found = self.orders.get(path.rsplit('/', 1)[1])
            if found is None or found['status'] != 'resting':
                return httpx.Response(404, json={'error': {'code': 'not_found'}})
            reduced = found['remaining_count_fp']
            found.update(status='canceled', remaining_count_fp='0.00')
            return httpx.Response(
                200, json={'order_id': found['order_id'], 'reduced_by': reduced}
            )
        return httpx.Response(404, json={'error': {'code': 'not_found'}})

    def create(self, body: dict) -> httpx.Response:
        count, yes_price = D(body['count']), D(body['price'])
        if body['side'] == 'bid':  # buy YES against the NO bids
            outcome, best = 'yes', 1 - D(self.no_bids[0][0])
            crosses, size = yes_price >= best, D(self.no_bids[0][1])
        else:  # buy NO against the YES bids
            outcome, best = 'no', 1 - D(self.yes_bids[0][0])
            crosses, size = 1 - yes_price >= best, D(self.yes_bids[0][1])
        filled = min(count, size) if crosses else D('0')
        cost = filled * best
        paid = fee(best, filled) if filled else D('0')
        self.cash -= cost + paid
        self.position += filled if outcome == 'yes' else -filled
        rest = count - filled
        if not rest:
            status = 'executed'
        elif body['time_in_force'] == 'immediate_or_cancel':
            status, rest = 'canceled', D('0')
        else:
            status = 'resting'
        order_id = f'ord-{len(self.orders) + 1}'
        self.orders[order_id] = {
            'order_id': order_id,
            'client_order_id': body['client_order_id'],
            'ticker': body['ticker'],
            'status': status,
            'outcome_side': outcome,
            'book_side': body['side'],
            'yes_price_dollars': f'{yes_price:.4f}',
            'no_price_dollars': f'{1 - yes_price:.4f}',
            'initial_count_fp': f'{count:.2f}',
            'fill_count_fp': f'{filled:.2f}',
            'remaining_count_fp': f'{rest:.2f}',
            'taker_fill_cost_dollars': f'{cost:.4f}',
            'maker_fill_cost_dollars': '0.0000',
            'taker_fees_dollars': f'{paid:.4f}',
            'maker_fees_dollars': '0.0000',
            'created_time': '2026-12-21T12:00:00Z',
        }
        return httpx.Response(
            201,
            json={
                'order_id': order_id,
                'client_order_id': body['client_order_id'],
                'fill_count': f'{filled:.2f}',
                'remaining_count': f'{rest:.2f}',
            },
        )


@pytest.fixture(scope='module')
def pem(tmp_path_factory):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = tmp_path_factory.mktemp('kalshi') / 'demo-key.pem'
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return str(path)


@pytest.fixture
def exchange(monkeypatch, tmp_path, pem):
    fake = FakeKalshi()
    original = venues.KALSHI_API
    venues.set_transport(httpx.MockTransport(fake.handler))
    venues.set_kalshi_api(KALSHI_DEMO_API_URL)
    monkeypatch.setenv('KALSHI_API_KEY_ID', KEY_ID)
    monkeypatch.setenv('KALSHI_PRIVATE_KEY_PATH', pem)
    monkeypatch.delenv('PRED_MARKET_CLI_KILL_SWITCH', raising=False)
    monkeypatch.setenv(
        'PRED_MARKET_CLI_KILL_SWITCH_FILE', str(tmp_path / 'kill.switch')
    )
    monkeypatch.setattr(KalshiTrader, '_read_delays', (0, 0, 0))
    yield fake
    venues.set_transport(None)
    venues.set_kalshi_api(original)


def build(tmp_path, fake, **settings):
    srv = Server('live-test')
    config = live.LiveConfig(env='demo', state_dir=tmp_path / 'state', **settings)
    desk = live.register(
        srv,
        config,
        wrap=server._agent_errors,
        transport=httpx.MockTransport(fake.handler),
    )
    return srv, desk


@contextlib.asynccontextmanager
async def connect(srv, elicitation_callback=None, mode=None):
    """An in-process client session; ``mode='legacy'`` asks mcp >= 2 for 2025-11-25.

    mcp 1.x speaks one protocol, on which the form is sent mid-call.
    """
    if Client is not None:
        options = {'mode': mode} if mode else {}
        async with Client(
            srv, elicitation_callback=elicitation_callback, **options
        ) as client:
            yield client
    else:
        async with create_connected_server_and_client_session(
            srv, elicitation_callback=elicitation_callback
        ) as session:
            yield session


def field(obj, name):
    """A field by its mcp 2.x name, or by the camelCase name mcp 1.x uses."""
    if hasattr(obj, name):
        return getattr(obj, name)
    first, *rest = name.split('_')
    return getattr(obj, first + ''.join(part.title() for part in rest))


class ToolFailed(Exception):
    pass


async def call(client, name, **arguments):
    result = await client.call_tool(name, arguments)
    if field(result, 'is_error'):
        raise ToolFailed(result.content[0].text if result.content else 'tool error')
    return field(result, 'structured_content')


def approver(action='accept', tick=True, seen=None):
    async def callback(context, params):
        if seen is not None:
            seen.append(params.message)
        content = {'place_order': tick} if action == 'accept' else None
        return mcp_types.ElicitResult(action=action, content=content)

    return callback


async def order(client, **overrides):
    args = {
        'market_id': MARKET,
        'side': 'yes',
        'contracts': 2,
        'limit_price': 0.45,
        'time_in_force': 'ioc',
    }
    args.update(overrides)
    preview = await call(client, 'live_preview_order', **args)
    return preview, await call(
        client, 'live_place_order', confirmation_code=preview['confirmation_code']
    )


def audit(desk) -> list[dict]:
    return [json.loads(line) for line in desk.audit.path.read_text().splitlines()]


async def test_live_tools_exist_only_when_enabled(exchange, tmp_path):
    default = {t.name for t in await server.mcp.list_tools()}
    assert not {n for n in default if n.startswith('live_')}

    srv, _ = build(tmp_path, exchange)
    tools = {t.name: t for t in await srv.list_tools()}
    assert set(tools) == {
        'live_status',
        'live_preview_order',
        'live_place_order',
        'live_cancel_order',
        'live_orders',
        'live_positions',
    }
    place = tools['live_place_order']
    assert field(place.annotations, 'destructive_hint') is True
    assert field(place.annotations, 'read_only_hint') is False
    assert (place.meta or {}).get('anthropic/requiresUserInteraction') is True
    assert field(tools['live_preview_order'].annotations, 'read_only_hint') is True
    for tool in tools.values():
        names = set(field(tool, 'input_schema').get('properties', {}))
        assert not names & {'api_key', 'key_id', 'private_key', 'private_key_path'}


async def test_preview_then_approved_place_fills(exchange, tmp_path):
    srv, desk = build(tmp_path, exchange)
    seen: list[str] = []
    async with connect(srv, elicitation_callback=approver(seen=seen)) as client:
        preview, placed = await order(client)

    assert preview['money'] == 'demo funds (not real money)'
    assert preview['book'] == {'best_ask': '0.45', 'best_bid': '0.4'}
    assert preview['estimate_now']['contracts_filling_now'] == '2'
    assert preview['estimate_now']['cost_usd'] == '0.9000'
    # Largest fee per contract at 0.45 is 0.0174, so 2 x (0.45 + 0.0174).
    assert preview['max_cost_usd'] == '0.9348'

    assert placed['status'] == 'filled'
    assert placed['sent'] is True
    assert placed['filled_contracts'] == '2'
    assert placed['average_price'] == '0.45'
    assert placed['fees_usd'] == '0.0347'
    assert placed['venue_order_id'] == 'ord-1'

    [message] = seen
    assert 'DEMO' in message and 'Buy 2 YES' in message and '$0.9348' in message
    [body] = exchange.bodies()
    assert body['side'] == 'bid' and body['price'] == '0.45'
    assert body['time_in_force'] == 'immediate_or_cancel'
    assert body['client_order_id'] == placed['client_order_id']

    kinds = [e['kind'] for e in audit(desk)]
    assert kinds == ['preview', 'submit', 'result', 'release']
    # Only what the fill used stays counted against the day.
    assert desk.audit.spent(audit(desk)[1]['day']) == D('0.9347')


@pytest.mark.parametrize('mode', [None, 'legacy'])
@pytest.mark.parametrize('action,sent', [('accept', True), ('decline', False)])
async def test_confirmation_form_on_each_protocol(
    exchange, tmp_path, mode, action, sent
):
    # On mcp >= 2 the default protocol, 2026-07-28, carries the form as an
    # input-required result and the call is retried; 'legacy' sends it mid-call.
    srv, _ = build(tmp_path, exchange)
    seen: list[str] = []
    async with connect(
        srv, mode=mode, elicitation_callback=approver(action, seen=seen)
    ) as client:
        _, placed = await order(client)

    assert len(seen) == 1
    assert placed['sent'] is sent
    assert len(exchange.bodies()) == int(sent)


async def test_buying_no_is_an_ask_on_the_yes_book(exchange, tmp_path):
    srv, _ = build(tmp_path, exchange)
    async with connect(srv, elicitation_callback=approver()) as client:
        _, placed = await order(client, side='no', contracts=1, limit_price=0.6)

    [body] = exchange.bodies()
    assert body['side'] == 'ask' and body['price'] == '0.40'
    assert placed['status'] == 'filled'
    assert placed['average_price'] == '0.6'
    assert exchange.position == -1


@pytest.mark.parametrize(
    'callback',
    [approver(action='decline'), approver(action='cancel'), approver(tick=False)],
)
async def test_order_is_not_sent_without_approval(exchange, tmp_path, callback):
    srv, desk = build(tmp_path, exchange)
    async with connect(srv, elicitation_callback=callback) as client:
        _, placed = await order(client)

    assert placed['status'] == 'declined' and placed['sent'] is False
    assert exchange.bodies() == []
    assert [e['kind'] for e in audit(desk)] == ['preview', 'declined']


async def test_client_without_confirmation_form_is_refused(exchange, tmp_path):
    srv, _ = build(tmp_path, exchange)
    async with connect(srv) as client:
        with pytest.raises(ToolFailed, match='--confirm token'):
            await order(client)
    assert exchange.bodies() == []


async def test_token_mode_relies_on_the_client_prompt(exchange, tmp_path):
    srv, _ = build(tmp_path, exchange, confirm='token')
    async with connect(srv) as client:
        _, placed = await order(client)
    assert placed['status'] == 'filled'


async def test_confirmation_codes_work_once_and_expire(exchange, tmp_path):
    srv, desk = build(tmp_path, exchange, confirm='token')
    async with connect(srv) as client:
        preview, _ = await order(client)
        with pytest.raises(ToolFailed, match='already used'):
            await call(
                client,
                'live_place_order',
                confirmation_code=preview['confirmation_code'],
            )

        stale = await call(
            client,
            'live_preview_order',
            market_id=MARKET,
            side='yes',
            contracts=1,
            limit_price=0.45,
        )
        clock = desk._clock
        desk._clock = lambda: clock() + 121
        with pytest.raises(ToolFailed, match='expired'):
            await call(
                client, 'live_place_order', confirmation_code=stale['confirmation_code']
            )
    assert len(exchange.bodies()) == 1


@pytest.mark.parametrize(
    'settings,args,message',
    [
        ({}, {'contracts': 5}, 'per-order cap'),
        ({}, {'limit_price': 0.51}, 'price band'),
        ({'markets': ('KXOTHER',)}, {}, 'outside the markets'),
        ({}, {'limit_price': 0.455}, 'whole cent'),
        ({}, {'contracts': 0}, 'between 1 and'),
    ],
)
async def test_limits_refuse_the_preview(exchange, tmp_path, settings, args, message):
    srv, _ = build(tmp_path, exchange, confirm='token', **settings)
    async with connect(srv) as client:
        with pytest.raises(ToolFailed, match=message):
            await order(client, **args)
    assert exchange.bodies() == []


async def test_closed_market_and_kill_switch_refuse_orders(
    exchange, tmp_path, monkeypatch
):
    srv, _ = build(tmp_path, exchange, confirm='token')
    async with connect(srv) as client:
        exchange.status = 'closed'
        with pytest.raises(ToolFailed, match='not open for trading'):
            await order(client)
        exchange.status = 'active'
        preview = await call(
            client,
            'live_preview_order',
            market_id=MARKET,
            side='yes',
            contracts=1,
            limit_price=0.45,
        )
        (tmp_path / 'kill.switch').write_text('stop')
        with pytest.raises(ToolFailed, match='kill switch'):
            await call(
                client,
                'live_place_order',
                confirmation_code=preview['confirmation_code'],
            )
    assert exchange.bodies() == []


async def test_daily_cap_counts_every_order_of_the_day(exchange, tmp_path):
    srv, _ = build(
        tmp_path, exchange, confirm='token', max_order_usd=1, max_daily_usd=1.5
    )
    async with connect(srv) as client:
        first = await call(
            client,
            'live_preview_order',
            market_id=MARKET,
            side='yes',
            contracts=2,
            limit_price=0.45,
        )
        second = await call(
            client,
            'live_preview_order',
            market_id=MARKET,
            side='yes',
            contracts=2,
            limit_price=0.45,
        )
        await call(
            client, 'live_place_order', confirmation_code=first['confirmation_code']
        )
        with pytest.raises(ToolFailed, match='daily cap'):
            await call(
                client,
                'live_place_order',
                confirmation_code=second['confirmation_code'],
            )
        with pytest.raises(ToolFailed, match='daily cap'):
            await order(client)
    assert len(exchange.bodies()) == 1


async def test_resting_order_blocks_until_cancelled(exchange, tmp_path):
    srv, desk = build(tmp_path, exchange, confirm='token')
    async with connect(srv) as client:
        _, resting = await order(client, limit_price=0.30, time_in_force='gtc')
        assert resting['status'] == 'placed'
        assert resting['resting_contracts'] == '2'

        with pytest.raises(ToolFailed, match='still open'):
            await order(client)

        listed = await call(client, 'live_orders', status='resting')
        assert [o['order_id'] for o in listed['orders']] == ['ord-1']
        assert listed['orders'][0]['placed_by_this_server'] is True
        assert listed['orders'][0]['holds'] == 'yes'

        cancelled = await call(client, 'live_cancel_order', order_id='ord-1')
        assert cancelled['status'] == 'canceled'
        assert cancelled['cancelled_contracts'] == '2.00'

        _, filled = await order(client)
        assert filled['status'] == 'filled'

    releases = [e for e in audit(desk) if e['kind'] == 'release']
    # The cancelled order used nothing, so its whole reservation, 2 x (0.30 + the
    # 0.0147 fee per contract at 0.30), came back.
    assert releases[0]['amount'] == '0.6294'


async def test_cancel_refuses_orders_placed_elsewhere(exchange, tmp_path):
    srv, _ = build(tmp_path, exchange, confirm='token')
    async with connect(srv) as client:
        with pytest.raises(ToolFailed, match='not placed through this server'):
            await call(client, 'live_cancel_order', order_id='ord-99')
    assert not [r for r in exchange.requests if r.method == 'DELETE']


async def test_cancel_that_cannot_be_read_back_says_it_was_sent(exchange, tmp_path):
    srv, desk = build(tmp_path, exchange, confirm='token')
    async with connect(srv) as client:
        await order(client, limit_price=0.30, time_in_force='gtc')
        exchange.order_reads_fail = True
        with pytest.raises(
            ToolFailed, match='accepted the cancel.*Do not cancel again'
        ):
            await call(client, 'live_cancel_order', order_id='ord-1')
        exchange.order_reads_fail = False
        # The next order first reconciles the cancelled one, then goes through.
        _, filled = await order(client)
        assert filled['status'] == 'filled'

    assert [r.method for r in exchange.requests].count('DELETE') == 1
    cancels = [e for e in audit(desk) if e['kind'] == 'cancel']
    assert cancels[0]['status'] is None
    assert cancels[0]['reduced_by'] == '2.00'


async def test_unknown_outcome_blocks_and_keeps_the_budget(exchange, tmp_path):
    srv, desk = build(tmp_path, exchange, confirm='token')
    exchange.create_status = 503
    async with connect(srv) as client:
        _, placed = await order(client)
        assert placed['status'] == 'unknown'
        assert placed['requires_reconciliation'] is True
        exchange.create_status = None
        with pytest.raises(ToolFailed, match='still open or its outcome is unknown'):
            await order(client)
    assert len(exchange.bodies()) == 1
    assert not [e for e in audit(desk) if e['kind'] == 'release']


async def test_account_reads_and_demo_routing(exchange, tmp_path):
    srv, _ = build(tmp_path, exchange, confirm='token')
    async with connect(srv) as client:
        await order(client)
        positions = await call(client, 'live_positions')
        orders = await call(client, 'live_orders', status='all')
        status = await call(client, 'live_status')

    assert positions['positions'] == [
        {
            'market_id': MARKET,
            'holds': 'yes',
            'contracts': '2.00',
            'exposure_usd': '0.9000',
            'realized_pnl_usd': '0.0000',
            'fees_paid_usd': '0.0347',
        }
    ]
    assert orders['orders'][0]['status'] == 'executed'
    assert status['exchange'] == 'Kalshi demo'
    assert status['credentials_configured'] is True
    assert status['limits']['spent_today_usd'] == '0.9347'
    assert {r.url.host for r in exchange.requests} == {'demo-api.kalshi.co'}

    text = json.dumps([positions, orders, status])
    assert KEY_ID not in text
    assert 'demo-key.pem' not in text


async def test_missing_credentials_fail_before_any_request(
    exchange, tmp_path, monkeypatch
):
    monkeypatch.delenv('KALSHI_API_KEY_ID')
    srv, _ = build(tmp_path, exchange, confirm='token')
    async with connect(srv) as client:
        status = await call(client, 'live_status')
        with pytest.raises(ToolFailed, match='credentials are not configured'):
            await order(client)
    assert status['credentials_configured'] is False
    assert exchange.requests == []


def test_config_rejects_unsafe_limits():
    with pytest.raises(ValueError):
        live.LiveConfig(env='production')
    with pytest.raises(ValueError):
        live.LiveConfig(env='demo', max_order_usd=20, max_daily_usd=10)
    with pytest.raises(ValueError):
        live.LiveConfig(env='demo', max_order_usd=0)


def test_limits_read_as_typed():
    config = live.LiveConfig(
        env='demo', max_order_usd=2.0, max_daily_usd=10.0, price_band=0.05
    )
    assert [str(config.max_order_usd), str(config.max_daily_usd)] == ['2', '10']
    assert str(config.price_band) == '0.05'
    text = live.instructions(config)
    assert '$2 per order' in text and '$10 per UTC day' in text


def test_main_parses_live_flags(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        server, 'enable_live', lambda config: seen.setdefault('config', config)
    )
    monkeypatch.setattr(
        server.mcp, 'run', lambda transport: seen.setdefault('run', transport)
    )

    server.main(
        [
            '--live',
            'demo',
            '--max-order-usd',
            '1',
            '--max-daily-usd',
            '3',
            '--markets',
            'KXFED, KXCPI',
        ]
    )

    config = seen['config']
    assert (config.env, config.max_order_usd, config.max_daily_usd) == (
        'demo',
        D('1'),
        D('3'),
    )
    assert config.markets == ('KXFED', 'KXCPI')
    assert seen['run'] == 'stdio'
    with pytest.raises(SystemExit):
        server.main(['--live', 'demo', '--max-order-usd', '20'])


def test_main_without_live_flag_keeps_the_paper_server(monkeypatch):
    monkeypatch.setattr(server, 'enable_live', lambda config: pytest.fail('enabled'))
    monkeypatch.setattr(server.mcp, 'run', lambda transport: None)
    server.main([])


async def test_enable_live_on_the_real_server(monkeypatch, tmp_path):
    lowlevel = getattr(server.mcp, '_lowlevel_server', None) or server.mcp._mcp_server
    before = lowlevel.instructions
    original = venues.KALSHI_API
    try:
        server.enable_live(live.LiveConfig(env='demo', state_dir=tmp_path))
        names = {t.name for t in await server.mcp.list_tools()}
        assert 'live_place_order' in names
        assert 'Live trading is ON' in lowlevel.instructions
        assert 'demo exchange' in lowlevel.instructions
        assert venues.KALSHI_API == KALSHI_DEMO_API_URL
        with pytest.raises(RuntimeError):
            server.enable_live(live.LiveConfig(env='demo', state_dir=tmp_path))
    finally:
        for name in [t.name for t in await server.mcp.list_tools()]:
            if name.startswith('live_'):
                server.mcp.remove_tool(name)
        lowlevel.instructions = before
        venues.set_kalshi_api(original)

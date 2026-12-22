"""Opt-in real-order tools for the Oracle3 MCP server (Kalshi only).

The tools exist only when ``oracle3-mcp`` starts with ``--live demo`` (Kalshi's
demo exchange, fake money) or ``--live prod`` (real money). Every order takes
two calls. ``live_preview_order`` checks the order against the server's limits
and returns a confirmation code that works once and expires after two minutes.
``live_place_order`` redeems the code, asks the person to approve the order in
the client's confirmation form (MCP elicitation) unless the server runs with
``--confirm token``, and submits it through Oracle3's Kalshi trading engine.
The engine records each order in a SQLite journal before sending it and never
resubmits an order whose outcome is unknown.

The limits come from the command line, and no tool can change them: a dollar
cap per order and per UTC day (contracts x (limit price + largest fee)), a band
above the best ask that a buy limit may not exceed, and an optional list of
allowed market-ticker prefixes. The kill switch file (``~/.oracle3/kill.switch``)
blocks new orders. Credentials are read from KALSHI_API_KEY_ID and
KALSHI_PRIVATE_KEY_PATH in the server's environment and never appear in a
tool's arguments or results.
"""

import asyncio
import functools
import json
import os
import re
import secrets
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal

import httpx
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from oracle3.fees import KalshiSchedule
from oracle3.mcp_server import venues
from oracle3.position.position_manager import Position
from oracle3.risk.risk_manager import RiskManager
from oracle3.ticker.ticker import CashTicker, KalshiTicker, Ticker
from oracle3.trader.kalshi_trader import (
    KALSHI_API_URL,
    KALSHI_DEMO_API_URL,
    KalshiApiError,
)
from oracle3.trader.trader import kill_switch_active, kill_switch_path
from oracle3.trader.types import (
    OrderFailureReason,
    OrderStatus,
    PlaceOrderResult,
    TradeSide,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows: one server process is assumed
    fcntl = None  # type: ignore[assignment]

try:  # mcp >= 2
    from mcp.server.mcpserver import Context
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import Context  # type: ignore[no-redef,attr-defined]

try:  # mcp >= 2: one approval flow for every protocol version
    from mcp.server.elicitation import ElicitationResult
    from mcp.server.mcpserver.resolve import Elicit, Resolve
except ImportError:  # mcp 1.x: the tool body asks with ctx.elicit
    ElicitationResult = Elicit = Resolve = None  # type: ignore[assignment,misc]

ENVIRONMENTS = {'demo': KALSHI_DEMO_API_URL, 'prod': KALSHI_API_URL}
TIME_IN_FORCE = {'ioc': 'immediate_or_cancel', 'gtc': 'good_till_canceled'}
OPEN_MARKET = {'active', 'open'}
CENT = Decimal('0.01')
HALF = Decimal('0.5')
MAX_PENDING = 20
APPROVAL_SECONDS = 300.0
_TICKER = re.compile(r'[A-Za-z0-9._-]{1,100}')
# Failures the engine reports before anything is sent to Kalshi.
_NOT_SENT = {
    OrderFailureReason.INVALID_ORDER,
    OrderFailureReason.INSUFFICIENT_CASH,
    OrderFailureReason.RISK_CHECK_FAILED,
    OrderFailureReason.TRADING_DISABLED,
    OrderFailureReason.MARKET_NOT_ALLOWED,
    OrderFailureReason.DUPLICATE_ORDER,
    OrderFailureReason.RECONCILIATION_REQUIRED,
}
_OPEN = {OrderStatus.PLACED, OrderStatus.PARTIALLY_FILLED, OrderStatus.UNKNOWN}


def _decimal(value: Any, name: str) -> Decimal:
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f'{name} must be a number') from exc
    if not number.is_finite():
        raise ValueError(f'{name} must be finite')
    return number


def _money(value: Decimal, rounding: str = ROUND_CEILING) -> str:
    return f'{value.quantize(Decimal("0.0001"), rounding):f}'


def _plain(value: Decimal) -> str:
    """Decimal without trailing zeros or exponent: 2.00 -> '2', 0.4500 -> '0.45'."""
    return format(value.normalize(), 'f')


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


@dataclass(frozen=True)
class LiveConfig:
    """The mandate a live server runs under; set once at startup."""

    env: str
    max_order_usd: Decimal = Decimal('2')
    max_daily_usd: Decimal = Decimal('10')
    markets: tuple[str, ...] = ()
    price_band: Decimal = Decimal('0.05')
    confirm: str = 'elicit'
    code_ttl_seconds: float = 120.0
    state_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.env not in ENVIRONMENTS:
            raise ValueError(f'live environment must be one of {sorted(ENVIRONMENTS)}')
        if self.confirm not in ('elicit', 'token'):
            raise ValueError("confirm must be 'elicit' or 'token'")
        for name in ('max_order_usd', 'max_daily_usd', 'price_band'):
            # 2.0 from the command line is shown as $2, not $2.0.
            number = _decimal(getattr(self, name), name)
            object.__setattr__(self, name, Decimal(_plain(number)))
        if self.max_order_usd <= 0 or self.max_daily_usd <= 0:
            raise ValueError('the dollar caps must be positive')
        if self.max_order_usd > self.max_daily_usd:
            raise ValueError('the per-order cap cannot exceed the daily cap')
        if not 0 <= self.price_band < 1:
            raise ValueError('the price band must be at least 0 and below 1')
        if not self.code_ttl_seconds > 0:
            raise ValueError('the confirmation-code lifetime must be positive')
        markets = tuple(
            m.strip().upper() for m in self.markets if isinstance(m, str) and m.strip()
        )
        object.__setattr__(self, 'markets', markets)

    @property
    def base_url(self) -> str:
        return ENVIRONMENTS[self.env]

    @property
    def real_money(self) -> bool:
        return self.env == 'prod'

    @property
    def money(self) -> str:
        return 'REAL MONEY' if self.real_money else 'demo funds (not real money)'

    @property
    def directory(self) -> Path:
        root = self.state_dir or os.environ.get('ORACLE3_MCP_LIVE_DIR')
        base = Path(root) if root else Path.home() / '.oracle3' / 'mcp_live'
        return base.expanduser() / self.env

    def allows(self, market_id: str) -> bool:
        return not self.markets or market_id.upper().startswith(self.markets)


def instructions(config: LiveConfig) -> str:
    """Server instructions added when live trading is on."""
    where = (
        'Kalshi with REAL MONEY'
        if config.real_money
        else 'the Kalshi demo exchange with demo funds'
    )
    markets = ', '.join(config.markets) if config.markets else 'any market'
    approval = (
        'The user then approves each order in a confirmation form the client shows.'
        if config.confirm == 'elicit'
        else "The client's own tool-approval prompt is the user's approval."
    )
    text = f"""
Live trading is ON: live_place_order sends orders to {where}. Never place an
order the user did not ask for. Flow: live_preview_order checks the order and
returns a confirmation_code; show the preview to the user and call
live_place_order with the code only after they agree. Codes work once and
expire after {int(config.code_ttl_seconds)} seconds. {approval}
Orders are limit buys of YES or NO. To exit a position, buy the other side;
Kalshi nets YES against NO. Time in force ioc (default) fills what crosses now
and cancels the rest; gtc rests on the book and blocks further orders in this
session until it fills or live_cancel_order cancels it.
Server limits no tool can change: ${config.max_order_usd} per order and
${config.max_daily_usd} per UTC day, counted as contracts x (limit price +
largest fee); buy limits at most {config.price_band} above the best ask;
markets: {markets}. The kill switch file blocks all new orders.
"""
    if not config.real_money:
        text += (
            'In demo mode every Kalshi read, including search_markets and '
            'get_quote, comes from the demo exchange.\n'
        )
    return text


class AuditLog:
    """Append-only JSON lines; the day's spend is summed from this file.

    A 'submit' event adds an order's maximum cost to its UTC day; a 'release'
    event returns the part a finished order did not use. The file is locked
    while a submission is checked and recorded, so two server processes cannot
    both spend the last of a day's budget.
    """

    def __init__(self, path: Path):
        self.path = path

    def _open(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, 'a+', encoding='utf-8')  # noqa: SIM115
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return handle

    def _read(self, handle: Any) -> list[dict[str, Any]]:
        handle.seek(0)
        events = []
        for number, line in enumerate(handle.read().splitlines(), 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError('not an object')
                if event.get('kind') == 'submit':
                    _decimal(event['max_cost'], 'max_cost')
                elif event.get('kind') == 'release':
                    _decimal(event['amount'], 'amount')
            except (ValueError, KeyError) as exc:
                raise ValueError(
                    f'audit log line {number} of {self.path} is unreadable; '
                    'fix or move the file before trading'
                ) from exc
            events.append(event)
        return events

    @staticmethod
    def _spent(events: list[dict[str, Any]], day: str) -> Decimal:
        total = Decimal('0')
        for event in events:
            if event.get('day') != day:
                continue
            if event.get('kind') == 'submit':
                total += Decimal(str(event['max_cost']))
            elif event.get('kind') == 'release':
                total -= Decimal(str(event['amount']))
        return total

    def _write(self, handle: Any, event: dict[str, Any]) -> None:
        handle.write(json.dumps(event, default=str, sort_keys=True) + '\n')
        handle.flush()
        os.fsync(handle.fileno())

    def spent(self, day: str) -> Decimal:
        if not self.path.exists():
            return Decimal('0')
        with self._open() as handle:
            return self._spent(self._read(handle), day)

    def append(self, event: dict[str, Any]) -> None:
        with self._open() as handle:
            self._write(handle, event)

    def reserve(self, event: dict[str, Any], limit: Decimal) -> Decimal | None:
        """Record a submission if its day stays within ``limit``; returns the new total."""
        with self._open() as handle:
            total = self._spent(self._read(handle), event['day']) + Decimal(
                str(event['max_cost'])
            )
            if total > limit:
                return None
            self._write(handle, event)
            return total

    def release(self, client_order_id: str, used: Decimal) -> Decimal | None:
        """Return, once, the part of an order's reservation it did not use."""
        with self._open() as handle:
            events = self._read(handle)
            submit = next(
                (
                    e
                    for e in events
                    if e.get('kind') == 'submit'
                    and e.get('client_order_id') == client_order_id
                ),
                None,
            )
            if submit is None or any(
                e.get('kind') == 'release'
                and e.get('client_order_id') == client_order_id
                for e in events
            ):
                return None
            amount = Decimal(str(submit['max_cost'])) - used
            if amount <= 0:
                return None
            self._write(
                handle,
                {
                    'kind': 'release',
                    'at': _now(),
                    'day': submit['day'],
                    'client_order_id': client_order_id,
                    'amount': _money(amount, ROUND_FLOOR),
                },
            )
            return amount


class MandateRisk(RiskManager):
    """Engine-side backstop: buys only, allowed markets, per-order cap before fees."""

    def __init__(self, config: LiveConfig):
        self.config = config

    async def check_trade(
        self, ticker: Ticker, side: TradeSide, quantity: Decimal, price: Decimal
    ) -> bool:
        market = getattr(ticker, 'market_ticker', '')
        return (
            side == TradeSide.BUY
            and bool(market)
            and self.config.allows(market)
            and quantity * price <= self.config.max_order_usd
        )


@dataclass(frozen=True)
class Intent:
    market_id: str
    side: str
    contracts: int
    limit_price: Decimal
    time_in_force: str

    def describe(self) -> str:
        tif = (
            'immediate-or-cancel'
            if self.time_in_force == 'ioc'
            else 'good till cancelled'
        )
        return (
            f'Buy {self.contracts} {self.side.upper()} of {self.market_id} '
            f'at up to ${self.limit_price} each, {tif}'
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            'market_id': self.market_id,
            'action': 'buy',
            'side': self.side,
            'contracts': self.contracts,
            'limit_price': str(self.limit_price),
            'time_in_force': self.time_in_force,
        }


@dataclass(frozen=True)
class Estimate:
    best_ask: Decimal | None
    best_bid: Decimal | None
    fills_now: Decimal
    cost_now: Decimal
    fees_now: Decimal
    max_cost: Decimal


@dataclass
class Pending:
    """A previewed order waiting for live_place_order."""

    intent: Intent
    title: str
    estimate: Estimate
    expires_at: float
    asked_at: float | None = None  # when the confirmation form was first shown


class Approval(BaseModel):
    """Form shown to the person before a live order is sent."""

    place_order: bool = Field(
        default=False, description='Tick to send this order to Kalshi.'
    )


NO_FORM = (
    'this MCP client cannot show a confirmation form (MCP elicitation), so the '
    'order was not sent. Restart the server with --confirm token to rely on the '
    "client's own tool-approval prompt instead."
)


def _client_can_elicit(ctx: Any) -> bool:
    """Whether the client declared form elicitation (a bare capability counts)."""
    caps = None
    for owner in (ctx, getattr(ctx, 'session', None)):
        try:
            caps = getattr(owner, 'client_capabilities', None)
        except Exception:
            caps = None
        if caps is not None:
            break
    if caps is None:
        try:
            caps = ctx.session.client_params.capabilities
        except Exception:
            return False
    elicitation = getattr(caps, 'elicitation', None)
    if elicitation is None:
        return False
    return (
        getattr(elicitation, 'form', None) is not None
        or getattr(elicitation, 'url', None) is None
    )


def _approved(answer: Any) -> bool:
    data = getattr(answer, 'data', None)
    return getattr(answer, 'action', None) == 'accept' and (
        getattr(data, 'place_order', False) is True
    )


def _book_levels(levels: Any) -> list[tuple[Decimal, Decimal]]:
    return [(_decimal(p, 'price'), _decimal(q, 'size')) for p, q in levels or []]


def _used(result: PlaceOrderResult) -> Decimal | None:
    """Money a finished order used; None while it may still trade or is unknown."""
    order = result.order
    if order is None:
        return Decimal('0') if result.failure_reason in _NOT_SENT else None
    if order.status in _OPEN or order.requires_reconciliation:
        return None
    return order.filled_quantity * order.average_price + order.commission


def _used_by_venue_order(order: dict[str, Any]) -> Decimal | None:
    """Money a finished buy order used, from Kalshi's own order record."""
    if order.get('status') not in ('canceled', 'cancelled', 'executed'):
        return None
    keys = (
        'taker_fill_cost_dollars',
        'maker_fill_cost_dollars',
        'taker_fees_dollars',
        'maker_fees_dollars',
    )
    try:
        return sum((_decimal(order.get(k) or 0, k) for k in keys), Decimal('0'))
    except ValueError:
        return None


class LiveDesk:
    """State behind the live tools: limits, pending confirmations, engine, audit."""

    def __init__(
        self,
        config: LiveConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.audit = AuditLog(config.directory / 'audit.jsonl')
        self.journal_path = config.directory / 'journal.sqlite'
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        # One engine session per server process: a journal written by an earlier
        # process cannot be trusted to describe the account after a restart.
        self.namespace = f'mcp-{stamp}-{os.getpid()}-{secrets.token_hex(3)}'
        self._pending: dict[str, Pending] = {}
        self._lock = asyncio.Lock()
        self._trader: Any = None
        self._transport = transport
        self._clock = clock

    # -- engine -----------------------------------------------------------

    def trader(self) -> Any:
        if self._trader is None:
            from oracle3.data.market_data_manager import MarketDataManager
            from oracle3.position.position_manager import PositionManager
            from oracle3.trader.kalshi_trader import KalshiTrader

            if not (
                os.environ.get('KALSHI_API_KEY_ID')
                and os.environ.get('KALSHI_PRIVATE_KEY_PATH')
            ):
                raise ValueError(
                    'Kalshi credentials are not configured: set KALSHI_API_KEY_ID and '
                    "KALSHI_PRIVATE_KEY_PATH in the MCP server's environment"
                )
            self.config.directory.mkdir(parents=True, exist_ok=True)
            self._trader = KalshiTrader(
                MarketDataManager(),
                MandateRisk(self.config),
                PositionManager(),
                journal_path=self.journal_path,
                journal_namespace=self.namespace,
                base_url=self.config.base_url,
                time_in_force='immediate_or_cancel',
                transport=self._transport,
            )
        return self._trader

    def _settle(self, results: list[PlaceOrderResult]) -> None:
        """Return unused budget for orders that are now finished."""
        for result in results:
            used = _used(result)
            if used is not None and result.client_order_id:
                self.audit.release(result.client_order_id, used)

    async def _reconcile(self, trader: Any) -> None:
        if trader.reconciliation_required:
            self._settle(await trader.reconcile_pending_orders())

    # -- checks -----------------------------------------------------------

    def _intent(
        self,
        market_id: str,
        side: str,
        contracts: int,
        limit_price: float,
        time_in_force: str,
    ) -> Intent:
        market_id = (market_id or '').strip()
        if not _TICKER.fullmatch(market_id):
            raise ValueError('market_id must be a Kalshi market ticker')
        if side not in ('yes', 'no'):
            raise ValueError("side must be 'yes' or 'no'")
        if isinstance(contracts, bool) or not isinstance(contracts, int):
            raise ValueError('contracts must be a whole number')
        if not 1 <= contracts <= 100_000:
            raise ValueError('contracts must be between 1 and 100000')
        price = _decimal(limit_price, 'limit_price')
        if price != price.quantize(CENT) or not CENT <= price <= 1 - CENT:
            raise ValueError('limit_price must be a whole cent between 0.01 and 0.99')
        if time_in_force not in TIME_IN_FORCE:
            raise ValueError("time_in_force must be 'ioc' or 'gtc'")
        if not self.config.allows(market_id):
            raise ValueError(
                f'{market_id} is outside the markets this server may trade '
                f'({", ".join(self.config.markets)})'
            )
        return Intent(market_id, side, contracts, price.quantize(CENT), time_in_force)

    @staticmethod
    def _estimate(intent: Intent, book: dict[str, Any], schedule: Any) -> Estimate:
        asks = _book_levels(book[intent.side]['asks'])
        bids = _book_levels(book[intent.side]['bids'])
        left = Decimal(intent.contracts)
        filled = cost = fees = Decimal('0')
        for price, size in asks:
            if price > intent.limit_price or left <= 0:
                break
            take = min(size, left)
            filled += take
            cost += take * price
            fees += schedule.fee(price, take)
            left -= take
        # The fee grows with P*(1-P), which peaks at 0.5, so no fill can cost
        # more per contract than the fee at min(limit, 0.5). Charging it per
        # contract also bounds the rounding of any split into several fills.
        per_contract = schedule.fee(min(intent.limit_price, HALF), 1)
        return Estimate(
            best_ask=asks[0][0] if asks else None,
            best_bid=bids[0][0] if bids else None,
            fills_now=filled,
            cost_now=cost,
            fees_now=fees,
            max_cost=(intent.limit_price + per_contract) * intent.contracts,
        )

    def _check_limits(self, intent: Intent, estimate: Estimate) -> None:
        band = self.config.price_band
        # With no ask to buy from, a resting bid is measured from the best bid;
        # with an empty book only the dollar caps apply.
        reference, label = estimate.best_ask, 'ask'
        if reference is None:
            reference, label = estimate.best_bid, 'bid'
        if reference is not None and intent.limit_price > reference + band:
            raise ValueError(
                f'limit ${intent.limit_price} is more than ${band} above the best '
                f'{intent.side.upper()} {label} ${reference} (server price band)'
            )
        if estimate.max_cost > self.config.max_order_usd:
            raise ValueError(
                f'this order could cost up to ${_money(estimate.max_cost)} with fees, '
                f'over the ${self.config.max_order_usd} per-order cap'
            )

    def _check_day(self, estimate: Estimate) -> Decimal:
        spent = self.audit.spent(_today())
        if spent + estimate.max_cost > self.config.max_daily_usd:
            raise ValueError(
                f"today's orders (UTC) already count ${_money(spent)} of the "
                f'${self.config.max_daily_usd} daily cap; this one could cost '
                f'${_money(estimate.max_cost)}'
            )
        return spent

    @staticmethod
    def _check_kill_switch() -> None:
        if kill_switch_active():
            raise ValueError(
                f'the kill switch is on ({kill_switch_path()} exists or '
                'PRED_MARKET_CLI_KILL_SWITCH=1); no new orders are sent'
            )

    async def _market_state(self, intent: Intent) -> tuple[dict[str, Any], Estimate]:
        market = await venues.kalshi_market(intent.market_id)
        status = str(market.get('status', '')).lower()
        if status not in OPEN_MARKET:
            raise ValueError(
                f'{intent.market_id} is {status or "not open"}, not open for trading'
            )
        book = await venues.kalshi_orderbook(intent.market_id, depth=50)
        series = await venues.kalshi_series(market['event_ticker'])
        schedule = KalshiSchedule.from_series(series)
        return market, self._estimate(intent, book, schedule)

    @staticmethod
    def _session_block(trader: Any) -> str:
        rows = trader.order_journal.records(pending_only=True)
        ids = ', '.join(r['venue_order_id'] or r['client_order_id'] for r in rows)
        return (
            'an earlier order in this session is still open or its outcome is '
            f'unknown ({ids or trader.reconciliation_reason}). Cancel a resting order '
            'with live_cancel_order or wait for it to fill. If the outcome is unknown, '
            'check live_orders and the Kalshi website, then restart the MCP server.'
        )

    # -- tools ------------------------------------------------------------

    def status(self, ctx: Any) -> dict[str, Any]:
        day = _today()
        spent = self.audit.spent(day)
        session: dict[str, Any] = {'namespace': self.namespace}
        if self._trader is not None:
            session['open_or_unknown_orders'] = [
                r['venue_order_id'] or r['client_order_id']
                for r in self._trader.order_journal.records(pending_only=True)
            ]
        remaining = max(self.config.max_daily_usd - spent, Decimal('0'))
        return {
            'live_trading': True,
            'exchange': f'Kalshi {self.config.env}',
            'api': self.config.base_url,
            'money': self.config.money,
            'limits': {
                'max_order_usd': str(self.config.max_order_usd),
                'max_daily_usd': str(self.config.max_daily_usd),
                'spent_today_usd': _money(spent),
                'remaining_today_usd': _money(remaining, ROUND_FLOOR),
                'utc_day': day,
                'price_band': str(self.config.price_band),
                'markets': list(self.config.markets) or 'any',
            },
            'confirmation': self.config.confirm,
            'client_shows_confirmation_form': _client_can_elicit(ctx),
            'kill_switch': {
                'on': kill_switch_active(),
                'file': str(kill_switch_path()),
            },
            'credentials_configured': bool(
                os.environ.get('KALSHI_API_KEY_ID')
                and os.environ.get('KALSHI_PRIVATE_KEY_PATH')
            ),
            'audit_log': str(self.audit.path),
            'journal': str(self.journal_path),
            'session': session,
        }

    async def preview(
        self,
        market_id: str,
        side: str,
        contracts: int,
        limit_price: float,
        time_in_force: str,
    ) -> dict[str, Any]:
        intent = self._intent(market_id, side, contracts, limit_price, time_in_force)
        self._check_kill_switch()
        self.trader()  # fail before any work when credentials are missing
        market, estimate = await self._market_state(intent)
        self._check_limits(intent, estimate)
        spent = self._check_day(estimate)
        now = self._clock()
        for code in [c for c, p in self._pending.items() if p.expires_at < now]:
            del self._pending[code]
        while len(self._pending) >= MAX_PENDING:
            self._pending.pop(next(iter(self._pending)))
        code = secrets.token_hex(4)
        title = str(market.get('title', ''))
        self._pending[code] = Pending(
            intent, title, estimate, now + self.config.code_ttl_seconds
        )
        self.audit.append(
            {
                'kind': 'preview',
                'at': _now(),
                'day': _today(),
                'session': self.namespace,
                'order': intent.as_dict(),
                'max_cost': _money(estimate.max_cost),
            }
        )
        remainder = (
            'cancelled at once (ioc)'
            if intent.time_in_force == 'ioc'
            else 'rests on the book (gtc)'
        )
        return {
            'confirmation_code': code,
            'expires_in_seconds': int(self.config.code_ttl_seconds),
            'exchange': f'Kalshi {self.config.env}',
            'money': self.config.money,
            'summary': intent.describe(),
            'order': intent.as_dict(),
            'title': title,
            'book': {
                'best_ask': None
                if estimate.best_ask is None
                else str(estimate.best_ask),
                'best_bid': None
                if estimate.best_bid is None
                else str(estimate.best_bid),
            },
            'estimate_now': {
                'contracts_filling_now': _plain(estimate.fills_now),
                'cost_usd': _money(estimate.cost_now),
                'fees_usd': _money(estimate.fees_now),
                'unfilled_remainder': remainder,
            },
            'max_cost_usd': _money(estimate.max_cost),
            'limits': {
                'max_order_usd': str(self.config.max_order_usd),
                'spent_today_usd': _money(spent),
                'max_daily_usd': str(self.config.max_daily_usd),
            },
            'next_step': (
                'Show this preview to the user. Only after they agree, call '
                'live_place_order with confirmation_code.'
            ),
        }

    def _approval_text(self, code: str, pending: Pending) -> str:
        """The confirmation form's text; it must not change while the form is open."""
        intent, estimate = pending.intent, pending.estimate
        lines = [
            'REAL MONEY on Kalshi'
            if self.config.real_money
            else 'Kalshi DEMO (fake money)',
            intent.describe() + '.',
        ]
        if pending.title:
            lines.append(f'Market: {pending.title}')
        lines.append(f'Most it can cost: ${_money(estimate.max_cost)} including fees.')
        if estimate.best_ask is None:
            lines.append(
                f'No {intent.side.upper()} ask on the book at preview; nothing fills at once.'
            )
        else:
            lines.append(
                f'Best {intent.side.upper()} ask at preview ${estimate.best_ask}; '
                f'{_plain(estimate.fills_now)} of {intent.contracts} would fill at once.'
            )
        lines.append(
            f'Server limits: ${self.config.max_order_usd} per order, '
            f'${self.config.max_daily_usd} per UTC day.'
        )
        lines.append(f'Confirmation code {code}.')
        return '\n'.join(lines)

    def _pending_for(self, code: str) -> Pending:
        pending = self._pending.get(code)
        if pending is None:
            raise ValueError(
                'unknown or already used confirmation code; call live_preview_order again'
            )
        # Once the form is shown the person gets APPROVAL_SECONDS to answer it.
        deadline = (
            pending.expires_at
            if pending.asked_at is None
            else pending.asked_at + APPROVAL_SECONDS
        )
        if self._clock() > deadline:
            self._pending.pop(code, None)
            raise ValueError(
                'the confirmation code expired; call live_preview_order again'
            )
        return pending

    def approval_request(self, code: str, ctx: Any) -> Any:
        """What live_place_order needs first: a confirmation form, or nothing in token mode.

        Runs before the tool body, and again on each round of a multi-round
        call, so it must ask the same question every time it runs.
        """
        code = (code or '').strip()
        pending = self._pending_for(code)
        if self.config.confirm == 'token':
            return Approval(place_order=True)
        if pending.asked_at is None:
            if not _client_can_elicit(ctx):
                raise ValueError(NO_FORM)
            pending.asked_at = self._clock()
        return Elicit(self._approval_text(code, pending), Approval)

    async def _ask_inline(self, code: str, pending: Pending, ctx: Any) -> Any:
        """mcp 1.x: show the confirmation form from inside the tool call."""
        if self.config.confirm == 'token':
            return SimpleNamespace(action='accept', data=Approval(place_order=True))
        if not _client_can_elicit(ctx):
            raise ValueError(NO_FORM)
        pending.asked_at = self._clock()
        try:
            return await asyncio.wait_for(
                ctx.elicit(message=self._approval_text(code, pending), schema=Approval),
                APPROVAL_SECONDS,
            )
        except Exception as exc:
            raise ValueError(
                f'the confirmation form failed ({type(exc).__name__}); '
                'the order was not sent'
            ) from exc

    async def place(self, code: str, ctx: Any, approval: Any = None) -> dict[str, Any]:
        code = (code or '').strip()
        pending = self._pending_for(code)
        if approval is None:  # mcp 1.x has no resolvers
            approval = await self._ask_inline(code, pending, ctx)
        if self._pending.pop(code, None) is None:
            raise ValueError(
                'unknown or already used confirmation code; call live_preview_order again'
            )
        intent = pending.intent
        if not _approved(approval):
            self.audit.append(
                {
                    'kind': 'declined',
                    'at': _now(),
                    'day': _today(),
                    'session': self.namespace,
                    'order': intent.as_dict(),
                }
            )
            return {
                'status': 'declined',
                'sent': False,
                'summary': intent.describe(),
                'note': 'The user did not approve the order; nothing was sent.',
            }
        async with self._lock:
            # Approval came first; the order still has to pass every check now.
            self._check_kill_switch()
            _, estimate = await self._market_state(intent)
            self._check_limits(intent, estimate)
            trader = self.trader()
            await self._reconcile(trader)
            if trader.reconciliation_required:
                raise ValueError(self._session_block(trader))
            self._check_day(estimate)
            self._check_kill_switch()
            balance = await trader.get_balance()
            cash = _decimal(balance.get('balance_dollars'), 'balance_dollars')
            trader.position_manager.update_position(
                Position(CashTicker.KALSHI_USD, cash, Decimal('1'), Decimal('0'))
            )
            key = f'oracle3-mcp-{secrets.token_hex(8)}'
            submit = {
                'kind': 'submit',
                'at': _now(),
                'day': _today(),
                'session': self.namespace,
                'client_order_id': key,
                'order': intent.as_dict(),
                'max_cost': _money(estimate.max_cost),
                'exchange': self.config.env,
            }
            if self.audit.reserve(submit, self.config.max_daily_usd) is None:
                raise ValueError('the daily cap was reached; the order was not sent')
            ticker = KalshiTicker(
                symbol=intent.market_id
                if intent.side == 'yes'
                else f'{intent.market_id}_NO',
                market_ticker=intent.market_id,
                is_no_side=intent.side == 'no',
            )
            try:
                result = await trader.place_order(
                    TradeSide.BUY,
                    ticker,
                    intent.limit_price,
                    Decimal(intent.contracts),
                    key,
                    time_in_force=TIME_IN_FORCE[intent.time_in_force],
                )
            except BaseException as exc:
                self.audit.append(
                    {
                        'kind': 'result',
                        'at': _now(),
                        'day': submit['day'],
                        'session': self.namespace,
                        'client_order_id': key,
                        'error': type(exc).__name__,
                    }
                )
                raise
            payload = self._result(intent, result)
            self.audit.append(
                {
                    'kind': 'result',
                    'at': _now(),
                    'day': submit['day'],
                    'session': self.namespace,
                    'client_order_id': key,
                    'result': payload,
                }
            )
            self._settle([result])
            return payload

    def _result(self, intent: Intent, result: PlaceOrderResult) -> dict[str, Any]:
        order = result.order
        reason = result.failure_reason.value if result.failure_reason else None
        payload: dict[str, Any] = {
            'status': result.status,
            'sent': not (order is None and result.failure_reason in _NOT_SENT),
            'exchange': f'Kalshi {self.config.env}',
            'money': self.config.money,
            'summary': intent.describe(),
            'client_order_id': result.client_order_id,
            'venue_order_id': result.venue_order_id
            or (order.venue_order_id if order else ''),
            'failure_reason': reason,
            'requires_reconciliation': result.requires_reconciliation,
        }
        if order is not None:
            filled = order.filled_quantity
            payload.update(
                {
                    'filled_contracts': _plain(filled),
                    'average_price': _plain(order.average_price) if filled else None,
                    'fees_usd': _plain(order.commission),
                    'cost_usd': _money(filled * order.average_price + order.commission),
                    'resting_contracts': _plain(order.remaining)
                    if order.status
                    in {OrderStatus.PLACED, OrderStatus.PARTIALLY_FILLED}
                    else '0',
                }
            )
            if order.rejection_reason:
                payload['rejection_reason'] = order.rejection_reason
        payload['note'] = self._note(intent, result)
        return payload

    @staticmethod
    def _note(intent: Intent, result: PlaceOrderResult) -> str:
        order = result.order
        if order is None:
            reason = result.failure_reason.value if result.failure_reason else 'failed'
            return f'Not sent: {reason}.'
        filled = order.filled_quantity
        side = intent.side.upper()
        if order.status is OrderStatus.UNKNOWN or order.execution_uncertain:
            return (
                'The outcome is unknown. Do not retry this order; check live_orders. '
                'New orders stay blocked in this session until it is resolved.'
            )
        if order.status is OrderStatus.REJECTED:
            return f'Kalshi rejected the order: {order.rejection_reason or "no reason given"}.'
        if order.status is OrderStatus.FILLED:
            return (
                f'Bought {_plain(filled)} {side} at an average '
                f'${_plain(order.average_price)}; '
                f'fees ${_plain(order.commission)}.'
            )
        if order.status in {OrderStatus.PLACED, OrderStatus.PARTIALLY_FILLED}:
            return (
                f'{_plain(filled)} filled; {_plain(order.remaining)} rest on the book at '
                f'${intent.limit_price}. Cancel with live_cancel_order; no other order '
                'can be placed in this session while it is open.'
            )
        if filled:
            return (
                f'Bought {_plain(filled)} of {intent.contracts} {side} at an average '
                f'${_plain(order.average_price)}; the rest was cancelled (immediate-or-cancel).'
            )
        return (
            f'Nothing was offered at or below ${intent.limit_price}; the order was '
            'cancelled without a fill (immediate-or-cancel).'
        )

    async def cancel(self, order_id: str) -> dict[str, Any]:
        order_id = (order_id or '').strip()
        trader = self.trader()
        row = trader.order_journal.find_venue_order(order_id)
        if row is None:
            raise ValueError(
                f'order {order_id!r} was not placed through this server; cancel it on '
                'the Kalshi website or with the tool that placed it'
            )
        market = row['request']['ticker'].get('market_ticker', '')
        async with self._lock:
            ack = await trader.cancel_order(order_id, market)
            try:
                order = await trader.get_order(order_id, until_closed=True)
            except (KalshiApiError, TimeoutError, httpx.HTTPError) as exc:
                self.audit.append(
                    {
                        'kind': 'cancel',
                        'at': _now(),
                        'day': _today(),
                        'session': self.namespace,
                        'venue_order_id': order_id,
                        'reduced_by': ack.get('reduced_by'),
                        'status': None,
                    }
                )
                raise ValueError(
                    f'Kalshi accepted the cancel ({ack.get("reduced_by")} contracts), '
                    f'but the order could not be read back ({type(exc).__name__}). '
                    'Do not cancel again; check live_orders and live_positions.'
                ) from exc
            if row['namespace'] == self.namespace:
                await self._reconcile(trader)
            else:
                used = _used_by_venue_order(order)
                if used is not None:
                    self.audit.release(row['client_order_id'], used)
        self.audit.append(
            {
                'kind': 'cancel',
                'at': _now(),
                'day': _today(),
                'session': self.namespace,
                'venue_order_id': order_id,
                'reduced_by': ack.get('reduced_by'),
                'status': order.get('status'),
            }
        )
        return {
            'order_id': order_id,
            'market_id': market,
            'cancelled_contracts': ack.get('reduced_by'),
            'status': order.get('status'),
            'filled_contracts': order.get('fill_count_fp'),
            'remaining_contracts': order.get('remaining_count_fp'),
            'note': 'Cancelled. Contracts filled before the cancel stay in the position.',
        }

    @staticmethod
    def _order_row(order: dict[str, Any], mine: set[str]) -> dict[str, Any]:
        holds = order.get('outcome_side')
        price = order.get('yes_price_dollars' if holds == 'yes' else 'no_price_dollars')
        return {
            'order_id': order.get('order_id'),
            'market_id': order.get('ticker'),
            'holds': holds,
            'price': price,
            'contracts': order.get('initial_count_fp'),
            'filled': order.get('fill_count_fp'),
            'remaining': order.get('remaining_count_fp'),
            'status': order.get('status'),
            'created': order.get('created_time'),
            'placed_by_this_server': order.get('order_id') in mine,
        }

    async def orders(self, status: str, limit: int) -> dict[str, Any]:
        trader = self.trader()
        rows = await trader.get_orders(
            status=None if status == 'all' else status, limit=max(1, min(limit, 200))
        )
        mine = trader.order_journal.venue_order_ids()
        return {
            'exchange': f'Kalshi {self.config.env}',
            'status_filter': status,
            'count': len(rows),
            'orders': [self._order_row(o, mine) for o in rows],
        }

    async def positions(self) -> dict[str, Any]:
        trader = self.trader()
        balance = await trader.get_balance()
        rows = await trader.get_positions()
        positions = []
        for row in rows:
            count = _decimal(row.get('position_fp', row.get('position')), 'position')
            positions.append(
                {
                    'market_id': row.get('ticker'),
                    'holds': 'yes' if count > 0 else 'no',
                    'contracts': str(abs(count)),
                    'exposure_usd': row.get('market_exposure_dollars'),
                    'realized_pnl_usd': row.get('realized_pnl_dollars'),
                    'fees_paid_usd': row.get('fees_paid_dollars'),
                }
            )
        return {
            'exchange': f'Kalshi {self.config.env}',
            'money': self.config.money,
            'cash_usd': balance.get('balance_dollars'),
            'portfolio_value_usd': balance.get('portfolio_value_dollars'),
            'positions': positions,
        }


# -- registration -----------------------------------------------------------

READ = ToolAnnotations(readOnlyHint=True, openWorldHint=True)
PLACE = ToolAnnotations(
    title='Place a Kalshi order',
    readOnlyHint=False,
    destructiveHint=True,
    idempotentHint=False,
    openWorldHint=True,
)
CANCEL = ToolAnnotations(
    title='Cancel a Kalshi order',
    readOnlyHint=False,
    destructiveHint=True,
    idempotentHint=True,
    openWorldHint=True,
)
PLACE_DOC = """Send the order a live_preview_order call prepared. This places a real order on Kalshi (real money unless the server runs in demo mode).

Use it only after the user has seen the preview and agreed. Unless the server
runs with --confirm token, the user must also approve the order in a
confirmation form; if they decline, nothing is sent. The server then re-checks
its limits against a fresh order book, records the order in its journal,
submits it and reads the result back from Kalshi. Returns status (filled,
partially_filled, placed = resting, cancelled = unfilled immediate-or-cancel
remainder, rejected, unknown, declined), filled contracts, average price, fees
and the Kalshi order id. After an unknown result never resubmit: check
live_orders.
"""
# Claude Code asks the person before every call of a tool carrying this flag,
# even in its auto and bypass-permissions modes.
ASK_USER = {'anthropic/requiresUserInteraction': True}

MarketArg = Annotated[
    str,
    Field(
        description='Kalshi market ticker, e.g. KXFEDDECISION-28JAN-H0, as returned by search_markets.'
    ),
]
SideArg = Annotated[
    Literal['yes', 'no'],
    Field(
        description="Outcome to buy: 'yes' or 'no'. To exit a position, buy the other side."
    ),
]
ContractsArg = Annotated[int, Field(description='Whole contracts to buy, at least 1.')]
PriceArg = Annotated[
    float,
    Field(
        description='Highest price per contract in dollars: a whole cent from 0.01 to 0.99.'
    ),
]
TifArg = Annotated[
    Literal['ioc', 'gtc'],
    Field(
        description=(
            "'ioc' (default): fill what crosses now and cancel the rest. "
            "'gtc': rest on the book until filled or cancelled."
        )
    ),
]
CodeArg = Annotated[
    str, Field(description='confirmation_code returned by live_preview_order.')
]
OrderIdArg = Annotated[
    str, Field(description='Kalshi order id, from live_place_order or live_orders.')
]
StatusArg = Annotated[
    Literal['resting', 'canceled', 'executed', 'all'],
    Field(
        description="Which orders to list: 'resting' (default), 'canceled', 'executed' or 'all'."
    ),
]


def _venue_errors(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Turn venue failures into errors the agent can read."""

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return await fn(*args, **kwargs)
        except (KalshiApiError, TimeoutError, httpx.HTTPError, sqlite3.Error) as exc:
            raise ValueError(f'{type(exc).__name__}: {exc}') from exc

    return wrapper


def _place_tool(
    desk: LiveDesk, wrap: Callable[[Callable[..., Any]], Callable[..., Any]]
) -> Callable[..., Any]:
    """live_place_order; with mcp >= 2 a resolver shows the confirmation form first."""
    if Resolve is not None:

        async def approve(confirmation_code: str, ctx: Context) -> Any:
            return desk.approval_request(confirmation_code, ctx)

        async def live_place_order(
            confirmation_code: CodeArg,
            approval: Annotated[ElicitationResult[Approval], Resolve(wrap(approve))],
            ctx: Context,
        ) -> dict[str, Any]:
            return await desk.place(confirmation_code, ctx, approval)

    else:

        async def live_place_order(  # type: ignore[misc]
            confirmation_code: CodeArg, ctx: Context
        ) -> dict[str, Any]:
            return await desk.place(confirmation_code, ctx)

    live_place_order.__doc__ = PLACE_DOC
    return live_place_order


def register(
    server: Any,
    config: LiveConfig,
    *,
    wrap: Callable[[Callable[..., Any]], Callable[..., Any]] = lambda fn: fn,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LiveDesk:
    """Add the live tools to ``server`` and return the desk that backs them."""
    desk = LiveDesk(config, transport=transport)

    async def live_status(ctx: Context) -> dict[str, Any]:
        """Show the live-trading setup: exchange (demo or real money), server limits, today's spend, how orders are confirmed and the kill switch.

        Call it before the first live order. It contacts no exchange and needs no
        credentials. credentials_configured says whether the server has Kalshi
        keys; it never shows them.
        """
        return desk.status(ctx)

    async def live_preview_order(
        market_id: MarketArg,
        side: SideArg,
        contracts: ContractsArg,
        limit_price: PriceArg,
        time_in_force: TifArg = 'ioc',
    ) -> dict[str, Any]:
        """Check a limit buy of YES or NO on Kalshi against the server's limits and return a confirmation code. Sends no order.

        Reads the market, its order book and its fee schedule from the exchange
        this server trades on, estimates what would fill now, and computes the
        most the order could cost: contracts x (limit + largest possible fee).
        Show the preview to the user, then call live_place_order with
        confirmation_code only if they agree. The code works once and expires
        after expires_in_seconds. Breaking a server limit (per-order or daily
        cap, price band, allowed markets) or an active kill switch is an error
        that names the limit.
        """
        return await desk.preview(
            market_id, side, contracts, limit_price, time_in_force
        )

    live_place_order = _place_tool(desk, wrap)

    async def live_cancel_order(order_id: OrderIdArg) -> dict[str, Any]:
        """Cancel a resting Kalshi order that this server placed, then report its final fills.

        Cancelling reduces exposure, so it works with the kill switch on. Orders
        placed elsewhere (the Kalshi website, other programs) must be cancelled
        there. Contracts that filled before the cancel stay in the position.
        """
        return await desk.cancel(order_id)

    async def live_orders(
        status: StatusArg = 'resting', limit: int = 50
    ) -> dict[str, Any]:
        """List the Kalshi account's orders, newest first, marking the ones this server placed.

        holds is the outcome the order buys (yes or no) and price is per contract
        on that side. Needs the server's Kalshi credentials; read only.
        """
        return await desk.orders(status, limit)

    async def live_positions() -> dict[str, Any]:
        """Show the Kalshi account's cash and open positions.

        Kalshi nets YES against NO in each market, so a position holds yes or no.
        Exposure, realized profit and fees are Kalshi's own figures in dollars.
        Needs the server's Kalshi credentials; read only.
        """
        return await desk.positions()

    tools: list[tuple[Callable[..., Any], ToolAnnotations, dict[str, Any] | None]] = [
        (live_status, READ, None),
        (live_preview_order, READ, None),
        (live_place_order, PLACE, ASK_USER),
        (live_cancel_order, CANCEL, None),
        (live_orders, READ, None),
        (live_positions, READ, None),
    ]
    for fn, annotations, meta in tools:
        handler = wrap(_venue_errors(fn))
        try:
            server.add_tool(handler, annotations=annotations, meta=meta)
        except TypeError:  # an mcp release without tool metadata
            server.add_tool(handler, annotations=annotations)
    return desk

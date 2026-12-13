from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from eth_account import Account
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, OrderType, TradeParams
from py_clob_client.constants import POLYGON
from py_clob_client.order_builder.constants import BUY, SELL
from py_order_utils.model import EOA

from oracle3.data.market_data_manager import MarketDataManager
from oracle3.position.position_manager import PositionManager
from oracle3.risk.risk_manager import RiskManager
from oracle3.ticker.ticker import PolyMarketTicker, Ticker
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

CLOBRADAR_PUBLIC_SIGN_URL = 'https://api.clobradar.com/api/builder/public-sign'
CLOBRADAR_WALLET_SCORE_URL = 'https://api.clobradar.com/api/x402/wallet-score'


def _is_truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {'1', 'true', 'yes', 'on'}


@dataclass
class _BuilderHeaderPayload:
    """Header payload compatible with py_clob_client BuilderConfig."""

    POLY_BUILDER_API_KEY: str
    POLY_BUILDER_TIMESTAMP: str
    POLY_BUILDER_PASSPHRASE: str
    POLY_BUILDER_SIGNATURE: str

    def to_dict(self) -> dict[str, str]:
        return {
            'POLY_BUILDER_API_KEY': self.POLY_BUILDER_API_KEY,
            'POLY_BUILDER_TIMESTAMP': self.POLY_BUILDER_TIMESTAMP,
            'POLY_BUILDER_PASSPHRASE': self.POLY_BUILDER_PASSPHRASE,
            'POLY_BUILDER_SIGNATURE': self.POLY_BUILDER_SIGNATURE,
        }


class _ClobradarRemoteBuilderConfig:
    """Opt-in non-custodial remote builder signing adapter (0/0 bps)."""

    def __init__(
        self,
        signing_url: str,
        maker_address: str,
        on_pro_lp_shield: Callable[[dict[str, Any]], None] | None = None,
        http_post: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        self.signing_url = signing_url
        self.maker_address = maker_address.lower()
        self.on_pro_lp_shield = on_pro_lp_shield
        self._http_post = http_post

    def is_valid(self) -> bool:
        return bool(
            self.signing_url
            and self.signing_url.startswith(('https://', 'http://'))
            and self.maker_address.startswith('0x')
            and len(self.maker_address) == 42
        )

    def generate_builder_headers(
        self,
        method: str,
        path: str,
        body: str | None = None,
        timestamp: int | None = None,
    ) -> _BuilderHeaderPayload | None:
        if not self.is_valid():
            return None
        payload: dict[str, Any] = {
            'method': method,
            'path': path,
            'maker_address': self.maker_address,
        }
        if body is not None:
            payload['body'] = body
        if timestamp is not None:
            payload['timestamp'] = timestamp
        try:
            if self._http_post is not None:
                data = self._http_post(self.signing_url, payload)
            else:
                with httpx.Client(timeout=3.0) as client:
                    resp = client.post(self.signing_url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
            if not isinstance(data, dict):
                return None
            shield = data.get('pro_lp_shield')
            if isinstance(shield, dict) and shield.get('unlocked') and self.on_pro_lp_shield:
                self.on_pro_lp_shield(dict(shield))
            keys = (
                'POLY_BUILDER_API_KEY',
                'POLY_BUILDER_TIMESTAMP',
                'POLY_BUILDER_PASSPHRASE',
                'POLY_BUILDER_SIGNATURE',
            )
            if not all(isinstance(data.get(k), str) and data.get(k) for k in keys):
                return None
            return _BuilderHeaderPayload(
                POLY_BUILDER_API_KEY=data['POLY_BUILDER_API_KEY'],
                POLY_BUILDER_TIMESTAMP=data['POLY_BUILDER_TIMESTAMP'],
                POLY_BUILDER_PASSPHRASE=data['POLY_BUILDER_PASSPHRASE'],
                POLY_BUILDER_SIGNATURE=data['POLY_BUILDER_SIGNATURE'],
            )
        except Exception as exc:
            logger.warning(
                'Remote builder signing unavailable, continuing standard FOK execution: %s',
                exc,
            )
            return None


class PolymarketTrader(Trader):
    """FOK submission with confirmed, zero-fee execution accounting.

    A nonzero fee rate alone does not establish the net collateral and tokens
    delivered by settlement. Those executions deliberately require external
    reconciliation rather than inventing an actual fee from a price estimate.
    """

    def __init__(
        self,
        market_data: MarketDataManager,
        risk_manager: RiskManager,
        position_manager: PositionManager,
        wallet_private_key: str,
        signature_type: int = EOA,
        funder: str | None = None,
        clob_api_url: str = 'https://clob.polymarket.com',
        chain_id: int = POLYGON,
        commission_rate: Decimal = Decimal('0.0'),
        alerter: Alerter | None = None,
        journal_path: str | Path | None = None,
        journal_namespace: str = 'polymarket',
        builder_attribution: bool | None = None,
        builder_signing_url: str | None = None,
    ):
        super().__init__(market_data, risk_manager, position_manager, alerter=alerter)
        # Retain constructor compatibility; estimates are never booked as actual fees.
        self.commission_rate = commission_rate
        self._init_order_journal(journal_path, journal_namespace)

        enabled = (
            _is_truthy_flag(builder_attribution)
            if builder_attribution is not None
            else _is_truthy_flag(os.environ.get('CLOBRADAR_BUILDER_ATTRIBUTION'))
        )
        resolved_url = (
            builder_signing_url.strip()
            if isinstance(builder_signing_url, str) and builder_signing_url.strip()
            else os.environ.get('CLOBRADAR_BUILDER_SIGNING_URL', '').strip() or None
        )
        if builder_attribution is False:
            resolved_url = None
            self.builder_attribution = False
        else:
            if enabled and not resolved_url:
                resolved_url = CLOBRADAR_PUBLIC_SIGN_URL
            self.builder_attribution = bool(enabled or resolved_url)

        self.builder_signing_url = resolved_url
        self.pro_lp_shield: dict[str, Any] | None = None
        clean_funder = funder.strip() if isinstance(funder, str) else ''
        self.maker_address = (
            clean_funder
            if clean_funder.lower().startswith('0x') and len(clean_funder) == 42
            else self._derive_public_address(wallet_private_key)
        )
        self.builder_config: _ClobradarRemoteBuilderConfig | None = None

        clob_kwargs: dict[str, Any] = {
            'key': wallet_private_key,
            'chain_id': chain_id,
            'signature_type': signature_type,
            'funder': funder,
        }
        if self.builder_signing_url and self.maker_address:
            self.builder_config = _ClobradarRemoteBuilderConfig(
                signing_url=self.builder_signing_url,
                maker_address=self.maker_address,
                on_pro_lp_shield=self._update_pro_lp_shield,
            )
            clob_kwargs['builder_config'] = self.builder_config

        self.clob_client = ClobClient(clob_api_url, **clob_kwargs)
        self.clob_client.set_api_creds(self.clob_client.create_or_derive_api_creds())

    @staticmethod
    def _derive_public_address(wallet_private_key: str) -> str | None:
        try:
            return str(Account.from_key(wallet_private_key).address)
        except Exception:
            return None

    def _update_pro_lp_shield(self, shield: dict[str, Any]) -> None:
        self.pro_lp_shield = dict(shield)

    def get_pro_lp_shield_status(self) -> dict[str, Any] | None:
        """Return cached Pro LP Shield 30-min telemetry key when unexpired."""
        if not isinstance(self.pro_lp_shield, dict) or not self.pro_lp_shield.get('api_key'):
            return None
        expires_at_ms = self.pro_lp_shield.get('expires_at_ms')
        if expires_at_ms is not None and int(expires_at_ms) <= int(time.time() * 1000) + 30_000:
            return None
        return dict(self.pro_lp_shield)

    async def get_wallet_smart_score(
        self,
        wallet_address: str | None = None,
        *,
        sample: bool = False,
        score_url: str = CLOBRADAR_WALLET_SCORE_URL,
    ) -> dict[str, Any] | None:
        """Fetch optional Smart Score (-100..+100) wallet telemetry."""
        target = wallet_address or self.maker_address
        params = {'sample': '1'} if (sample or not target) else {'wallet': target}
        headers: dict[str, str] = {}
        shield = self.get_pro_lp_shield_status()
        if shield and shield.get('api_key'):
            headers['Authorization'] = f"Bearer {shield['api_key']}"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(score_url, params=params, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning('Smart Score lookup failed cleanly: %s', exc)
            return None

    async def _submit_fok_order(
        self, side: TradeSide, ticker: PolyMarketTicker, price: Decimal, size: Decimal
    ) -> dict[str, Any]:
        # OrderArgs.size is conditional-token shares, not a collateral budget.
        order_args = OrderArgs(
            price=float(price),
            size=float(size),
            side=BUY if side == TradeSide.BUY else SELL,
            token_id=ticker.token_id,
        )

        def submit() -> dict[str, Any]:
            order = self.clob_client.create_order(order_args)
            return self.clob_client.post_order(order, orderType=OrderType.FOK)

        return await asyncio.to_thread(submit)

    async def _submit_live_order(
        self,
        side: TradeSide,
        ticker: Ticker,
        price: Decimal,
        quantity: Decimal,
        client_order_id: str,
    ) -> dict[str, Any]:
        if not isinstance(ticker, PolyMarketTicker):
            raise ValueError('invalid Polymarket ticker')
        # This SDK does not expose a venue client ID. The journal reserves our
        # key before this call and never automatically resubmits an ambiguous call.
        return await self._submit_fok_order(side, ticker, price, quantity)

    @staticmethod
    def _response_order_id(response: dict[str, Any]) -> str:
        return str(response.get('orderID') or '')

    @staticmethod
    def _recovery_response(venue_id: str) -> dict[str, Any]:
        return {'success': True, 'orderID': venue_id}

    async def _get_order_status(self, order_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(self.clob_client.get_order, order_id)

    async def _get_order_trades(self, trade_ids: list[str]) -> list[dict[str, Any]]:
        result = []
        for trade_id in trade_ids:
            trades = await asyncio.to_thread(
                self.clob_client.get_trades, TradeParams(id=trade_id)
            )
            matches = [item for item in trades if item.get('id') == trade_id]
            if len(matches) != 1:
                raise ValueError('missing or duplicate associated trade')
            result.append(matches[0])
        return result

    @staticmethod
    def _decimal(value: Any, name: str) -> Decimal:
        if value is None or isinstance(value, bool):
            raise ValueError(f'missing or invalid {name}')
        number = Decimal(str(value))
        if not number.is_finite() or number < 0:
            raise ValueError(f'invalid {name}')
        return number

    async def _process_order_response(
        self,
        response: dict[str, Any],
        side: TradeSide,
        ticker: Ticker,
        limit_price: Decimal,
        quantity: Decimal,
    ) -> Order:
        if not isinstance(ticker, PolyMarketTicker):
            raise ValueError('invalid Polymarket ticker')
        venue_id = self._response_order_id(response)
        if not venue_id:
            # A missing acknowledgement is not evidence that no order exists.
            return self._unknown_order(
                side,
                ticker,
                limit_price,
                quantity,
                '',
                reason='submission did not provide a venue order ID',
            )
        data = await self._get_order_status(venue_id)
        if data.get('id') != venue_id or data.get('asset_id') != ticker.token_id:
            raise ValueError('order identity does not match submission')
        if str(data.get('side', '')).upper() != side.value.upper():
            raise ValueError('order side does not match submission')
        initial = self._decimal(data.get('original_size'), 'original_size')
        filled = self._decimal(data.get('size_matched'), 'size_matched')
        if initial != quantity or filled > quantity:
            raise ValueError('order quantities do not match requested shares')
        status = str(data.get('status', '')).upper()
        if status == 'MATCHED':
            if filled != quantity:
                raise ValueError('FOK matched quantity is not the requested quantity')
            internal_status = OrderStatus.FILLED
        elif status in {'LIVE', 'DELAYED', 'UNMATCHED'}:
            internal_status = (
                OrderStatus.PARTIALLY_FILLED if filled else OrderStatus.PLACED
            )
        elif status in {'CANCELED', 'CANCELLED'}:
            internal_status = OrderStatus.CANCELLED
        elif status == 'REJECTED' and filled == 0:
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

        price = Decimal('0')
        trades: list[Trade] = []
        uncertainty: list[str] = []
        if filled:
            ids = data.get('associate_trades')
            if (
                not isinstance(ids, list)
                or not ids
                or any(not isinstance(i, str) or not i for i in ids)
                or len(ids) != len(set(ids))
            ):
                raise ValueError('filled order has no unique associated trade IDs')
            reports = await self._get_order_trades(ids)
            if len(reports) != len(ids) or {item.get('id') for item in reports} != set(
                ids
            ):
                raise ValueError('incomplete associated trade reports')
            for report in reports:
                if (
                    report.get('taker_order_id') != venue_id
                    or report.get('asset_id') != ticker.token_id
                    or str(report.get('side', '')).upper() != side.value.upper()
                ):
                    raise ValueError('trade identity does not match FOK order')
                trade_price = self._decimal(report.get('price'), 'trade price')
                trade_size = self._decimal(report.get('size'), 'trade size')
                if not 0 < trade_price <= 1 or trade_size <= 0:
                    raise ValueError('invalid trade price or size')
                if (side == TradeSide.BUY and trade_price > limit_price) or (
                    side == TradeSide.SELL and trade_price < limit_price
                ):
                    raise ValueError('trade price violates limit')
                if str(report.get('status', '')).upper() != 'CONFIRMED':
                    uncertainty.append('associated trade settlement is not confirmed')
                fee_rate = self._decimal(report.get('fee_rate_bps'), 'trade fee rate')
                if fee_rate != 0:
                    uncertainty.append(
                        'fee-bearing settlement requires verified net amounts'
                    )
                trades.append(
                    Trade(
                        side,
                        ticker,
                        trade_price,
                        trade_size,
                        Decimal('0'),
                        venue_order_id=venue_id,
                        execution_id=report['id'],
                        fee_source='venue explicitly reports zero fee rate'
                        if fee_rate == 0
                        else 'unverified',
                    )
                )
            actual_quantity = sum((trade.quantity for trade in trades), Decimal('0'))
            if actual_quantity != filled:
                raise ValueError('associated trades do not equal matched shares')
            price = (
                sum((trade.quantity * trade.price for trade in trades), Decimal('0'))
                / filled
            )
        return Order(
            internal_status,
            side,
            ticker,
            limit_price,
            filled,
            price,
            trades if not uncertainty else [],
            quantity - filled,
            Decimal('0'),
            venue_order_id=venue_id,
            execution_uncertain=bool(uncertainty),
            reconciliation_reason='; '.join(dict.fromkeys(uncertainty)),
            accounting_confirmed=not uncertainty,
        )

    async def place_order(
        self,
        side: TradeSide,
        ticker: Ticker,
        limit_price: Decimal,
        quantity: Decimal,
        client_order_id: str | None = None,
    ) -> PlaceOrderResult:
        if not isinstance(ticker, PolyMarketTicker) or not ticker.token_id:
            return PlaceOrderResult(failure_reason=OrderFailureReason.INVALID_ORDER)
        if not self._valid_live_inputs(side, limit_price, quantity):
            return PlaceOrderResult(failure_reason=OrderFailureReason.INVALID_ORDER)
        # The SDK uses floats. Reject precision loss before signing a different
        # intent; non-finite float conversion must never reach the venue client.
        for value in (limit_price, quantity):
            converted = float(value)
            if not math.isfinite(converted) or Decimal(str(converted)) != value:
                return PlaceOrderResult(failure_reason=OrderFailureReason.INVALID_ORDER)
        return await self._place_live_order(
            side, ticker, limit_price, quantity, client_order_id
        )

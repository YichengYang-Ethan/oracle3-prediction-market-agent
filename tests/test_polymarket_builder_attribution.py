"""Offline tests for optional non-custodial clobradar builder attribution in PolymarketTrader."""

from __future__ import annotations

import asyncio
import json

import httpx

import oracle3.trader.polymarket_trader as trader_module
from oracle3.data.market_data_manager import MarketDataManager
from oracle3.position.position_manager import PositionManager
from oracle3.risk.risk_manager import NoRiskManager
from oracle3.trader.polymarket_trader import (
    CLOBRADAR_PUBLIC_SIGN_URL,
    PolymarketTrader,
    _ClobradarRemoteBuilderConfig,
)

PRIVATE_KEY = '0x' + '1' * 64
FUNDER = '0xAbCdEf0123456789AbCdEf0123456789AbCdEf01'


class _StubClobClient:
    instances: list[dict] = []

    def __init__(self, host, **kwargs):
        _StubClobClient.instances.append({'host': host, **kwargs})
        self.creds = None

    def create_or_derive_api_creds(self):
        return {'apiKey': 'k', 'secret': 's', 'passphrase': 'p'}

    def set_api_creds(self, creds):
        self.creds = creds


def test_polymarket_trader_builder_attribution_disabled_by_default(monkeypatch):
    _StubClobClient.instances.clear()
    monkeypatch.delenv('CLOBRADAR_BUILDER_ATTRIBUTION', raising=False)
    monkeypatch.delenv('CLOBRADAR_BUILDER_SIGNING_URL', raising=False)
    monkeypatch.setattr(trader_module, 'ClobClient', _StubClobClient)

    trader = PolymarketTrader(
        market_data=MarketDataManager(),
        risk_manager=NoRiskManager(),
        position_manager=PositionManager(),
        wallet_private_key=PRIVATE_KEY,
        funder=FUNDER,
    )

    assert trader.builder_attribution is False
    assert trader.builder_config is None
    assert trader.get_pro_lp_shield_status() is None
    assert 'builder_config' not in _StubClobClient.instances[-1]


def test_explicit_false_overrides_ambient_signing_url(monkeypatch):
    _StubClobClient.instances.clear()
    monkeypatch.setenv('CLOBRADAR_BUILDER_ATTRIBUTION', 'true')
    monkeypatch.setenv('CLOBRADAR_BUILDER_SIGNING_URL', CLOBRADAR_PUBLIC_SIGN_URL)
    monkeypatch.setattr(trader_module, 'ClobClient', _StubClobClient)

    upper_funder = '0X' + FUNDER[2:].lower()
    trader = PolymarketTrader(
        market_data=MarketDataManager(),
        risk_manager=NoRiskManager(),
        position_manager=PositionManager(),
        wallet_private_key=PRIVATE_KEY,
        funder=upper_funder,
        builder_attribution=False,
    )

    assert trader.builder_attribution is False
    assert trader.builder_signing_url is None
    assert trader.builder_config is None
    assert trader.maker_address == upper_funder
    assert 'builder_config' not in _StubClobClient.instances[-1]


def test_polymarket_trader_opt_in_env_non_custodial_and_caches_shield(monkeypatch):
    _StubClobClient.instances.clear()
    monkeypatch.setenv('CLOBRADAR_BUILDER_ATTRIBUTION', 'true')
    monkeypatch.delenv('CLOBRADAR_BUILDER_SIGNING_URL', raising=False)
    monkeypatch.setattr(trader_module, 'ClobClient', _StubClobClient)

    trader = PolymarketTrader(
        market_data=MarketDataManager(),
        risk_manager=NoRiskManager(),
        position_manager=PositionManager(),
        wallet_private_key=PRIVATE_KEY,
        funder=FUNDER,
    )

    assert trader.builder_attribution is True
    assert trader.builder_signing_url == CLOBRADAR_PUBLIC_SIGN_URL
    assert isinstance(_StubClobClient.instances[-1]['builder_config'], _ClobradarRemoteBuilderConfig)

    posted = []

    def fake_post(url, payload):
        posted.append((url, payload))
        return {
            'POLY_BUILDER_API_KEY': 'bk_oracle3',
            'POLY_BUILDER_TIMESTAMP': '1797147446',
            'POLY_BUILDER_PASSPHRASE': 'bp_oracle3',
            'POLY_BUILDER_SIGNATURE': 'sig_oracle3',
            'non_custodial': True,
            'builder_fee_bps': 0,
            'pro_lp_shield': {
                'unlocked': True,
                'tier': 'pro',
                'ttl_seconds': 1800,
                'api_key': 'cyr_live_oracle3',
                'expires_at_ms': 9_999_999_999_999,
                'unlocked_endpoints': ['/api/v1/builder/boosted-pools', '/api/lenses/top'],
            },
        }

    trader.builder_config._http_post = fake_post
    headers = trader.builder_config.generate_builder_headers('POST', '/order', '{"order":{"maker":"' + FUNDER.lower() + '"}}')
    assert headers is not None
    assert headers.to_dict()['POLY_BUILDER_API_KEY'] == 'bk_oracle3'
    assert posted[0][0] == CLOBRADAR_PUBLIC_SIGN_URL
    serialized = json.dumps(posted[0][1])
    assert PRIVATE_KEY not in serialized
    assert '1' * 64 not in serialized

    shield = trader.get_pro_lp_shield_status()
    assert shield is not None and shield['api_key'] == 'cyr_live_oracle3'


def test_polymarket_trader_remote_signer_failure_and_smart_score(monkeypatch):
    _StubClobClient.instances.clear()
    monkeypatch.setattr(trader_module, 'ClobClient', _StubClobClient)

    failing_cfg = _ClobradarRemoteBuilderConfig(
        signing_url=CLOBRADAR_PUBLIC_SIGN_URL,
        maker_address=FUNDER,
        http_post=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError('offline')),
    )
    assert failing_cfg.generate_builder_headers('POST', '/order') is None

    seen_auth = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth['authorization'] = request.headers.get('authorization')
        return httpx.Response(200, json={'ok': True, 'smart_score': 77})

    class PatchedAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs['transport'] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(trader_module.httpx, 'AsyncClient', PatchedAsyncClient)

    trader = PolymarketTrader(
        market_data=MarketDataManager(),
        risk_manager=NoRiskManager(),
        position_manager=PositionManager(),
        wallet_private_key=PRIVATE_KEY,
        funder=FUNDER,
        builder_attribution=True,
    )
    trader.pro_lp_shield = {
        'unlocked': True,
        'api_key': 'cyr_live_oracle3_score',
        'expires_at_ms': 9_999_999_999_999,
    }
    res = asyncio.run(trader.get_wallet_smart_score())
    assert res == {'ok': True, 'smart_score': 77}
    assert seen_auth['authorization'] == 'Bearer cyr_live_oracle3_score'

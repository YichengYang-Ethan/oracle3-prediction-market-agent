"""Tests for EdgeWeightedAllocator budget, reserve, and cap invariants."""

from __future__ import annotations

from decimal import Decimal

import pytest

from oracle3.trading.allocator import EdgeWeightedAllocator, StrategyPerformance


class TestEdgeWeightedAllocatorBounds:
    def test_equal_never_exceeds_allocatable_when_min_budgets_overflow(self):
        alloc = EdgeWeightedAllocator(
            total_capital=Decimal('50'),
            reserve_fraction=0.10,
            min_budget=Decimal('10'),
        )
        strategies = [StrategyPerformance(f's{i}') for i in range(6)]

        result = alloc.allocate(strategies)

        assert result.method == 'equal'
        assert result.total_allocated == Decimal('45')
        assert result.reserve == Decimal('5')
        assert all(v == Decimal('7.5') for v in result.allocations.values())

    def test_equal_min_never_exceeds_allocatable_or_produces_negative_reserve(self):
        alloc = EdgeWeightedAllocator(
            total_capital=Decimal('15'),
            reserve_fraction=0.10,
            min_budget=Decimal('10'),
        )
        strategies = [
            StrategyPerformance(f's{i}', cumulative_pnl=-10, n_trades=5)
            for i in range(3)
        ]

        result = alloc.allocate(strategies)

        assert result.method == 'equal_min'
        assert result.total_allocated <= Decimal('13.5')
        assert result.reserve >= Decimal('1.5')
        assert all(v == Decimal('4.5') for v in result.allocations.values())

    def test_performance_never_exceeds_allocatable_when_min_budgets_overflow(self):
        alloc = EdgeWeightedAllocator(
            total_capital=Decimal('50'),
            reserve_fraction=0.10,
            max_strategy_fraction=0.40,
            min_budget=Decimal('10'),
        )
        strategies = [
            StrategyPerformance(f's{i}', cumulative_pnl=20 - i, n_trades=10)
            for i in range(6)
        ]

        result = alloc.allocate(strategies)

        assert result.method == 'performance'
        assert result.total_allocated == Decimal('45')
        assert result.reserve == Decimal('5')
        assert all(
            Decimal('0') <= v <= Decimal('18') for v in result.allocations.values()
        )

    def test_performance_respects_reserve_when_top_score_plus_floors_overflow(self):
        alloc = EdgeWeightedAllocator(
            total_capital=Decimal('100'),
            reserve_fraction=0.10,
            max_strategy_fraction=0.40,
            min_budget=Decimal('10'),
        )
        strategies = [
            StrategyPerformance('top', cumulative_pnl=100, n_trades=20),
            *[StrategyPerformance(f'flat_{i}', n_trades=1) for i in range(7)],
        ]

        result = alloc.allocate(strategies)

        assert result.method == 'performance'
        assert result.total_allocated == Decimal('90')
        assert result.reserve == Decimal('10')
        assert result.allocations['top'] == Decimal('20')
        for i in range(7):
            assert result.allocations[f'flat_{i}'] == Decimal('10')

    @pytest.mark.parametrize(
        ('capital', 'reserve_frac'),
        [
            (Decimal('0'), 0.10),
            (Decimal('100'), 1.0),
        ],
    )
    def test_zero_allocatable_capital_allocates_nothing(
        self, capital: Decimal, reserve_frac: float
    ):
        alloc = EdgeWeightedAllocator(
            total_capital=capital,
            reserve_fraction=reserve_frac,
            min_budget=Decimal('10'),
        )
        strategies = [
            StrategyPerformance('s1', cumulative_pnl=50, n_trades=10),
            StrategyPerformance('s2', cumulative_pnl=10, n_trades=10),
        ]

        result = alloc.allocate(strategies)

        assert result.total_allocated == Decimal('0')
        assert result.reserve == capital
        assert all(v == Decimal('0') for v in result.allocations.values())

    def test_equal_rounding_never_exceeds_allocatable(self):
        alloc = EdgeWeightedAllocator(
            total_capital=Decimal('100'),
            reserve_fraction=0.10,
            min_budget=Decimal('1'),
        )
        strategies = [StrategyPerformance(f's{i}') for i in range(7)]

        result = alloc.allocate(strategies)

        assert result.total_allocated == Decimal('90')
        assert result.reserve == Decimal('10')

    def test_normal_allocations_preserve_ordering_and_reserve(self):
        alloc = EdgeWeightedAllocator(
            total_capital=Decimal('1000'),
            reserve_fraction=0.10,
            max_strategy_fraction=0.40,
            min_budget=Decimal('10'),
        )
        strategies = [
            StrategyPerformance(
                'premium',
                cumulative_pnl=20,
                max_drawdown=-10,
                n_trades=20,
                is_premium_alpha=True,
            ),
            StrategyPerformance(
                'other',
                cumulative_pnl=20,
                max_drawdown=-10,
                n_trades=20,
                is_premium_alpha=False,
            ),
            StrategyPerformance(
                'baseline',
                cumulative_pnl=20,
                max_drawdown=-10,
                n_trades=20,
                is_premium_alpha=False,
            ),
            StrategyPerformance('flat', n_trades=0),
        ]

        result = alloc.allocate(strategies)

        assert result.method == 'performance'
        assert result.allocations['premium'] > result.allocations['other']
        assert result.allocations['other'] == result.allocations['baseline']
        assert result.allocations['baseline'] > result.allocations['flat']
        assert result.allocations['flat'] == Decimal('10')
        assert result.total_allocated <= Decimal('900')
        assert result.reserve >= Decimal('100')

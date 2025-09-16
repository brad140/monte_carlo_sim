"""
Monte Carlo Option Pricing Package
=================================

A comprehensive Python package for Monte Carlo simulation of exotic options
with advanced variance reduction techniques.
"""

from .monte_carlo_engine import (
    MonteCarloEngine,
    MarketData,
    OptionParams,
    BasketOptionPricer,
    BarrierOptionPricer,
    create_sample_market_data
)

from .visualization import MonteCarloVisualizer
from .analysis import MonteCarloAnalyzer

__version__ = "1.0.0"
__author__ = "Monte Carlo Options Team"

__all__ = [
    "MonteCarloEngine",
    "MarketData", 
    "OptionParams",
    "BasketOptionPricer",
    "BarrierOptionPricer",
    "create_sample_market_data",
    "MonteCarloVisualizer",
    "MonteCarloAnalyzer"
]

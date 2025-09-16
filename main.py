#!/usr/bin/env python3
"""
Main execution script for Monte Carlo Option Pricing Analysis
============================================================

This script demonstrates the full capabilities of the Monte Carlo engine
including variance reduction techniques, bias estimation, and scaling analysis.
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from monte_carlo_engine import (
    MonteCarloEngine, MarketData, OptionParams, 
    BasketOptionPricer, BarrierOptionPricer, create_sample_market_data
)
from analysis import MonteCarloAnalyzer


def main():
    """Main function to run comprehensive Monte Carlo analysis"""
    print("=" * 80)
    print("Monte Carlo Pricing and Variance Reduction for Exotic Options")
    print("=" * 80)
    print()
    
    # Create market data
    print("Creating market data...")
    market_data = create_sample_market_data()
    print(f"✓ Market data created with {len(market_data.spot_prices)} assets")
    print(f"  Spot prices: {market_data.spot_prices}")
    print(f"  Risk-free rate: {market_data.risk_free_rate:.1%}")
    print(f"  Time to maturity: {market_data.time_to_maturity:.1f} years")
    print()
    
    # Create analyzer
    analyzer = MonteCarloAnalyzer(market_data)
    
    # Define option parameters
    print("Setting up option parameters...")
    basket_params = OptionParams(
        strike_price=90.0,
        option_type='call',
        weights=np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    )
    
    barrier_params = OptionParams(
        strike_price=100.0,
        option_type='call',
        barrier_level=120.0,
        barrier_type='up_and_out'
    )
    print("✓ Option parameters configured")
    print()
    
    # Run analysis for basket option
    print("ANALYZING BASKET OPTION")
    print("=" * 50)
    try:
        analyzer.generate_comprehensive_report(basket_params, "basket", 100000)
        print("✓ Basket option analysis completed")
    except Exception as e:
        print(f"✗ Error in basket option analysis: {e}")
    print()
    
    # Run analysis for barrier option
    print("ANALYZING BARRIER OPTION")
    print("=" * 50)
    try:
        analyzer.generate_comprehensive_report(barrier_params, "barrier", 100000)
        print("✓ Barrier option analysis completed")
    except Exception as e:
        print(f"✗ Error in barrier option analysis: {e}")
    print()
    
    # Quick demonstration
    print("QUICK DEMONSTRATION")
    print("=" * 50)
    try:
        # Quick pricing demonstration
        engine = MonteCarloEngine(market_data)
        basket_pricer = BasketOptionPricer(basket_params)
        
        print("Running quick pricing demonstration...")
        
        # Basic Monte Carlo
        basic_result = engine.price_option(basket_pricer, 10000)
        print(f"Basic MC (10K paths):     ${basic_result['price']:.4f} ± ${basic_result['standard_error']:.4f}")
        
        # Antithetic sampling
        antithetic_result = engine.price_option(basket_pricer, 10000, use_antithetic=True)
        print(f"Antithetic (10K paths):   ${antithetic_result['price']:.4f} ± ${antithetic_result['standard_error']:.4f}")
        
        # Control variates
        control_result = engine.price_option(basket_pricer, 10000, use_control_variate=True)
        print(f"Control Variate (10K):    ${control_result['price']:.4f} ± ${control_result['standard_error']:.4f}")
        
        # Combined techniques
        combined_result = engine.price_option(
            basket_pricer, 10000, use_antithetic=True, use_control_variate=True
        )
        print(f"Combined (10K paths):     ${combined_result['price']:.4f} ± ${combined_result['standard_error']:.4f}")
        
        # Calculate variance reductions
        basic_se = basic_result['standard_error']
        antithetic_reduction = (basic_se / antithetic_result['standard_error'])**2
        control_reduction = (basic_se / control_result['standard_error'])**2
        combined_reduction = (basic_se / combined_result['standard_error'])**2
        
        print()
        print("Variance Reductions:")
        print(f"  Antithetic:      {antithetic_reduction:.1f}x")
        print(f"  Control Variate: {control_reduction:.1f}x")
        print(f"  Combined:        {combined_reduction:.1f}x")
        
        print("✓ Quick demonstration completed")
        
    except Exception as e:
        print(f"✗ Error in quick demonstration: {e}")
    
    print()
    print("=" * 80)
    print("Analysis complete! Check the 'results/' directory for detailed outputs.")
    print("For interactive analysis, run: jupyter notebook notebooks/monte_carlo_analysis.ipynb")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""
Unit tests for Monte Carlo Option Pricing Engine
===============================================
"""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from monte_carlo_engine import (
    MonteCarloEngine, MarketData, OptionParams, 
    BasketOptionPricer, BarrierOptionPricer, create_sample_market_data
)


class TestMonteCarloEngine(unittest.TestCase):
    """Test cases for Monte Carlo engine"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.market_data = create_sample_market_data()
        self.engine = MonteCarloEngine(self.market_data, n_steps=100)
        
        self.basket_params = OptionParams(
            strike_price=90.0,
            option_type='call',
            weights=np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        )
        
        self.barrier_params = OptionParams(
            strike_price=100.0,
            option_type='call',
            barrier_level=120.0,
            barrier_type='up_and_out'
        )
    
    def test_market_data_creation(self):
        """Test market data creation"""
        self.assertEqual(len(self.market_data.spot_prices), 5)
        self.assertEqual(len(self.market_data.volatilities), 5)
        self.assertEqual(len(self.market_data.dividend_yields), 5)
        self.assertEqual(self.market_data.correlation_matrix.shape, (5, 5))
        self.assertGreater(self.market_data.risk_free_rate, 0)
        self.assertGreater(self.market_data.time_to_maturity, 0)
    
    def test_basket_option_pricer(self):
        """Test basket option pricer"""
        pricer = BasketOptionPricer(self.basket_params)
        
        # Test with sample paths
        spot_paths = self.engine.generate_paths(1000)
        payoffs = pricer.payoff(spot_paths)
        
        self.assertEqual(len(payoffs), 1000)
        self.assertTrue(np.all(payoffs >= 0))  # Payoffs should be non-negative
        self.assertIsInstance(payoffs, np.ndarray)
    
    def test_barrier_option_pricer(self):
        """Test barrier option pricer"""
        pricer = BarrierOptionPricer(self.barrier_params)
        
        # Test with sample paths
        spot_paths = self.engine.generate_paths(1000)
        payoffs = pricer.payoff(spot_paths)
        
        self.assertEqual(len(payoffs), 1000)
        self.assertTrue(np.all(payoffs >= 0))  # Payoffs should be non-negative
        self.assertIsInstance(payoffs, np.ndarray)
    
    def test_path_generation(self):
        """Test path generation"""
        n_paths = 1000
        spot_paths = self.engine.generate_paths(n_paths)
        
        self.assertEqual(spot_paths.shape, (n_paths, 5, 101))  # 5 assets, 101 time steps
        self.assertTrue(np.all(spot_paths > 0))  # All prices should be positive
        self.assertTrue(np.allclose(spot_paths[:, :, 0], self.market_data.spot_prices))
    
    def test_antithetic_path_generation(self):
        """Test antithetic path generation"""
        n_paths = 1000
        spot_paths = self.engine.generate_paths(n_paths, use_antithetic=True)
        
        self.assertEqual(spot_paths.shape, (n_paths, 5, 101))
        self.assertTrue(np.all(spot_paths > 0))
    
    def test_basic_pricing(self):
        """Test basic option pricing"""
        pricer = BasketOptionPricer(self.basket_params)
        result = self.engine.price_option(pricer, 10000)
        
        self.assertIn('price', result)
        self.assertIn('standard_error', result)
        self.assertIn('computation_time', result)
        self.assertGreater(result['price'], 0)
        self.assertGreater(result['standard_error'], 0)
        self.assertGreater(result['computation_time'], 0)
    
    def test_antithetic_pricing(self):
        """Test antithetic pricing"""
        pricer = BasketOptionPricer(self.basket_params)
        result = self.engine.price_option(pricer, 10000, use_antithetic=True)
        
        self.assertIn('price', result)
        self.assertIn('standard_error', result)
        self.assertIn('use_antithetic', result)
        self.assertTrue(result['use_antithetic'])
        self.assertGreater(result['price'], 0)
    
    def test_control_variate_pricing(self):
        """Test control variate pricing"""
        pricer = BasketOptionPricer(self.basket_params)
        result = self.engine.price_option(pricer, 10000, use_control_variate=True)
        
        self.assertIn('price', result)
        self.assertIn('standard_error', result)
        self.assertIn('use_control_variate', result)
        self.assertTrue(result['use_control_variate'])
        self.assertGreater(result['price'], 0)
    
    def test_combined_pricing(self):
        """Test combined variance reduction techniques"""
        pricer = BasketOptionPricer(self.basket_params)
        result = self.engine.price_option(
            pricer, 10000, use_antithetic=True, use_control_variate=True
        )
        
        self.assertIn('price', result)
        self.assertIn('standard_error', result)
        self.assertTrue(result['use_antithetic'])
        self.assertTrue(result['use_control_variate'])
        self.assertGreater(result['price'], 0)
    
    def test_bias_estimation(self):
        """Test bias estimation"""
        pricer = BasketOptionPricer(self.basket_params)
        result = self.engine.bias_estimation(pricer, n_paths=10000, n_batches=10)
        
        self.assertIn('mean_price', result)
        self.assertIn('estimated_bias', result)
        self.assertIn('std_error', result)
        self.assertIn('n_batches', result)
        self.assertGreater(result['mean_price'], 0)
        self.assertEqual(result['n_batches'], 10)
    
    def test_scaling_analysis(self):
        """Test scaling analysis"""
        from analysis import MonteCarloAnalyzer
        
        analyzer = MonteCarloAnalyzer(self.market_data)
        results = analyzer.run_scaling_analysis(
            self.basket_params, "basket", [1000, 10000]
        )
        
        self.assertIsInstance(results, type(results))  # Should be DataFrame
        self.assertGreater(len(results), 0)
        self.assertIn('method', results.columns)
        self.assertIn('n_paths', results.columns)
        self.assertIn('price', results.columns)
        self.assertIn('standard_error', results.columns)


class TestOptionPricers(unittest.TestCase):
    """Test cases for option pricers"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.market_data = create_sample_market_data()
        self.engine = MonteCarloEngine(self.market_data, n_steps=50)
    
    def test_basket_option_call(self):
        """Test basket call option"""
        params = OptionParams(
            strike_price=90.0,
            option_type='call',
            weights=np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        )
        pricer = BasketOptionPricer(params)
        
        # Test with in-the-money scenario
        spot_paths = np.ones((100, 5, 51)) * 100  # All assets at 100
        payoffs = pricer.payoff(spot_paths)
        expected_payoff = max(100 - 90, 0)  # Should be 10
        self.assertTrue(np.allclose(payoffs, expected_payoff))
    
    def test_basket_option_put(self):
        """Test basket put option"""
        params = OptionParams(
            strike_price=110.0,
            option_type='put',
            weights=np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        )
        pricer = BasketOptionPricer(params)
        
        # Test with in-the-money scenario
        spot_paths = np.ones((100, 5, 51)) * 100  # All assets at 100
        payoffs = pricer.payoff(spot_paths)
        expected_payoff = max(110 - 100, 0)  # Should be 10
        self.assertTrue(np.allclose(payoffs, expected_payoff))
    
    def test_barrier_option_no_hit(self):
        """Test barrier option when barrier is not hit"""
        params = OptionParams(
            strike_price=90.0,
            option_type='call',
            barrier_level=150.0,
            barrier_type='up_and_out'
        )
        pricer = BarrierOptionPricer(params)
        
        # Test with paths that don't hit barrier
        spot_paths = np.ones((100, 5, 51)) * 100  # All assets at 100
        payoffs = pricer.payoff(spot_paths)
        expected_payoff = max(100 - 90, 0)  # Should be 10
        self.assertTrue(np.allclose(payoffs, expected_payoff))
    
    def test_barrier_option_hit(self):
        """Test barrier option when barrier is hit"""
        params = OptionParams(
            strike_price=90.0,
            option_type='call',
            barrier_level=120.0,
            barrier_type='up_and_out'
        )
        pricer = BarrierOptionPricer(params)
        
        # Test with paths that hit barrier
        spot_paths = np.ones((100, 5, 51)) * 100
        spot_paths[:, 0, 25] = 130  # Hit barrier at time step 25
        payoffs = pricer.payoff(spot_paths)
        expected_payoff = 0  # Should be 0 due to barrier hit
        self.assertTrue(np.allclose(payoffs, expected_payoff))


if __name__ == '__main__':
    # Create results directory if it doesn't exist
    import os
    os.makedirs('results', exist_ok=True)
    
    # Run tests
    unittest.main(verbosity=2)

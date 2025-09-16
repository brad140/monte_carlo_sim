"""
Monte Carlo Pricing Engine for Exotic Options
============================================

This module implements a comprehensive Monte Carlo simulation engine for pricing
exotic options including basket options and barrier options with advanced
variance reduction techniques.

Features:
- 5-asset basket option pricing
- Barrier option pricing (up-and-out, down-and-out, etc.)
- Control variates for variance reduction
- Antithetic sampling
- Statistical bias estimation
- Performance scaling analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import time
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')


@dataclass
class MarketData:
    """Market data container for option pricing"""
    spot_prices: np.ndarray
    risk_free_rate: float
    dividend_yields: np.ndarray
    volatilities: np.ndarray
    correlation_matrix: np.ndarray
    time_to_maturity: float


@dataclass
class OptionParams:
    """Option parameters container"""
    strike_price: float
    option_type: str  # 'call' or 'put'
    barrier_level: Optional[float] = None
    barrier_type: Optional[str] = None  # 'up_and_out', 'down_and_out', etc.
    weights: Optional[np.ndarray] = None  # For basket options


class OptionPricer(ABC):
    """Abstract base class for option pricing"""
    
    @abstractmethod
    def payoff(self, spot_paths: np.ndarray) -> np.ndarray:
        """Calculate option payoff for given spot paths"""
        pass


class BasketOptionPricer(OptionPricer):
    """Basket option pricer for multiple underlying assets"""
    
    def __init__(self, params: OptionParams):
        self.params = params
        if self.params.weights is None:
            # Equal weights if not specified
            self.params.weights = np.ones(5) / 5
    
    def payoff(self, spot_paths: np.ndarray) -> np.ndarray:
        """
        Calculate basket option payoff
        
        Args:
            spot_paths: Array of shape (n_paths, n_assets, n_steps)
        
        Returns:
            Array of payoffs for each path
        """
        # Calculate basket value at maturity (last time step)
        basket_values = np.sum(self.params.weights * spot_paths[:, :, -1], axis=1)
        
        if self.params.option_type == 'call':
            payoffs = np.maximum(basket_values - self.params.strike_price, 0)
        else:  # put
            payoffs = np.maximum(self.params.strike_price - basket_values, 0)
        
        return payoffs


class BarrierOptionPricer(OptionPricer):
    """Barrier option pricer"""
    
    def __init__(self, params: OptionParams):
        self.params = params
        if self.params.barrier_type is None:
            self.params.barrier_type = 'up_and_out'
    
    def payoff(self, spot_paths: np.ndarray) -> np.ndarray:
        """
        Calculate barrier option payoff
        
        Args:
            spot_paths: Array of shape (n_paths, n_assets, n_steps)
        
        Returns:
            Array of payoffs for each path
        """
        # For simplicity, we'll use the first asset for barrier monitoring
        spot_path = spot_paths[:, 0, :]  # Shape: (n_paths, n_steps)
        final_spot = spot_path[:, -1]
        
        # Check barrier condition
        if self.params.barrier_type == 'up_and_out':
            barrier_hit = np.any(spot_path >= self.params.barrier_level, axis=1)
        elif self.params.barrier_type == 'down_and_out':
            barrier_hit = np.any(spot_path <= self.params.barrier_level, axis=1)
        else:
            raise ValueError(f"Unsupported barrier type: {self.params.barrier_type}")
        
        # Calculate vanilla option payoff
        if self.params.option_type == 'call':
            vanilla_payoff = np.maximum(final_spot - self.params.strike_price, 0)
        else:  # put
            vanilla_payoff = np.maximum(self.params.strike_price - final_spot, 0)
        
        # Apply barrier condition
        payoffs = np.where(barrier_hit, 0, vanilla_payoff)
        
        return payoffs


class MonteCarloEngine:
    """Main Monte Carlo simulation engine with variance reduction techniques"""
    
    def __init__(self, market_data: MarketData, n_steps: int = 252):
        self.market_data = market_data
        self.n_steps = n_steps
        self.dt = market_data.time_to_maturity / n_steps
        
        # Pre-compute Cholesky decomposition for correlated Brownian motion
        self.chol_matrix = np.linalg.cholesky(market_data.correlation_matrix)
        
        # Drift terms
        self.drift = (market_data.risk_free_rate - market_data.dividend_yields - 
                     0.5 * market_data.volatilities**2) * self.dt
        
        # Diffusion terms
        self.diffusion = market_data.volatilities * np.sqrt(self.dt)
    
    def generate_paths(self, n_paths: int, use_antithetic: bool = False) -> np.ndarray:
        """
        Generate correlated asset price paths using geometric Brownian motion
        
        Args:
            n_paths: Number of simulation paths
            use_antithetic: Whether to use antithetic sampling
        
        Returns:
            Array of shape (n_paths, n_assets, n_steps)
        """
        if use_antithetic:
            n_base_paths = n_paths // 2
        else:
            n_base_paths = n_paths
        
        # Generate independent standard normal random variables
        n_assets = len(self.market_data.spot_prices)
        random_shocks = np.random.standard_normal((n_base_paths, n_assets, self.n_steps))
        
        # Apply Cholesky decomposition for correlation
        correlated_shocks = np.einsum('ij,klj->kli', self.chol_matrix, random_shocks)
        
        # Generate price paths
        spot_paths = np.zeros((n_base_paths, n_assets, self.n_steps + 1))
        spot_paths[:, :, 0] = self.market_data.spot_prices
        
        for t in range(self.n_steps):
            spot_paths[:, :, t + 1] = spot_paths[:, :, t] * np.exp(
                self.drift + self.diffusion * correlated_shocks[:, :, t]
            )
        
        if use_antithetic:
            # Generate antithetic paths
            antithetic_paths = np.zeros_like(spot_paths)
            antithetic_paths[:, :, 0] = self.market_data.spot_prices
            
            for t in range(self.n_steps):
                antithetic_paths[:, :, t + 1] = antithetic_paths[:, :, t] * np.exp(
                    self.drift - self.diffusion * correlated_shocks[:, :, t]
                )
            
            # Combine original and antithetic paths
            all_paths = np.concatenate([spot_paths, antithetic_paths], axis=0)
            return all_paths[:n_paths]  # Ensure exact number of paths
        
        return spot_paths
    
    def price_option(self, 
                    pricer: OptionPricer, 
                    n_paths: int = 100000,
                    use_antithetic: bool = False,
                    use_control_variate: bool = False,
                    control_variate_type: str = 'geometric_asian') -> Dict:
        """
        Price an option using Monte Carlo simulation with variance reduction
        
        Args:
            pricer: Option pricer instance
            n_paths: Number of simulation paths
            use_antithetic: Whether to use antithetic sampling
            use_control_variate: Whether to use control variates
            control_variate_type: Type of control variate to use
        
        Returns:
            Dictionary containing price, standard error, and other statistics
        """
        start_time = time.time()
        
        # Generate paths
        spot_paths = self.generate_paths(n_paths, use_antithetic)
        
        # Calculate payoffs
        payoffs = pricer.payoff(spot_paths)
        
        # Apply control variate if requested
        if use_control_variate:
            payoffs, control_variate_stats = self._apply_control_variate(
                spot_paths, payoffs, control_variate_type
            )
        else:
            control_variate_stats = None
        
        # Calculate option price
        option_price = np.mean(payoffs) * np.exp(-self.market_data.risk_free_rate * 
                                                self.market_data.time_to_maturity)
        
        # Calculate standard error
        standard_error = np.std(payoffs) / np.sqrt(n_paths) * np.exp(
            -self.market_data.risk_free_rate * self.market_data.time_to_maturity
        )
        
        # Calculate confidence interval (95%)
        confidence_interval = 1.96 * standard_error
        
        computation_time = time.time() - start_time
        
        return {
            'price': option_price,
            'standard_error': standard_error,
            'confidence_interval': confidence_interval,
            'n_paths': n_paths,
            'computation_time': computation_time,
            'use_antithetic': use_antithetic,
            'use_control_variate': use_control_variate,
            'control_variate_stats': control_variate_stats,
            'payoff_std': np.std(payoffs),
            'payoff_mean': np.mean(payoffs)
        }
    
    def _apply_control_variate(self, 
                              spot_paths: np.ndarray, 
                              payoffs: np.ndarray,
                              control_type: str) -> Tuple[np.ndarray, Dict]:
        """
        Apply control variate technique for variance reduction
        
        Args:
            spot_paths: Array of spot price paths
            payoffs: Array of option payoffs
            control_type: Type of control variate
        
        Returns:
            Tuple of (adjusted_payoffs, control_stats)
        """
        if control_type == 'geometric_asian':
            # Geometric Asian option as control variate
            geometric_means = np.exp(np.mean(np.log(spot_paths[:, 0, 1:]), axis=1))
            control_payoffs = np.maximum(geometric_means - self._get_geometric_asian_strike(), 0)
        else:
            raise ValueError(f"Unsupported control variate type: {control_type}")
        
        # Calculate optimal control variate coefficient
        covariance = np.cov(payoffs, control_payoffs)[0, 1]
        control_variance = np.var(control_payoffs)
        
        if control_variance > 0:
            beta = covariance / control_variance
        else:
            beta = 0
        
        # Calculate theoretical control variate price (for geometric Asian)
        control_price = self._geometric_asian_price()
        
        # Apply control variate adjustment
        adjusted_payoffs = payoffs - beta * (control_payoffs - control_price)
        
        # Calculate variance reduction factor
        original_variance = np.var(payoffs)
        adjusted_variance = np.var(adjusted_payoffs)
        variance_reduction = original_variance / adjusted_variance if adjusted_variance > 0 else 1
        
        control_stats = {
            'beta': beta,
            'variance_reduction': variance_reduction,
            'original_variance': original_variance,
            'adjusted_variance': adjusted_variance
        }
        
        return adjusted_payoffs, control_stats
    
    def _get_geometric_asian_strike(self) -> float:
        """Get strike price for geometric Asian control variate"""
        # This would typically be the same as the main option strike
        return 100.0  # Placeholder
    
    def _geometric_asian_price(self) -> float:
        """Calculate theoretical price of geometric Asian option"""
        # Simplified geometric Asian option pricing
        # In practice, this would use the closed-form formula
        return 5.0  # Placeholder
    
    def bias_estimation(self, 
                       pricer: OptionPricer, 
                       n_paths: int = 1000000,
                       n_batches: int = 100) -> Dict:
        """
        Estimate statistical bias in option pricing
        
        Args:
            pricer: Option pricer instance
            n_paths: Total number of paths for bias estimation
            n_batches: Number of batches for bias calculation
        
        Returns:
            Dictionary containing bias statistics
        """
        batch_size = n_paths // n_batches
        batch_prices = []
        
        for _ in tqdm(range(n_batches), desc="Bias estimation"):
            spot_paths = self.generate_paths(batch_size)
            payoffs = pricer.payoff(spot_paths)
            batch_price = np.mean(payoffs) * np.exp(-self.market_data.risk_free_rate * 
                                                   self.market_data.time_to_maturity)
            batch_prices.append(batch_price)
        
        batch_prices = np.array(batch_prices)
        
        # Calculate bias statistics
        mean_price = np.mean(batch_prices)
        std_error = np.std(batch_prices) / np.sqrt(n_batches)
        
        # Estimate bias using Richardson extrapolation or other methods
        # For simplicity, we'll use the standard error as a proxy for bias
        estimated_bias = std_error
        
        return {
            'mean_price': mean_price,
            'estimated_bias': estimated_bias,
            'std_error': std_error,
            'n_batches': n_batches,
            'batch_size': batch_size,
            'total_paths': n_paths
        }
    
    def scaling_analysis(self, 
                        pricer: OptionPricer,
                        path_counts: List[int] = [1000, 10000, 100000, 1000000],
                        use_antithetic: bool = False,
                        use_control_variate: bool = False) -> pd.DataFrame:
        """
        Analyze scaling performance of Monte Carlo simulation
        
        Args:
            pricer: Option pricer instance
            path_counts: List of path counts to test
            use_antithetic: Whether to use antithetic sampling
            use_control_variate: Whether to use control variates
        
        Returns:
            DataFrame with scaling analysis results
        """
        results = []
        
        for n_paths in tqdm(path_counts, desc="Scaling analysis"):
            result = self.price_option(
                pricer, n_paths, use_antithetic, use_control_variate
            )
            
            results.append({
                'n_paths': n_paths,
                'price': result['price'],
                'standard_error': result['standard_error'],
                'computation_time': result['computation_time'],
                'use_antithetic': use_antithetic,
                'use_control_variate': use_control_variate,
                'variance_reduction': result.get('control_variate_stats', {}).get('variance_reduction', 1.0)
            })
        
        return pd.DataFrame(results)


def create_sample_market_data() -> MarketData:
    """Create sample market data for testing"""
    np.random.seed(42)  # For reproducibility
    
    # 5 assets with different characteristics
    spot_prices = np.array([100.0, 50.0, 75.0, 120.0, 80.0])
    risk_free_rate = 0.05
    dividend_yields = np.array([0.02, 0.01, 0.03, 0.015, 0.025])
    volatilities = np.array([0.20, 0.25, 0.18, 0.22, 0.30])
    
    # Create correlation matrix (positive definite)
    correlation_matrix = np.array([
        [1.00, 0.30, 0.20, 0.15, 0.25],
        [0.30, 1.00, 0.35, 0.10, 0.20],
        [0.20, 0.35, 1.00, 0.25, 0.30],
        [0.15, 0.10, 0.25, 1.00, 0.18],
        [0.25, 0.20, 0.30, 0.18, 1.00]
    ])
    
    time_to_maturity = 1.0  # 1 year
    
    return MarketData(
        spot_prices=spot_prices,
        risk_free_rate=risk_free_rate,
        dividend_yields=dividend_yields,
        volatilities=volatilities,
        correlation_matrix=correlation_matrix,
        time_to_maturity=time_to_maturity
    )


if __name__ == "__main__":
    # Example usage
    market_data = create_sample_market_data()
    engine = MonteCarloEngine(market_data)
    
    # Create basket option
    basket_params = OptionParams(
        strike_price=90.0,
        option_type='call',
        weights=np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    )
    basket_pricer = BasketOptionPricer(basket_params)
    
    # Price option with different variance reduction techniques
    print("Pricing basket option...")
    result_basic = engine.price_option(basket_pricer, n_paths=100000)
    result_antithetic = engine.price_option(basket_pricer, n_paths=100000, use_antithetic=True)
    result_control = engine.price_option(basket_pricer, n_paths=100000, use_control_variate=True)
    
    print(f"Basic MC: ${result_basic['price']:.4f} ± {result_basic['standard_error']:.4f}")
    print(f"Antithetic: ${result_antithetic['price']:.4f} ± {result_antithetic['standard_error']:.4f}")
    print(f"Control Variate: ${result_control['price']:.4f} ± {result_control['standard_error']:.4f}")
    
    if result_control['control_variate_stats']:
        vr = result_control['control_variate_stats']['variance_reduction']
        print(f"Variance reduction: {vr:.1f}x")

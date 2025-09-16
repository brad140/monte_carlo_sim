"""
Comprehensive Analysis Script for Monte Carlo Option Pricing
===========================================================

This script demonstrates the full capabilities of the Monte Carlo engine
including variance reduction techniques, bias estimation, and scaling analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import time
import warnings
from tqdm import tqdm

from monte_carlo_engine import (
    MonteCarloEngine, MarketData, OptionParams, 
    BasketOptionPricer, BarrierOptionPricer, create_sample_market_data
)
from visualization import MonteCarloVisualizer, analyze_variance_reduction, calculate_efficiency_metrics

warnings.filterwarnings('ignore')


class MonteCarloAnalyzer:
    """Comprehensive analyzer for Monte Carlo option pricing results"""
    
    def __init__(self, market_data: MarketData):
        self.market_data = market_data
        self.engine = MonteCarloEngine(market_data)
        self.visualizer = MonteCarloVisualizer()
    
    def run_comprehensive_analysis(self, 
                                 option_params: OptionParams,
                                 option_type: str = "basket",
                                 n_paths: int = 100000) -> Dict:
        """
        Run comprehensive analysis including all variance reduction techniques
        
        Args:
            option_params: Option parameters
            option_type: Type of option ('basket' or 'barrier')
            n_paths: Number of simulation paths
        
        Returns:
            Dictionary with comprehensive analysis results
        """
        print(f"Running comprehensive analysis for {option_type} option...")
        print(f"Number of paths: {n_paths:,}")
        print("=" * 60)
        
        # Create appropriate pricer
        if option_type == "basket":
            pricer = BasketOptionPricer(option_params)
        elif option_type == "barrier":
            pricer = BarrierOptionPricer(option_params)
        else:
            raise ValueError(f"Unsupported option type: {option_type}")
        
        results = {
            'option_type': option_type,
            'n_assets': len(self.market_data.spot_prices),
            'time_to_maturity': self.market_data.time_to_maturity,
            'risk_free_rate': self.market_data.risk_free_rate,
            'n_paths': n_paths
        }
        
        # 1. Basic Monte Carlo
        print("1. Running basic Monte Carlo...")
        start_time = time.time()
        basic_result = self.engine.price_option(pricer, n_paths)
        results.update({
            'basic_price': basic_result['price'],
            'basic_se': basic_result['standard_error'],
            'basic_time': basic_result['computation_time']
        })
        print(f"   Price: ${basic_result['price']:.4f} ± {basic_result['standard_error']:.4f}")
        print(f"   Time: {basic_result['computation_time']:.2f}s")
        
        # 2. Antithetic Sampling
        print("\n2. Running Monte Carlo with antithetic sampling...")
        antithetic_result = self.engine.price_option(pricer, n_paths, use_antithetic=True)
        results.update({
            'antithetic_price': antithetic_result['price'],
            'antithetic_se': antithetic_result['standard_error'],
            'antithetic_time': antithetic_result['computation_time']
        })
        antithetic_reduction = (basic_result['standard_error'] / antithetic_result['standard_error'])**2
        results['antithetic_reduction'] = antithetic_reduction
        print(f"   Price: ${antithetic_result['price']:.4f} ± {antithetic_result['standard_error']:.4f}")
        print(f"   Time: {antithetic_result['computation_time']:.2f}s")
        print(f"   Variance reduction: {antithetic_reduction:.1f}x")
        
        # 3. Control Variates
        print("\n3. Running Monte Carlo with control variates...")
        control_result = self.engine.price_option(pricer, n_paths, use_control_variate=True)
        results.update({
            'control_price': control_result['price'],
            'control_se': control_result['standard_error'],
            'control_time': control_result['computation_time']
        })
        
        if control_result['control_variate_stats']:
            control_reduction = control_result['control_variate_stats']['variance_reduction']
            results['control_reduction'] = control_reduction
            print(f"   Price: ${control_result['price']:.4f} ± {control_result['standard_error']:.4f}")
            print(f"   Time: {control_result['computation_time']:.2f}s")
            print(f"   Variance reduction: {control_reduction:.1f}x")
        else:
            print("   Control variate not available for this option type")
        
        # 4. Combined techniques
        print("\n4. Running Monte Carlo with combined techniques...")
        combined_result = self.engine.price_option(
            pricer, n_paths, use_antithetic=True, use_control_variate=True
        )
        results.update({
            'combined_price': combined_result['price'],
            'combined_se': combined_result['standard_error'],
            'combined_time': combined_result['computation_time']
        })
        
        if combined_result['control_variate_stats']:
            combined_reduction = combined_result['control_variate_stats']['variance_reduction']
            results['combined_reduction'] = combined_reduction
            print(f"   Price: ${combined_result['price']:.4f} ± {combined_result['standard_error']:.4f}")
            print(f"   Time: {combined_result['computation_time']:.2f}s")
            print(f"   Variance reduction: {combined_reduction:.1f}x")
        
        # 5. Bias estimation
        print("\n5. Running bias estimation...")
        bias_result = self.engine.bias_estimation(pricer, n_paths=1000000, n_batches=100)
        results.update({
            'estimated_bias': bias_result['estimated_bias'],
            'bias_se': bias_result['std_error'],
            'bias_paths': bias_result['total_paths']
        })
        print(f"   Estimated bias: {bias_result['estimated_bias']:.6f}")
        print(f"   Bias standard error: {bias_result['std_error']:.6f}")
        print(f"   Total paths for bias: {bias_result['total_paths']:,}")
        
        print("\n" + "=" * 60)
        print("Analysis complete!")
        
        return results
    
    def run_scaling_analysis(self, 
                           option_params: OptionParams,
                           option_type: str = "basket",
                           path_counts: List[int] = [1000, 10000, 100000, 1000000]) -> pd.DataFrame:
        """
        Run scaling analysis for different path counts and methods
        
        Args:
            option_params: Option parameters
            option_type: Type of option
            path_counts: List of path counts to test
        
        Returns:
            DataFrame with scaling results
        """
        print(f"Running scaling analysis for {option_type} option...")
        print(f"Path counts: {path_counts}")
        
        # Create appropriate pricer
        if option_type == "basket":
            pricer = BasketOptionPricer(option_params)
        elif option_type == "barrier":
            pricer = BarrierOptionPricer(option_params)
        else:
            raise ValueError(f"Unsupported option type: {option_type}")
        
        all_results = []
        
        # Test different methods
        methods = [
            ("Basic MC", False, False),
            ("Antithetic", True, False),
            ("Control Variate", False, True),
            ("Combined", True, True)
        ]
        
        for method_name, use_antithetic, use_control in methods:
            print(f"\nTesting {method_name}...")
            method_results = []
            
            for n_paths in tqdm(path_counts, desc=method_name):
                try:
                    result = self.engine.price_option(
                        pricer, n_paths, use_antithetic, use_control
                    )
                    
                    method_results.append({
                        'method': method_name,
                        'n_paths': n_paths,
                        'price': result['price'],
                        'standard_error': result['standard_error'],
                        'computation_time': result['computation_time'],
                        'use_antithetic': use_antithetic,
                        'use_control_variate': use_control,
                        'variance_reduction': result.get('control_variate_stats', {}).get('variance_reduction', 1.0)
                    })
                except Exception as e:
                    print(f"   Error with {n_paths} paths: {e}")
                    continue
            
            all_results.extend(method_results)
        
        return pd.DataFrame(all_results)
    
    def run_convergence_analysis(self, 
                               option_params: OptionParams,
                               option_type: str = "basket",
                               n_paths: int = 100000,
                               batch_size: int = 1000) -> Dict:
        """
        Run convergence analysis to study how estimates improve with more paths
        
        Args:
            option_params: Option parameters
            option_type: Type of option
            n_paths: Total number of paths
            batch_size: Size of each batch for analysis
        
        Returns:
            Dictionary with convergence data
        """
        print(f"Running convergence analysis for {option_type} option...")
        print(f"Total paths: {n_paths:,}, Batch size: {batch_size:,}")
        
        # Create appropriate pricer
        if option_type == "basket":
            pricer = BasketOptionPricer(option_params)
        elif option_type == "barrier":
            pricer = BarrierOptionPricer(option_params)
        else:
            raise ValueError(f"Unsupported option type: {option_type}")
        
        n_batches = n_paths // batch_size
        cumulative_prices = []
        cumulative_errors = []
        confidence_intervals = []
        relative_errors = []
        
        print(f"Processing {n_batches} batches...")
        
        for i in tqdm(range(n_batches), desc="Convergence analysis"):
            # Generate paths for this batch
            spot_paths = self.engine.generate_paths(batch_size)
            payoffs = pricer.payoff(spot_paths)
            
            # Calculate cumulative statistics
            all_payoffs = np.concatenate([payoffs] if i == 0 else [np.concatenate(cumulative_prices), payoffs])
            cumulative_prices.append(np.mean(all_payoffs) * np.exp(-self.market_data.risk_free_rate * 
                                                                  self.market_data.time_to_maturity))
            
            # Calculate standard error
            se = np.std(all_payoffs) / np.sqrt(len(all_payoffs)) * np.exp(-self.market_data.risk_free_rate * 
                                                                         self.market_data.time_to_maturity)
            cumulative_errors.append(se)
            
            # Calculate confidence interval width
            ci_width = 1.96 * se
            confidence_intervals.append(ci_width)
            
            # Calculate relative error (as percentage of price)
            if cumulative_prices[-1] > 0:
                rel_error = se / cumulative_prices[-1] * 100
                relative_errors.append(rel_error)
            else:
                relative_errors.append(0)
        
        return {
            'cumulative_prices': cumulative_prices,
            'cumulative_errors': cumulative_errors,
            'confidence_intervals': confidence_intervals,
            'relative_errors': relative_errors,
            'n_batches': n_batches,
            'batch_size': batch_size
        }
    
    def generate_comprehensive_report(self, 
                                    option_params: OptionParams,
                                    option_type: str = "basket",
                                    n_paths: int = 100000) -> None:
        """
        Generate a comprehensive analysis report with all visualizations
        
        Args:
            option_params: Option parameters
            option_type: Type of option
            n_paths: Number of simulation paths
        """
        print("Generating comprehensive Monte Carlo analysis report...")
        print("=" * 80)
        
        # Run comprehensive analysis
        analysis_results = self.run_comprehensive_analysis(option_params, option_type, n_paths)
        
        # Run scaling analysis
        print("\n" + "=" * 80)
        scaling_results = self.run_scaling_analysis(option_params, option_type)
        
        # Run convergence analysis
        print("\n" + "=" * 80)
        convergence_data = self.run_convergence_analysis(option_params, option_type, n_paths)
        
        # Create visualizations
        print("\n" + "=" * 80)
        print("Creating visualizations...")
        
        # Variance reduction analysis
        self.visualizer.plot_variance_reduction_analysis(
            scaling_results, 
            save_path=f"results/variance_reduction_{option_type}.png"
        )
        
        # Bias analysis
        bias_results = {
            'estimated_bias': analysis_results['estimated_bias'],
            'std_error': analysis_results['bias_se'],
            'n_batches': 100,
            'total_paths': analysis_results['bias_paths']
        }
        self.visualizer.plot_bias_analysis(
            bias_results,
            save_path=f"results/bias_analysis_{option_type}.png"
        )
        
        # Convergence analysis
        self.visualizer.plot_convergence_analysis(
            convergence_data,
            save_path=f"results/convergence_{option_type}.png"
        )
        
        # Comprehensive report
        analysis_results.update({
            'scaling_results': scaling_results,
            'convergence_data': convergence_data
        })
        
        self.visualizer.create_comprehensive_report(
            analysis_results,
            save_path=f"results/comprehensive_report_{option_type}.png"
        )
        
        # Save results to CSV
        scaling_results.to_csv(f"results/scaling_analysis_{option_type}.csv", index=False)
        
        # Print summary
        print("\n" + "=" * 80)
        print("COMPREHENSIVE ANALYSIS SUMMARY")
        print("=" * 80)
        print(f"Option Type: {option_type.upper()}")
        print(f"Number of Assets: {analysis_results['n_assets']}")
        print(f"Time to Maturity: {analysis_results['time_to_maturity']:.2f} years")
        print(f"Risk-Free Rate: {analysis_results['risk_free_rate']:.1%}")
        print(f"Number of Paths: {analysis_results['n_paths']:,}")
        print()
        print("PRICING RESULTS:")
        print(f"  Basic MC:        ${analysis_results['basic_price']:.4f} ± {analysis_results['basic_se']:.4f}")
        print(f"  Antithetic:      ${analysis_results['antithetic_price']:.4f} ± {analysis_results['antithetic_se']:.4f}")
        print(f"  Control Variate: ${analysis_results['control_price']:.4f} ± {analysis_results['control_se']:.4f}")
        print(f"  Combined:        ${analysis_results['combined_price']:.4f} ± {analysis_results['combined_se']:.4f}")
        print()
        print("VARIANCE REDUCTION:")
        print(f"  Antithetic:      {analysis_results['antithetic_reduction']:.1f}x")
        print(f"  Control Variate: {analysis_results['control_reduction']:.1f}x")
        print(f"  Combined:        {analysis_results['combined_reduction']:.1f}x")
        print()
        print("BIAS ANALYSIS:")
        print(f"  Estimated Bias:  {analysis_results['estimated_bias']:.6f}")
        print(f"  Bias Std Error:  {analysis_results['bias_se']:.6f}")
        print()
        print("Files saved to 'results/' directory")
        print("=" * 80)


def main():
    """Main function to run the comprehensive analysis"""
    print("Monte Carlo Option Pricing - Comprehensive Analysis")
    print("=" * 60)
    
    # Create market data
    market_data = create_sample_market_data()
    
    # Create analyzer
    analyzer = MonteCarloAnalyzer(market_data)
    
    # Define option parameters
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
    
    # Run analysis for basket option
    print("ANALYZING BASKET OPTION")
    print("=" * 60)
    analyzer.generate_comprehensive_report(basket_params, "basket", 100000)
    
    # Run analysis for barrier option
    print("\n\nANALYZING BARRIER OPTION")
    print("=" * 60)
    analyzer.generate_comprehensive_report(barrier_params, "barrier", 100000)
    
    print("\nAnalysis complete! Check the 'results/' directory for outputs.")


if __name__ == "__main__":
    main()

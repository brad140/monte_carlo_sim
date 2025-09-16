"""
Visualization and Analysis Module for Monte Carlo Option Pricing
==============================================================

This module provides comprehensive visualization and analysis tools for
Monte Carlo option pricing results, including variance reduction analysis,
scaling performance, and bias estimation visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Dict, List, Tuple, Optional
import warnings
from scipy import stats
from scipy.optimize import curve_fit

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class MonteCarloVisualizer:
    """Comprehensive visualization class for Monte Carlo results"""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    def plot_variance_reduction_analysis(self, 
                                       scaling_results: pd.DataFrame,
                                       save_path: Optional[str] = None) -> None:
        """
        Create comprehensive variance reduction analysis plots
        
        Args:
            scaling_results: DataFrame from scaling_analysis method
            save_path: Optional path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Monte Carlo Variance Reduction Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Standard Error vs Number of Paths (Log-Log Scale)
        ax1 = axes[0, 0]
        for method in scaling_results['method'].unique():
            method_data = scaling_results[scaling_results['method'] == method]
            ax1.loglog(method_data['n_paths'], method_data['standard_error'], 
                      'o-', label=method, linewidth=2, markersize=6)
        
        ax1.set_xlabel('Number of Paths (Log Scale)')
        ax1.set_ylabel('Standard Error (Log Scale)')
        ax1.set_title('Standard Error Decay (Log-Log Scale)')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Add theoretical 1/sqrt(N) line
        n_paths_theory = np.logspace(3, 6, 100)
        se_theory = 1 / np.sqrt(n_paths_theory)
        ax1.loglog(n_paths_theory, se_theory, 'k--', alpha=0.7, label='Theoretical 1/√N')
        
        # Plot 2: Variance Reduction Factor
        ax2 = axes[0, 1]
        if 'variance_reduction' in scaling_results.columns:
            for method in scaling_results['method'].unique():
                method_data = scaling_results[scaling_results['method'] == method]
                if 'variance_reduction' in method_data.columns:
                    ax2.semilogx(method_data['n_paths'], method_data['variance_reduction'], 
                               'o-', label=method, linewidth=2, markersize=6)
        
        ax2.set_xlabel('Number of Paths (Log Scale)')
        ax2.set_ylabel('Variance Reduction Factor')
        ax2.set_title('Variance Reduction Performance')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Plot 3: Computation Time vs Paths
        ax3 = axes[1, 0]
        for method in scaling_results['method'].unique():
            method_data = scaling_results[scaling_results['method'] == method]
            ax3.loglog(method_data['n_paths'], method_data['computation_time'], 
                      'o-', label=method, linewidth=2, markersize=6)
        
        ax3.set_xlabel('Number of Paths (Log Scale)')
        ax3.set_ylabel('Computation Time (seconds)')
        ax3.set_title('Computational Scaling')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Plot 4: Efficiency (1/SE² per second)
        ax4 = axes[1, 1]
        for method in scaling_results['method'].unique():
            method_data = scaling_results[scaling_results['method'] == method]
            efficiency = 1 / (method_data['standard_error']**2 * method_data['computation_time'])
            ax4.loglog(method_data['n_paths'], efficiency, 
                      'o-', label=method, linewidth=2, markersize=6)
        
        ax4.set_xlabel('Number of Paths (Log Scale)')
        ax4.set_ylabel('Efficiency (1/SE² per second)')
        ax4.set_title('Computational Efficiency')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_bias_analysis(self, 
                          bias_results: Dict,
                          save_path: Optional[str] = None) -> None:
        """
        Plot bias estimation results
        
        Args:
            bias_results: Dictionary from bias_estimation method
            save_path: Optional path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Statistical Bias Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Bias vs Number of Batches
        ax1 = axes[0]
        n_batches = bias_results['n_batches']
        estimated_bias = bias_results['estimated_bias']
        std_error = bias_results['std_error']
        
        ax1.errorbar(n_batches, estimated_bias, yerr=std_error, 
                    fmt='o-', capsize=5, capthick=2, linewidth=2, markersize=8)
        ax1.axhline(y=0, color='r', linestyle='--', alpha=0.7, label='Zero Bias')
        ax1.set_xlabel('Number of Batches')
        ax1.set_ylabel('Estimated Bias')
        ax1.set_title('Bias Estimation vs Batch Count')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Plot 2: Bias Distribution (if we have multiple bias estimates)
        ax2 = axes[1]
        if 'bias_distribution' in bias_results:
            ax2.hist(bias_results['bias_distribution'], bins=30, alpha=0.7, 
                    color='skyblue', edgecolor='black')
            ax2.axvline(x=0, color='r', linestyle='--', alpha=0.7, label='Zero Bias')
            ax2.set_xlabel('Bias Value')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Bias Distribution')
            ax2.grid(True, alpha=0.3)
            ax2.legend()
        else:
            # Show bias statistics as text
            ax2.text(0.1, 0.8, f"Mean Bias: {estimated_bias:.6f}", 
                    transform=ax2.transAxes, fontsize=12)
            ax2.text(0.1, 0.7, f"Std Error: {std_error:.6f}", 
                    transform=ax2.transAxes, fontsize=12)
            ax2.text(0.1, 0.6, f"Total Paths: {bias_results['total_paths']:,}", 
                    transform=ax2.transAxes, fontsize=12)
            ax2.text(0.1, 0.5, f"Batch Size: {bias_results['batch_size']:,}", 
                    transform=ax2.transAxes, fontsize=12)
            ax2.set_title('Bias Statistics')
            ax2.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_convergence_analysis(self, 
                                 convergence_data: Dict,
                                 save_path: Optional[str] = None) -> None:
        """
        Plot convergence analysis for Monte Carlo simulation
        
        Args:
            convergence_data: Dictionary containing convergence data
            save_path: Optional path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Monte Carlo Convergence Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Price convergence over time
        ax1 = axes[0, 0]
        if 'cumulative_prices' in convergence_data:
            cumulative_prices = convergence_data['cumulative_prices']
            n_paths = len(cumulative_prices)
            path_indices = np.arange(1, n_paths + 1)
            
            ax1.plot(path_indices, cumulative_prices, linewidth=2, alpha=0.8)
            ax1.axhline(y=cumulative_prices[-1], color='r', linestyle='--', 
                       alpha=0.7, label=f'Final Price: {cumulative_prices[-1]:.4f}')
            ax1.set_xlabel('Number of Paths')
            ax1.set_ylabel('Cumulative Average Price')
            ax1.set_title('Price Convergence')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
        
        # Plot 2: Standard error convergence
        ax2 = axes[0, 1]
        if 'cumulative_errors' in convergence_data:
            cumulative_errors = convergence_data['cumulative_errors']
            path_indices = np.arange(1, len(cumulative_errors) + 1)
            
            ax2.loglog(path_indices, cumulative_errors, linewidth=2, alpha=0.8)
            ax2.set_xlabel('Number of Paths (Log Scale)')
            ax2.set_ylabel('Standard Error (Log Scale)')
            ax2.set_title('Standard Error Convergence')
            ax2.grid(True, alpha=0.3)
        
        # Plot 3: Confidence interval width
        ax3 = axes[1, 0]
        if 'confidence_intervals' in convergence_data:
            ci_data = convergence_data['confidence_intervals']
            path_indices = np.arange(1, len(ci_data) + 1)
            
            ax3.plot(path_indices, ci_data, linewidth=2, alpha=0.8, color='green')
            ax3.set_xlabel('Number of Paths')
            ax3.set_ylabel('95% Confidence Interval Width')
            ax3.set_title('Confidence Interval Convergence')
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Relative error
        ax4 = axes[1, 1]
        if 'relative_errors' in convergence_data:
            rel_errors = convergence_data['relative_errors']
            path_indices = np.arange(1, len(rel_errors) + 1)
            
            ax4.loglog(path_indices, rel_errors, linewidth=2, alpha=0.8, color='purple')
            ax4.set_xlabel('Number of Paths (Log Scale)')
            ax4.set_ylabel('Relative Error (Log Scale)')
            ax4.set_title('Relative Error Convergence')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_payoff_distribution(self, 
                                payoffs: np.ndarray,
                                option_type: str = "Option",
                                save_path: Optional[str] = None) -> None:
        """
        Plot payoff distribution analysis
        
        Args:
            payoffs: Array of option payoffs
            option_type: Type of option for labeling
            save_path: Optional path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{option_type} Payoff Distribution Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Histogram of payoffs
        ax1 = axes[0, 0]
        ax1.hist(payoffs, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(x=np.mean(payoffs), color='r', linestyle='--', 
                   label=f'Mean: {np.mean(payoffs):.4f}')
        ax1.axvline(x=np.median(payoffs), color='g', linestyle='--', 
                   label=f'Median: {np.median(payoffs):.4f}')
        ax1.set_xlabel('Payoff Value')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Payoff Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Q-Q plot for normality
        ax2 = axes[0, 1]
        stats.probplot(payoffs, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot (Normality Test)')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Log-scale histogram (if there are non-zero payoffs)
        ax3 = axes[1, 0]
        non_zero_payoffs = payoffs[payoffs > 0]
        if len(non_zero_payoffs) > 0:
            ax3.hist(np.log(non_zero_payoffs), bins=30, alpha=0.7, 
                    color='lightcoral', edgecolor='black')
            ax3.set_xlabel('Log(Payoff Value)')
            ax3.set_ylabel('Frequency')
            ax3.set_title('Log-Scale Payoff Distribution (Non-Zero)')
        else:
            ax3.text(0.5, 0.5, 'No Non-Zero Payoffs', ha='center', va='center', 
                    transform=ax3.transAxes, fontsize=14)
            ax3.set_title('Log-Scale Payoff Distribution')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Cumulative distribution
        ax4 = axes[1, 1]
        sorted_payoffs = np.sort(payoffs)
        cumulative_prob = np.arange(1, len(sorted_payoffs) + 1) / len(sorted_payoffs)
        ax4.plot(sorted_payoffs, cumulative_prob, linewidth=2, alpha=0.8)
        ax4.set_xlabel('Payoff Value')
        ax4.set_ylabel('Cumulative Probability')
        ax4.set_title('Cumulative Distribution Function')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_comprehensive_report(self, 
                                  results: Dict,
                                  save_path: Optional[str] = None) -> None:
        """
        Create a comprehensive analysis report
        
        Args:
            results: Dictionary containing all analysis results
            save_path: Optional path to save the report
        """
        fig = plt.figure(figsize=(20, 24))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # Main title
        fig.suptitle('Monte Carlo Option Pricing - Comprehensive Analysis Report', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Summary statistics
        ax_summary = fig.add_subplot(gs[0, :])
        ax_summary.axis('off')
        
        summary_text = f"""
        MONTE CARLO OPTION PRICING ANALYSIS SUMMARY
        ===========================================
        
        Option Type: {results.get('option_type', 'N/A')}
        Number of Assets: {results.get('n_assets', 'N/A')}
        Time to Maturity: {results.get('time_to_maturity', 'N/A'):.2f} years
        Risk-Free Rate: {results.get('risk_free_rate', 'N/A'):.1%}
        
        PRICING RESULTS:
        - Basic Monte Carlo: ${results.get('basic_price', 0):.4f} ± {results.get('basic_se', 0):.4f}
        - With Antithetic: ${results.get('antithetic_price', 0):.4f} ± {results.get('antithetic_se', 0):.4f}
        - With Control Variate: ${results.get('control_price', 0):.4f} ± {results.get('control_se', 0):.4f}
        
        VARIANCE REDUCTION:
        - Antithetic Reduction: {results.get('antithetic_reduction', 1):.1f}x
        - Control Variate Reduction: {results.get('control_reduction', 1):.1f}x
        - Combined Reduction: {results.get('combined_reduction', 1):.1f}x
        
        BIAS ANALYSIS:
        - Estimated Bias: {results.get('estimated_bias', 0):.6f}
        - Bias Standard Error: {results.get('bias_se', 0):.6f}
        - Total Paths for Bias: {results.get('bias_paths', 0):,}
        """
        
        ax_summary.text(0.05, 0.95, summary_text, transform=ax_summary.transAxes, 
                       fontsize=12, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        
        # Add other plots as needed...
        # This would include the variance reduction plots, bias analysis, etc.
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def analyze_variance_reduction(scaling_results: pd.DataFrame) -> Dict:
    """
    Analyze variance reduction effectiveness
    
    Args:
        scaling_results: DataFrame from scaling_analysis method
    
    Returns:
        Dictionary with variance reduction analysis
    """
    analysis = {}
    
    for method in scaling_results['method'].unique():
        method_data = scaling_results[scaling_results['method'] == method]
        
        # Calculate variance reduction factors
        if 'variance_reduction' in method_data.columns:
            vr_factors = method_data['variance_reduction'].dropna()
            if len(vr_factors) > 0:
                analysis[method] = {
                    'mean_vr': vr_factors.mean(),
                    'max_vr': vr_factors.max(),
                    'min_vr': vr_factors.min(),
                    'std_vr': vr_factors.std()
                }
    
    return analysis


def calculate_efficiency_metrics(scaling_results: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate computational efficiency metrics
    
    Args:
        scaling_results: DataFrame from scaling_analysis method
    
    Returns:
        DataFrame with efficiency metrics
    """
    efficiency_data = []
    
    for _, row in scaling_results.iterrows():
        # Efficiency = 1 / (SE² × Time)
        efficiency = 1 / (row['standard_error']**2 * row['computation_time'])
        
        # Paths per second
        paths_per_second = row['n_paths'] / row['computation_time']
        
        efficiency_data.append({
            'method': row['method'],
            'n_paths': row['n_paths'],
            'efficiency': efficiency,
            'paths_per_second': paths_per_second,
            'se_per_second': row['standard_error'] / row['computation_time']
        })
    
    return pd.DataFrame(efficiency_data)


if __name__ == "__main__":
    # Example usage
    print("Monte Carlo Visualization Module")
    print("This module provides comprehensive visualization tools for Monte Carlo option pricing analysis.")

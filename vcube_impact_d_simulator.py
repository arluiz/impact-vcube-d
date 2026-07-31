import numpy as np
import random
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd
import os
import math
from datetime import datetime
import json
import warnings
from scipy import stats
warnings.filterwarnings('ignore')

# ============================================================================
# HELPER FUNCTIONS FOR CI95
# ============================================================================

def compute_ci95(data):
    """Compute 95% confidence interval for a list of values."""
    if len(data) < 2:
        return 0.0
    mean = np.mean(data)
    sem = stats.sem(data)  # Standard error of the mean
    ci = sem * stats.t.ppf(0.975, len(data) - 1)
    return ci

def compute_mean_ci95(data):
    """Return mean and 95% CI for a list of values."""
    if not data:
        return 0.0, 0.0
    mean = np.mean(data)
    ci = compute_ci95(data)
    return mean, ci

# ============================================================================
# CORE SIMULATOR CLASS (unchanged)
# ============================================================================

class ImpactVCubeD:
    """Impact-VCube-D Simulator """
    
    def __init__(self, n_processes, impact_distribution='zipf_shuffled', failure_rate=0.0, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            
        self.n = n_processes
        self.d = int(np.log2(n_processes))
        assert 2**self.d == n_processes, "n_processes must be a power of 2"
        
        self.impact_distribution = impact_distribution
        self.impacts = self._generate_impacts(impact_distribution)
        
        self.logical_to_process = list(range(n_processes))
        self.process_to_logical = list(range(n_processes))
        self.failed_processes = self._generate_failures(failure_rate)
        self.root = 0
        
        self.history = []
        self.swap_history = []
        self.level_history = []
        self.failure_rate = failure_rate
        
    def _generate_impacts(self, distribution):
        n = self.n
        if distribution == 'zipf_shuffled':
            ranks = np.arange(1, n + 1)
            impacts = 1.0 / (ranks ** 1.0)
            impacts = impacts / impacts.sum() * n
            shuffled = impacts.tolist()
            random.shuffle(shuffled)
            return shuffled
            
        elif distribution == 'random':
            impacts = np.random.uniform(0.1, 1.0, n)
            impacts = impacts / impacts.sum() * n
            return impacts.tolist()
            
        elif distribution == 'concentrated_shuffled':
            # Criar distribuição concentrada
            impacts = np.ones(n) * 0.1
            n_high = max(1, int(n * 0.1))
            high_impact = n * 0.6 / n_high
            
            # Escolher índices para alta prioridade
            high_indices = np.random.choice(n, n_high, replace=False)
            impacts[high_indices] = high_impact
            
            # Distribuir o restante
            remaining_impact = n - n_high * high_impact
            n_low = n - n_high
            if n_low > 0:
                low_indices = ~np.isin(np.arange(n), high_indices)
            
            # CONVERTER PARA LISTA E EMBARALHAR EXPLICITAMENTE
            result = impacts.tolist()
            random.shuffle(result)  # <-- ADICIONAR ESTA LINHA
            return result            
        else:
            raise ValueError(f"Unknown distribution: {distribution}")
    
    def _generate_failures(self, failure_rate):
        if failure_rate <= 0:
            return set()
       
        n_failures = max(1, math.ceil(self.n * failure_rate))
        n_failures = min(n_failures, self.n - 1)
    
        available = [p for p in range(self.n) if p != 0]
        failed = set(random.sample(available, min(n_failures, len(available))))
        if 0 in failed:
            failed.remove(0)
            if len(failed) < n_failures and len(available) > len(failed):
                remaining = [p for p in available if p not in failed]
                if remaining:
                    failed.add(random.choice(remaining))
        return failed
    
    def is_failed(self, process):
        return process in self.failed_processes
    
    def get_process_at_logical(self, logical_pos):
        return self.logical_to_process[logical_pos]
    
    def get_logical_position(self, process):
        return self.process_to_logical[process]
    
    def ff_neighbor(self, process, s):
        if self.is_failed(process):
            return None
        
        logical_pos = self.get_logical_position(process)
        
        first_candidate = logical_pos ^ (1 << (s - 1))
        
        if first_candidate < self.n:
            candidate_process = self.get_process_at_logical(first_candidate)
            if not self.is_failed(candidate_process):
                return candidate_process
        
        for level in range(1, s):
            base_pos = first_candidate
            start = (base_pos // (1 << level)) * (1 << level)
            end = start + (1 << level)
            
            for pos in range(start, end):
                if pos != base_pos and pos != logical_pos:
                    candidate = self.get_process_at_logical(pos)
                    if not self.is_failed(candidate):
                        return candidate
        
        start = (logical_pos // (1 << s)) * (1 << s)
        end = start + (1 << s)
        
        for pos in range(start, end):
            if pos != logical_pos:
                diff = pos ^ logical_pos
                if diff < (1 << s) and (diff & (1 << (s - 1))):
                    candidate = self.get_process_at_logical(pos)
                    if not self.is_failed(candidate):
                        return candidate
        
        return None
    
    def _in_cluster(self, pos1, pos2, s):
        mask = (1 << s) - 1
        return (pos1 & mask) == (pos2 & mask)
    
    def compute_levels(self):
        levels = {}
        visited = set()
        queue = []
        
        root_process = self.get_process_at_logical(0)
        if self.is_failed(root_process):
            for p in range(self.n):
                if not self.is_failed(p):
                    root_process = p
                    break
            else:
                return {p: self.d for p in range(self.n)}
        
        levels[root_process] = 0
        visited.add(root_process)
        queue.append((root_process, 0))
        
        while queue:
            process, used_levels = queue.pop(0)
            for s in range(1, self.d + 1):
                if used_levels & (1 << (s - 1)):
                    continue
                neighbor = self.ff_neighbor(process, s)
                if neighbor is not None and neighbor not in visited:
                    levels[neighbor] = levels[process] + 1
                    visited.add(neighbor)
                    queue.append((neighbor, used_levels | (1 << (s - 1))))
        
        for p in range(self.n):
            if p not in levels and not self.is_failed(p):
                levels[p] = self.d
        return levels
    
    def compute_potential(self, levels=None):
        if levels is None:
            levels = self.compute_levels()
        potential = 0
        correct_processes = [p for p in range(self.n) if not self.is_failed(p)]
        for p in correct_processes:
            potential += self.impacts[p] * levels.get(p, self.d)
        return potential
    
    def compute_optimum_assignment(self):
        correct_processes = [p for p in range(self.n) if not self.is_failed(p)]
        failed_processes = [p for p in range(self.n) if self.is_failed(p)]
        sorted_correct = sorted(correct_processes, key=lambda p: self.impacts[p], reverse=True)
        
        levels_available = []
        for l in range(self.d + 1):
            count = sum(1 for p in range(self.n) if bin(p).count('1') == l)
            levels_available.extend([l] * count)
        
        optimal_potential = 0
        for process, level in zip(sorted_correct, levels_available[:len(sorted_correct)]):
            optimal_potential += self.impacts[process] * level
        return optimal_potential
    
    def run_reorganization(self, max_rounds=None, verbose=False):
        self.history = []
        self.level_history = []
        self.swap_history = []
        round_num = 0
        
        while True:
            levels = self.compute_levels()
            self.level_history.append(levels.copy())
            current_potential = self.compute_potential(levels)
            self.history.append(current_potential)
            
            if max_rounds is not None and round_num >= max_rounds:
                break
            
            swaps_to_execute = []
            for p in range(self.n):
                if self.is_failed(p):
                    continue
                for s in range(1, self.d + 1):
                    q = self.ff_neighbor(p, s)
                    if q is None or p >= q or self.is_failed(q):
                        continue
                    lp = levels.get(p, self.d)
                    lq = levels.get(q, self.d)
                    if (self.impacts[p] - self.impacts[q]) * (lp - lq) > 0:
                        if p < q:
                            swaps_to_execute.append((p, q))
            
            involved = set()
            filtered_swaps = []
            for p, q in swaps_to_execute:
                if p not in involved and q not in involved:
                    involved.add(p)
                    involved.add(q)
                    filtered_swaps.append((p, q))
            
            if not filtered_swaps:
                break
            
            for p, q in filtered_swaps:
                pos_p = self.process_to_logical[p]
                pos_q = self.process_to_logical[q]
                self.logical_to_process[pos_p], self.logical_to_process[pos_q] = q, p
                self.process_to_logical[p], self.process_to_logical[q] = pos_q, pos_p
                self.swap_history.append((p, q))
            
            round_num += 1
        
        final_levels = self.compute_levels()
        final_potential = self.compute_potential(final_levels)
        self.history.append(final_potential)
        self.level_history.append(final_levels.copy())
        return final_potential, round_num
    
    def get_statistics(self):
        if len(self.history) < 2:
            return None
        initial_potential = self.history[0]
        final_potential = self.history[-1]
        optimal_potential = self.compute_optimum_assignment()
        gap = (final_potential - optimal_potential) / optimal_potential * 100 if optimal_potential > 0 else 0
        gain = (initial_potential - final_potential) / initial_potential * 100 if initial_potential > 0 else 0
        
        return {
            'initial_potential': initial_potential,
            'final_potential': final_potential,
            'optimal_potential': optimal_potential,
            'gain_percent': gain,
            'gap_percent': gap,
            'num_swaps': len(self.swap_history),
            'num_rounds': len(self.history) - 1,
            'num_failed': len(self.failed_processes),
            'failure_rate': len(self.failed_processes) / self.n
        }


# ============================================================================
# PHI ANALYZER FOR LAYER GAIN (unchanged except imports)
# ============================================================================

class PhiAnalyzer:
    """Specialized analyzer for Phi > threshold analysis with layer gain."""
    
    def __init__(self, n_processes, impact_distribution='zipf_shuffled', failure_rate=0.0, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.n = n_processes
        self.d = int(np.log2(n_processes))
        self.impact_distribution = impact_distribution
        self.impacts = self._generate_impacts(impact_distribution)
        self.logical_to_process = list(range(n_processes))
        self.process_to_logical = list(range(n_processes))
        self.failed_processes = self._generate_failures(failure_rate)
        self.failure_rate = failure_rate
        self.history = []
        self.level_history = []
        self.swap_history = []
    
    def _generate_impacts(self, distribution):
        n = self.n
        if distribution == 'zipf_shuffled':
            ranks = np.arange(1, n + 1)
            impacts = 1.0 / (ranks ** 1.0)
            impacts = impacts / impacts.sum() * n
            shuffled = impacts.tolist()
            random.shuffle(shuffled)
            return shuffled
        elif distribution == 'random':
            impacts = np.random.uniform(0.1, 1.0, n)
            impacts = impacts / impacts.sum() * n
            return impacts.tolist()
        elif distribution == 'concentrated_shuffled':
            impacts = np.ones(n) * 0.1
            n_high = max(1, int(n * 0.1))
            high_impact = n * 0.6 / n_high
            high_indices = np.random.choice(n, n_high, replace=False)
            impacts[high_indices] = high_impact
            remaining_impact = n - n_high * high_impact
            n_low = n - n_high
            if n_low > 0:
                impacts[~np.isin(np.arange(n), high_indices)] = remaining_impact / n_low
            return impacts.tolist()
        else:
            raise ValueError(f"Unknown distribution: {distribution}")
    
    def _generate_failures(self, failure_rate):
        if failure_rate <= 0:
            return set()
        n_failures = int(self.n * failure_rate)
        available = [p for p in range(self.n) if p != 0]
        failed = set(random.sample(available, min(n_failures, len(available))))
        if 0 in failed:
            failed.remove(0)
            if len(failed) < n_failures and len(available) > len(failed):
                remaining = [p for p in available if p not in failed]
                if remaining:
                    failed.add(random.choice(remaining))
        return failed
    
    def is_failed(self, process):
        return process in self.failed_processes
    
    def get_process_at_logical(self, logical_pos):
        return self.logical_to_process[logical_pos]
    
    def get_logical_position(self, process):
        return self.process_to_logical[process]
    
    def ff_neighbor(self, process, s):
        if self.is_failed(process):
            return None
        logical_pos = self.get_logical_position(process)
        neighbor_pos = logical_pos ^ (1 << (s - 1))
        if neighbor_pos < self.n:
            neighbor_process = self.get_process_at_logical(neighbor_pos)
            if not self.is_failed(neighbor_process):
                return neighbor_process
        return None
    
    def compute_levels(self):
        levels = {}
        visited = set()
        queue = []
        root_process = self.get_process_at_logical(0)
        if self.is_failed(root_process):
            for p in range(self.n):
                if not self.is_failed(p):
                    root_process = p
                    break
            else:
                return {p: self.d for p in range(self.n)}
        
        levels[root_process] = 0
        visited.add(root_process)
        queue.append((root_process, 0))
        
        while queue:
            process, used_levels = queue.pop(0)
            for s in range(1, self.d + 1):
                if used_levels & (1 << (s - 1)):
                    continue
                neighbor = self.ff_neighbor(process, s)
                if neighbor is not None and neighbor not in visited:
                    levels[neighbor] = levels[process] + 1
                    visited.add(neighbor)
                    queue.append((neighbor, used_levels | (1 << (s - 1))))
        
        for p in range(self.n):
            if p not in levels and not self.is_failed(p):
                levels[p] = self.d
        return levels
    
    def compute_potential(self, levels=None):
        if levels is None:
            levels = self.compute_levels()
        potential = 0
        correct_processes = [p for p in range(self.n) if not self.is_failed(p)]
        for p in correct_processes:
            potential += self.impacts[p] * levels.get(p, self.d)
        return potential
    
    def run_reorganization(self, max_rounds=None, verbose=False):
        self.history = []
        self.level_history = []
        self.swap_history = []
        round_num = 0
        
        while True:
            levels = self.compute_levels()
            self.level_history.append(levels.copy())
            current_potential = self.compute_potential(levels)
            self.history.append(current_potential)
            
            if max_rounds is not None and round_num >= max_rounds:
                break
            
            swaps_to_execute = []
            for p in range(self.n):
                if self.is_failed(p):
                    continue
                for s in range(1, self.d + 1):
                    q = self.ff_neighbor(p, s)
                    if q is None or p >= q or self.is_failed(q):
                        continue
                    lp = levels.get(p, self.d)
                    lq = levels.get(q, self.d)
                    if (self.impacts[p] - self.impacts[q]) * (lp - lq) > 0:
                        if p < q:
                            swaps_to_execute.append((p, q))
            
            involved = set()
            filtered_swaps = []
            for p, q in swaps_to_execute:
                if p not in involved and q not in involved:
                    involved.add(p)
                    involved.add(q)
                    filtered_swaps.append((p, q))
            
            if not filtered_swaps:
                break
            
            for p, q in filtered_swaps:
                pos_p = self.process_to_logical[p]
                pos_q = self.process_to_logical[q]
                self.logical_to_process[pos_p], self.logical_to_process[pos_q] = q, p
                self.process_to_logical[p], self.process_to_logical[q] = pos_q, pos_p
                self.swap_history.append((p, q))
            
            round_num += 1
        
        final_levels = self.compute_levels()
        final_potential = self.compute_potential(final_levels)
        self.history.append(final_potential)
        self.level_history.append(final_levels.copy())
        return final_potential, round_num
    
    def compute_phi_threshold_analysis(self, threshold=0.5):
        levels_before = self.compute_levels()
        result_before = self._compute_threshold_metrics(levels_before, threshold)
        
        self.run_reorganization(verbose=False)
        levels_after = self.compute_levels()
        result_after = self._compute_threshold_metrics(levels_after, threshold)
        
        layer_gain = (result_before['num_levels'] - result_after['num_levels']) / result_before['num_levels'] * 100 if result_before['num_levels'] > 0 else 0
        structural_gain = (self.history[0] - self.history[-1]) / self.history[0] * 100 if self.history[0] > 0 else 0
        process_gain = (result_before['num_processes'] - result_after['num_processes']) / result_before['num_processes'] * 100 if result_before['num_processes'] > 0 else 0
        
        return {
            'before': result_before,
            'after': result_after,
            'layer_gain': layer_gain,
            'structural_gain': structural_gain,
            'process_gain': process_gain
        }
    
    def _compute_threshold_metrics(self, levels, threshold):
        process_levels = []
        for p in range(self.n):
            if not self.is_failed(p):
                level = levels.get(p, self.d)
                process_levels.append((p, level, self.impacts[p]))
        process_levels.sort(key=lambda x: x[1])
        
        total_impact = sum(self.impacts[p] for p in range(self.n) if not self.is_failed(p))
        target_impact = total_impact * threshold
        
        cumulative_impact = 0
        levels_needed = set()
        processes_needed = 0
        impact_by_level = defaultdict(float)
        
        for p, level, impact in process_levels:
            cumulative_impact += impact
            levels_needed.add(level)
            processes_needed += 1
            impact_by_level[level] += impact
            if cumulative_impact > target_impact:
                break
        
        return {
            'num_levels': len(levels_needed),
            'num_processes': processes_needed,
            'impact_reached': cumulative_impact,
            'impact_percent': cumulative_impact / total_impact * 100,
            'total_impact': total_impact,
            'target_impact': target_impact,
            'levels_needed': sorted(levels_needed),
            'impact_by_level': dict(impact_by_level)
        }


# ============================================================================
# RUN EXPERIMENTS AND COLLECT DATA (with CI95 and 100 runs)
# ============================================================================

def run_all_experiments():
    """Run all experiments and collect data with 100 repetitions."""
    
    sizes = [8, 16, 32, 64, 128, 256, 512, 1024]
    distributions = ['zipf_shuffled', 'random', 'concentrated_shuffled']
    failure_rates = [0.0, 0.05, 0.10, 0.20]
    num_runs = 100  # Increased from 30 to 100
    threshold = 0.5
    
    all_data = []
    
    print("=" * 80)
    print("RUNNING EXPERIMENTS (100 repetitions)")
    print("=" * 80)
    print(f"Sizes: {sizes}")
    print(f"Distributions: {distributions}")
    print(f"Failure rates: {[f*100 for f in failure_rates]}%")
    print(f"Runs per configuration: {num_runs}")
    print(f"Total simulations: {len(sizes) * len(distributions) * len(failure_rates) * num_runs}")
    print("-" * 80)
    
    total_configs = len(sizes) * len(distributions) * len(failure_rates)
    config_count = 0
    
    for size in sizes:
        for dist in distributions:
            for fr in failure_rates:
                config_count += 1
                print(f"\n[{config_count}/{total_configs}] n={size}, dist={dist}, failures={fr*100:.0f}%")
                
                # Collect standard metrics
                metrics = {
                    'gain': [], 'gap': [], 'swaps': [], 'rounds': [],
                    'initial_potential': [], 'final_potential': [], 'optimal_potential': []
                }
                
                # Collect phi threshold metrics
                phi_metrics = {
                    'levels_before': [], 'levels_after': [],
                    'processes_before': [], 'processes_after': [],
                    'layer_gain': [], 'process_gain': [], 'structural_gain': []
                }
                
                # Progress tracking for 100 runs
                for run in range(num_runs):
                    # Show progress every 10 runs
                    if (run + 1) % 10 == 0:
                        print(f"  Progress: {run + 1}/{num_runs} runs completed", end='\r')
                    
                    seed = run + 1
                    
                    # Standard simulation
                    sim = ImpactVCubeD(size, dist, fr, seed)
                    sim.run_reorganization(verbose=False)
                    stats = sim.get_statistics()
                    
                    if stats:
                        metrics['gain'].append(stats['gain_percent'])
                        metrics['gap'].append(stats['gap_percent'])
                        metrics['swaps'].append(stats['num_swaps'])
                        metrics['rounds'].append(stats['num_rounds'])
                        metrics['initial_potential'].append(stats['initial_potential'])
                        metrics['final_potential'].append(stats['final_potential'])
                        metrics['optimal_potential'].append(stats['optimal_potential'])
                    
                    # Phi threshold analysis
                    analyzer = PhiAnalyzer(size, dist, fr, seed)
                    try:
                        result = analyzer.compute_phi_threshold_analysis(threshold)
                        phi_metrics['levels_before'].append(result['before']['num_levels'])
                        phi_metrics['levels_after'].append(result['after']['num_levels'])
                        phi_metrics['processes_before'].append(result['before']['num_processes'])
                        phi_metrics['processes_after'].append(result['after']['num_processes'])
                        phi_metrics['layer_gain'].append(result['layer_gain'])
                        phi_metrics['process_gain'].append(result['process_gain'])
                        phi_metrics['structural_gain'].append(result['structural_gain'])
                    except Exception as e:
                        continue
                
                # Clear progress line
                print(f"  Progress: {num_runs}/{num_runs} runs completed")
                
                # Aggregate results with CI95
                entry = {
                    'n': size,
                    'distribution': dist,
                    'failure_rate': fr,
                    'runs': len(metrics['gain']),
                    # Standard metrics - mean and CI95
                    'gain_mean': np.mean(metrics['gain']) if metrics['gain'] else 0,
                    'gain_ci': compute_ci95(metrics['gain']) if metrics['gain'] else 0,
                    'gain_std': np.std(metrics['gain']) if metrics['gain'] else 0,  # Keep for reference
                    'gap_mean': np.mean(metrics['gap']) if metrics['gap'] else 0,
                    'gap_ci': compute_ci95(metrics['gap']) if metrics['gap'] else 0,
                    'swaps_mean': np.mean(metrics['swaps']) if metrics['swaps'] else 0,
                    'swaps_ci': compute_ci95(metrics['swaps']) if metrics['swaps'] else 0,
                    'rounds_mean': np.mean(metrics['rounds']) if metrics['rounds'] else 0,
                    'rounds_ci': compute_ci95(metrics['rounds']) if metrics['rounds'] else 0,
                    # Phi threshold metrics - mean and CI95
                    'levels_before_mean': np.mean(phi_metrics['levels_before']) if phi_metrics['levels_before'] else 0,
                    'levels_before_ci': compute_ci95(phi_metrics['levels_before']) if phi_metrics['levels_before'] else 0,
                    'levels_after_mean': np.mean(phi_metrics['levels_after']) if phi_metrics['levels_after'] else 0,
                    'levels_after_ci': compute_ci95(phi_metrics['levels_after']) if phi_metrics['levels_after'] else 0,
                    'processes_before_mean': np.mean(phi_metrics['processes_before']) if phi_metrics['processes_before'] else 0,
                    'processes_before_ci': compute_ci95(phi_metrics['processes_before']) if phi_metrics['processes_before'] else 0,
                    'processes_after_mean': np.mean(phi_metrics['processes_after']) if phi_metrics['processes_after'] else 0,
                    'processes_after_ci': compute_ci95(phi_metrics['processes_after']) if phi_metrics['processes_after'] else 0,
                    'layer_gain_mean': np.mean(phi_metrics['layer_gain']) if phi_metrics['layer_gain'] else 0,
                    'layer_gain_ci': compute_ci95(phi_metrics['layer_gain']) if phi_metrics['layer_gain'] else 0,
                    'process_gain_mean': np.mean(phi_metrics['process_gain']) if phi_metrics['process_gain'] else 0,
                    'process_gain_ci': compute_ci95(phi_metrics['process_gain']) if phi_metrics['process_gain'] else 0,
                    'structural_gain_phi': np.mean(phi_metrics['structural_gain']) if phi_metrics['structural_gain'] else 0,
                    'structural_gain_phi_ci': compute_ci95(phi_metrics['structural_gain']) if phi_metrics['structural_gain'] else 0
                }
                
                all_data.append(entry)
                
                print(f"  Gain: {entry['gain_mean']:.2f}% ± {entry['gain_ci']:.2f} (CI95)")
                print(f"  Layer Gain: {entry['layer_gain_mean']:.2f}% ± {entry['layer_gain_ci']:.2f} (CI95)")
                print(f"  Process Gain: {entry['process_gain_mean']:.2f}% ± {entry['process_gain_ci']:.2f} (CI95)")
    
    return pd.DataFrame(all_data)


# ============================================================================
# CONSOLIDATED PLOTS (with CI95 instead of std)
# ============================================================================

def plot_consolidated_metrics(results_df, output_dir='plots'):
    """Generate consolidated plots with all metrics using CI95 as error bars."""
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    distributions = results_df['distribution'].unique()
    failure_rates = results_df['failure_rate'].unique()
    
    # Legend labels
    dist_labels = {
        'zipf_shuffled': 'Zipf',
        'random': 'Random',
        'concentrated_shuffled': 'Concentrated'
    }
    dist_colors = {
        'zipf_shuffled': '#2ecc71',
        'random': '#3498db',
        'concentrated_shuffled': '#e74c3c'
    }
    dist_markers = {
        'zipf_shuffled': 'o',
        'random': 's',
        'concentrated_shuffled': '^'
    }
    
    # Failure rate line styles
    fr_styles = {
        0.0: ('-', 'solid'),
        0.05: ('--', 'dashed'),
        0.10: ('-.', 'dashdot'),
        0.20: (':', 'dotted')
    }
    
    # ========================================================================
    # PLOT 1: Gain vs n for different failure rates (separate subplots by dist)
    # ========================================================================
    fig1, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distributions):
        ax = axes[idx]
        data = results_df[results_df['distribution'] == dist]
        
        for fr in sorted(failure_rates):
            d = data[data['failure_rate'] == fr]
            if not d.empty:
                ax.errorbar(d['n'], d['gain_mean'], yerr=d['gain_ci'],
                           marker=dist_markers[dist], 
                           label=f'Failures {fr*100:.0f}%',
                           color=dist_colors[dist],
                           linestyle=fr_styles[fr][0],
                           capsize=5, linewidth=2, alpha=0.8, elinewidth=1.5)
        
        ax.set_xlabel('Number of Processes (n)')
        ax.set_ylabel('Structural Gain (%)')
        ax.set_title(f'{dist_labels[dist]} Distribution')
        ax.set_xscale('log')
        ax.set_xticks(d['n'])
        ax.set_xticklabels([f'{int(x)}' for x in d['n']])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig1_file = os.path.join(output_dir, f'gain_vs_n_by_dist.png')
    plt.savefig(fig1_file, dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print(f"Plot saved: {fig1_file}")
    
    # ========================================================================
    # PLOT 2: Gap vs n for different failure rates
    # ========================================================================
    fig2, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distributions):
        ax = axes[idx]
        data = results_df[results_df['distribution'] == dist]
        
        for fr in sorted(failure_rates):
            d = data[data['failure_rate'] == fr]
            if not d.empty:
                ax.errorbar(d['n'], d['gap_mean'], yerr=d['gap_ci'],
                           marker=dist_markers[dist],
                           label=f'Failures {fr*100:.0f}%',
                           color=dist_colors[dist],
                           linestyle=fr_styles[fr][0],
                           capsize=5, linewidth=2, alpha=0.8, elinewidth=1.5)
        
        ax.set_xlabel('Number of Processes (n)')
        ax.set_ylabel('Gap to Optimal (%)')
        ax.set_title(f'{dist_labels[dist]} Distribution')
        ax.set_xscale('log')
        ax.set_xticks(d['n'])
        ax.set_xticklabels([f'{int(x)}' for x in d['n']])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig2_file = os.path.join(output_dir, f'gap_vs_n_by_dist.png')
    plt.savefig(fig2_file, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"Plot saved: {fig2_file}")
    
    # ========================================================================
    # PLOT 3: Swaps vs n for different failure rates
    # ========================================================================
    fig3, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distributions):
        ax = axes[idx]
        data = results_df[results_df['distribution'] == dist]
        
        for fr in sorted(failure_rates):
            d = data[data['failure_rate'] == fr]
            if not d.empty:
                ax.errorbar(d['n'], d['swaps_mean'], yerr=d['swaps_ci'],
                           marker=dist_markers[dist],
                           label=f'Failures {fr*100:.0f}%',
                           color=dist_colors[dist],
                           linestyle=fr_styles[fr][0],
                           capsize=5, linewidth=2, alpha=0.8, elinewidth=1.5)
        
        ax.set_xlabel('Number of Processes (n)')
        ax.set_ylabel('Number of Swaps')
        ax.set_title(f'{dist_labels[dist]} Distribution')
        ax.set_xscale('log')
        ax.set_xticks(d['n'])
        ax.set_xticklabels([f'{int(x)}' for x in d['n']])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig3_file = os.path.join(output_dir, f'swaps_vs_n_by_dist.png')
    plt.savefig(fig3_file, dpi=150, bbox_inches='tight')
    plt.close(fig3)
    print(f"Plot saved: {fig3_file}")
    
    # ========================================================================
    # PLOT 4: Rounds vs n for different failure rates
    # ========================================================================
    fig4, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distributions):
        ax = axes[idx]
        data = results_df[results_df['distribution'] == dist]
        
        for fr in sorted(failure_rates):
            d = data[data['failure_rate'] == fr]
            if not d.empty:
                ax.errorbar(d['n'], d['rounds_mean'], yerr=d['rounds_ci'],
                           marker=dist_markers[dist],
                           label=f'Failures {fr*100:.0f}%',
                           color=dist_colors[dist],
                           linestyle=fr_styles[fr][0],
                           capsize=5, linewidth=2, alpha=0.8, elinewidth=1.5)
        
        ax.set_xlabel('Number of Processes (n)')
        ax.set_ylabel('Convergence Rounds')
        ax.set_title(f'{dist_labels[dist]} Distribution')
        ax.set_xscale('log')
        ax.set_xticks(d['n'])
        ax.set_xticklabels([f'{int(x)}' for x in d['n']])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig4_file = os.path.join(output_dir, f'rounds_vs_n_by_dist.png')
    plt.savefig(fig4_file, dpi=150, bbox_inches='tight')
    plt.close(fig4)
    print(f"Plot saved: {fig4_file}")
    
    # ========================================================================
    # PLOT 5: Layer Gain vs n for different failure rates
    # ========================================================================
    fig5, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distributions):
        ax = axes[idx]
        data = results_df[results_df['distribution'] == dist]
        
        for fr in sorted(failure_rates):
            d = data[data['failure_rate'] == fr]
            if not d.empty:
                ax.errorbar(d['n'], d['layer_gain_mean'], yerr=d['layer_gain_ci'],
                           marker=dist_markers[dist],
                           label=f'Failures {fr*100:.0f}%',
                           color=dist_colors[dist],
                           linestyle=fr_styles[fr][0],
                           capsize=5, linewidth=2, alpha=0.8, elinewidth=1.5)
        
        ax.set_xlabel('Number of Processes (n)')
        ax.set_ylabel('Layer Gain (%)')
        ax.set_title(f'{dist_labels[dist]} Distribution\n(Φ > 50%)')
        ax.set_xscale('log')
        ax.set_xticks(d['n'])
        ax.set_xticklabels([f'{int(x)}' for x in d['n']])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig5_file = os.path.join(output_dir, f'layer_gain_vs_n_by_dist.png')
    plt.savefig(fig5_file, dpi=150, bbox_inches='tight')
    plt.close(fig5)
    print(f"Plot saved: {fig5_file}")
    
    # ========================================================================
    # PLOT 6: Process Gain vs n for different failure rates
    # ========================================================================
    fig6, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distributions):
        ax = axes[idx]
        data = results_df[results_df['distribution'] == dist]
        
        for fr in sorted(failure_rates):
            d = data[data['failure_rate'] == fr]
            if not d.empty:
                ax.errorbar(d['n'], d['process_gain_mean'], yerr=d['process_gain_ci'],
                           marker=dist_markers[dist],
                           label=f'Failures {fr*100:.0f}%',
                           color=dist_colors[dist],
                           linestyle=fr_styles[fr][0],
                           capsize=5, linewidth=2, alpha=0.8, elinewidth=1.5)
        
        ax.set_xlabel('Number of Processes (n)')
        ax.set_ylabel('Process Gain (%)')
        ax.set_title(f'{dist_labels[dist]} Distribution\n(Φ > 50%)')
        ax.set_xscale('log')
        ax.set_xticks(d['n'])
        ax.set_xticklabels([f'{int(x)}' for x in d['n']])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig6_file = os.path.join(output_dir, f'process_gain_vs_n_by_dist.png')
    plt.savefig(fig6_file, dpi=150, bbox_inches='tight')
    plt.close(fig6)
    print(f"Plot saved: {fig6_file}")
    
    # ========================================================================
    # PLOT 7: All metrics in one grid (for no failures)
    # ========================================================================
    fig7, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    df_no_fail = results_df[results_df['failure_rate'] == 0]
    
    metrics = [
        ('gain_mean', 'gain_ci', 'Structural Gain (%)', axes[0, 0]),
        ('gap_mean', 'gap_ci', 'Gap to Optimal (%)', axes[0, 1]),
        ('swaps_mean', 'swaps_ci', 'Number of Swaps', axes[0, 2]),
        ('rounds_mean', 'rounds_ci', 'Convergence Rounds', axes[1, 0]),
        ('layer_gain_mean', 'layer_gain_ci', 'Layer Gain (%) - Φ>50%', axes[1, 1]),
        ('process_gain_mean', 'process_gain_ci', 'Process Gain (%) - Φ>50%', axes[1, 2])
    ]
    
    for metric, ci, label, ax in metrics:
        for dist in distributions:
            data = df_no_fail[df_no_fail['distribution'] == dist]
            if not data.empty:
                ax.errorbar(data['n'], data[metric], yerr=data[ci],
                           marker=dist_markers[dist], label=dist_labels[dist],
                           color=dist_colors[dist], capsize=5, linewidth=2, elinewidth=1.5)
        ax.set_xlabel('Number of Processes (n)')
        ax.set_xticks(data['n'])
        ax.set_xticklabels([f'{int(x)}' for x in data['n']])
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.set_xscale('log', base=2)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig7_file = os.path.join(output_dir, f'all_metrics_no_fail.png')
    plt.savefig(fig7_file, dpi=150, bbox_inches='tight')
    plt.close(fig7)
    print(f"Plot saved: {fig7_file}")
    
    # ========================================================================
    # PLOT 8: Gain vs Failure Rate (n=64)
    # ========================================================================
    fig8, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, dist in enumerate(distributions):
        ax = axes[idx]
        data = results_df[results_df['distribution'] == dist]
        n64_data = data[data['n'] == 64]
        
        if not n64_data.empty:
            fr_values = n64_data['failure_rate'] * 100
            ax.errorbar(fr_values, n64_data['gain_mean'], yerr=n64_data['gain_ci'],
                       marker='o', label='Gain', color=dist_colors[dist], 
                       capsize=5, linewidth=2, elinewidth=1.5)
            ax.errorbar(fr_values, n64_data['layer_gain_mean'], yerr=n64_data['layer_gain_ci'],
                       marker='s', label='Layer Gain (Φ>50%)', 
                       color='orange', capsize=5, linewidth=2, elinewidth=1.5)
            ax.errorbar(fr_values, n64_data['process_gain_mean'], yerr=n64_data['process_gain_ci'],
                       marker='^', label='Process Gain (Φ>50%)',
                       color='purple', capsize=5, linewidth=2, elinewidth=1.5)
        
        ax.set_xlabel('Failure Rate (%)')
        ax.set_ylabel('Gain (%)')
        ax.set_title(f'{dist_labels[dist]} Distribution (n=64)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig8_file = os.path.join(output_dir, f'gain_vs_failure_rate_n64.png')
    plt.savefig(fig8_file, dpi=150, bbox_inches='tight')
    plt.close(fig8)
    print(f"Plot saved: {fig8_file}")
    
    # ========================================================================
    # PLOT 9: Levels Before vs After (for Φ > 50%) by distribution and failure rate
    # ========================================================================
    fig9, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    for idx, dist in enumerate(distributions):
        ax = axes[0, idx]
        data = results_df[results_df['distribution'] == dist]
        
        for fr in sorted(failure_rates):
            d = data[data['failure_rate'] == fr]
            if not d.empty:
                ax.errorbar(d['n'], d['levels_before_mean'], yerr=d['levels_before_ci'],
                           marker=dist_markers[dist], 
                           label=f'Before ({fr*100:.0f}%)',
                           color=dist_colors[dist], 
                           linestyle='--', linewidth=2, alpha=0.7, elinewidth=1.5)
                ax.errorbar(d['n'], d['levels_after_mean'], yerr=d['levels_after_ci'],
                           marker=dist_markers[dist], 
                           label=f'After ({fr*100:.0f}%)',
                           color=dist_colors[dist], 
                           linestyle='-', linewidth=2, alpha=0.7, elinewidth=1.5)
        
        ax.set_xlabel('Number of Processes (n)')
        ax.set_xticks(d['n'])
        ax.set_xticklabels([f'{int(x)}' for x in d['n']])
        ax.set_ylabel('Levels Needed')
        ax.set_title(f'{dist_labels[dist]} Distribution\nLevels for Φ > 50%')
        ax.set_xscale('log')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
    
    # Processes Before vs After
    for idx, dist in enumerate(distributions):
        ax = axes[1, idx]
        data = results_df[results_df['distribution'] == dist]
        
        for fr in sorted(failure_rates):
            d = data[data['failure_rate'] == fr]
            if not d.empty:
                ax.errorbar(d['n'], d['processes_before_mean'], yerr=d['processes_before_ci'],
                           marker=dist_markers[dist], 
                           label=f'Before ({fr*100:.0f}%)',
                           color=dist_colors[dist], 
                           linestyle='--', linewidth=2, alpha=0.7, elinewidth=1.5)
                ax.errorbar(d['n'], d['processes_after_mean'], yerr=d['processes_after_ci'],
                           marker=dist_markers[dist], 
                           label=f'After ({fr*100:.0f}%)',
                           color=dist_colors[dist], 
                           linestyle='-', linewidth=2, alpha=0.7, elinewidth=1.5)
        
        ax.set_xlabel('Number of Processes (n)')
        ax.set_xticks(d['n'])
        ax.set_xticklabels([f'{int(x)}' for x in d['n']])
        ax.set_ylabel('Processes Needed')
        ax.set_title(f'{dist_labels[dist]} Distribution\nProcesses for Φ > 50%')
        ax.set_xscale('log')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig9_file = os.path.join(output_dir, f'levels_processes_phi_with_failures.png')
    plt.savefig(fig9_file, dpi=150, bbox_inches='tight')
    plt.close(fig9)
    print(f"Plot saved: {fig9_file}")
    
    return [fig1_file, fig2_file, fig3_file, fig4_file, fig5_file, fig6_file, fig7_file, fig8_file, fig9_file]


# ============================================================================
# PLOT 10: n=1024 with Zipf Distribution and Failure Rates (All Metrics)
# ============================================================================

def plot_n1024_zipf_with_failures(results_df, output_dir='plots'):
    """
    Plot all metrics for n=1024 with Zipf distribution across different failure rates.
    Each failure rate is shown as a line with different markers.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Filter data for Zipf distribution
    df_zipf = results_df[results_df['distribution'] == 'zipf_shuffled']
    
    if df_zipf.empty:
        print("Warning: No data found for Zipf distribution")
        return None
    
    # Get unique failure rates
    failure_rates = sorted(df_zipf['failure_rate'].unique())
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Colors and markers for failure rates
    colors = ['#2ecc71', '#3498db', '#e67e22', '#e74c3c']
    markers = ['o', 's', '^', 'D']
    linestyles = ['-', '--', '-.', ':']
    
    # Create figure with 2x3 subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. Structural Gain
    ax = axes[0, 0]
    for idx, fr in enumerate(failure_rates):
        data = df_zipf[df_zipf['failure_rate'] == fr]
        if not data.empty:
            ax.errorbar(data['n'], data['gain_mean'], yerr=data['gain_ci'],
                       marker=markers[idx % len(markers)],
                       label=f'Failures {fr*100:.0f}%',
                       color=colors[idx % len(colors)],
                       linestyle=linestyles[idx % len(linestyles)],
                       capsize=5, linewidth=2, markersize=8, elinewidth=1.5)
    ax.set_xlabel('Number of Processes (n)')
    ax.set_ylabel('Structural Gain (%)')
    ax.set_title('Structural Gain vs System Size (Zipf)')
    ax.set_xscale('log')
    ax.set_xticks(data['n'])
    ax.set_xticklabels([f'{int(x)}' for x in data['n']])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Gap to Optimal
    ax = axes[0, 1]
    for idx, fr in enumerate(failure_rates):
        data = df_zipf[df_zipf['failure_rate'] == fr]
        if not data.empty:
            ax.errorbar(data['n'], data['gap_mean'], yerr=data['gap_ci'],
                       marker=markers[idx % len(markers)],
                       label=f'Failures {fr*100:.0f}%',
                       color=colors[idx % len(colors)],
                       linestyle=linestyles[idx % len(linestyles)],
                       capsize=5, linewidth=2, markersize=8, elinewidth=1.5)
    ax.set_xlabel('Number of Processes (n)')
    ax.set_ylabel('Gap to Optimal (%)')
    ax.set_title('Gap to Optimal vs System Size (Zipf)')
    ax.set_xscale('log')
    ax.set_xticks(data['n'])
    ax.set_xticklabels([f'{int(x)}' for x in data['n']])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Number of Swaps
    ax = axes[0, 2]
    for idx, fr in enumerate(failure_rates):
        data = df_zipf[df_zipf['failure_rate'] == fr]
        if not data.empty:
            ax.errorbar(data['n'], data['swaps_mean'], yerr=data['swaps_ci'],
                       marker=markers[idx % len(markers)],
                       label=f'Failures {fr*100:.0f}%',
                       color=colors[idx % len(colors)],
                       linestyle=linestyles[idx % len(linestyles)],
                       capsize=5, linewidth=2, markersize=8, elinewidth=1.5)
    ax.set_xlabel('Number of Processes (n)')
    ax.set_ylabel('Number of Swaps')
    ax.set_title('Number of Swaps vs System Size (Zipf)')
    ax.set_xscale('log')
    ax.set_xticks(data['n'])
    ax.set_xticklabels([f'{int(x)}' for x in data['n']])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Convergence Rounds
    ax = axes[1, 0]
    for idx, fr in enumerate(failure_rates):
        data = df_zipf[df_zipf['failure_rate'] == fr]
        if not data.empty:
            ax.errorbar(data['n'], data['rounds_mean'], yerr=data['rounds_ci'],
                       marker=markers[idx % len(markers)],
                       label=f'Failures {fr*100:.0f}%',
                       color=colors[idx % len(colors)],
                       linestyle=linestyles[idx % len(linestyles)],
                       capsize=5, linewidth=2, markersize=8, elinewidth=1.5)
    ax.set_xlabel('Number of Processes (n)')
    ax.set_ylabel('Convergence Rounds')
    ax.set_title('Convergence Rounds vs System Size (Zipf)')
    ax.set_xscale('log')
    ax.set_xticks(data['n'])
    ax.set_xticklabels([f'{int(x)}' for x in data['n']])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 5. Layer Gain (Φ > 50%)
    ax = axes[1, 1]
    for idx, fr in enumerate(failure_rates):
        data = df_zipf[df_zipf['failure_rate'] == fr]
        if not data.empty:
            ax.errorbar(data['n'], data['layer_gain_mean'], yerr=data['layer_gain_ci'],
                       marker=markers[idx % len(markers)],
                       label=f'Failures {fr*100:.0f}%',
                       color=colors[idx % len(colors)],
                       linestyle=linestyles[idx % len(linestyles)],
                       capsize=5, linewidth=2, markersize=8, elinewidth=1.5)
    ax.set_xlabel('Number of Processes (n)')
    ax.set_ylabel('Layer Gain (%)')
    ax.set_title('Layer Gain vs System Size (Zipf, Φ > 50%)')
    ax.set_xscale('log')
    ax.set_xticks(data['n'])
    ax.set_xticklabels([f'{int(x)}' for x in data['n']])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Process Gain (Φ > 50%)
    ax = axes[1, 2]
    for idx, fr in enumerate(failure_rates):
        data = df_zipf[df_zipf['failure_rate'] == fr]
        if not data.empty:
            ax.errorbar(data['n'], data['process_gain_mean'], yerr=data['process_gain_ci'],
                       marker=markers[idx % len(markers)],
                       label=f'Failures {fr*100:.0f}%',
                       color=colors[idx % len(colors)],
                       linestyle=linestyles[idx % len(linestyles)],
                       capsize=5, linewidth=2, markersize=8, elinewidth=1.5)
    ax.set_xlabel('Number of Processes (n)')
    ax.set_ylabel('Process Gain (%)')
    ax.set_title('Process Gain vs System Size (Zipf, Φ > 50%)')
    ax.set_xscale('log')
    ax.set_xticks(data['n'])
    ax.set_xticklabels([f'{int(x)}' for x in data['n']])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    fig_file = os.path.join(output_dir, f'zipf_all_metrics_with_failures.png')
    plt.savefig(fig_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot 10 saved: {fig_file}")
    
    return fig_file


# ============================================================================
# LATEX TABLE GENERATION (with CI95 instead of std)
# ============================================================================

def generate_latex_tables(results_df, output_dir='tables'):
    """Generate LaTeX tables for the paper using CI95."""
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    distributions = results_df['distribution'].unique()
    
    dist_labels = {
        'zipf_shuffled': 'Zipf',
        'random': 'Random',
        'concentrated_shuffled': 'Concentrated'
    }
    
    failure_rates = sorted(results_df['failure_rate'].unique())
    
    # ========================================================================
    # TABLE 1: Performance Metrics Summary (No Failures)
    # ========================================================================
    df_no_fail = results_df[results_df['failure_rate'] == 0]
    
    latex1 = "\\begin{table}[htbp]\n"
    latex1 += "\\centering\n"
    latex1 += "\\caption{Performance Metrics by Distribution and System Size (No Failures)}\n"
    latex1 += "\\label{tab:performance_no_fail}\n"
    latex1 += "\\begin{tabular}{lrrrrr}\n"
    latex1 += "\\toprule\n"
    latex1 += "\\textbf{Distribution} & \\textbf{n} & \\textbf{Gain (\\%)} & \\textbf{Gap (\\%)} & \\textbf{Swaps} & \\textbf{Rounds} \\\\\n"
    latex1 += "\\midrule\n"
    
    for dist in distributions:
        data = df_no_fail[df_no_fail['distribution'] == dist]
        for _, row in data.iterrows():
            latex1 += f"{dist_labels[dist]} & {int(row['n'])} & {row['gain_mean']:.2f} $\\pm$ {row['gain_ci']:.2f} & {row['gap_mean']:.2f} $\\pm$ {row['gap_ci']:.2f} & {row['swaps_mean']:.1f} $\\pm$ {row['swaps_ci']:.1f} & {row['rounds_mean']:.1f} $\\pm$ {row['rounds_ci']:.1f} \\\\\n"
    
    latex1 += "\\bottomrule\n"
    latex1 += "\\end{tabular}\n"
    latex1 += "\\end{table}\n"
    
    table1_file = os.path.join(output_dir, f'table1_performance_no_fail.tex')
    with open(table1_file, 'w') as f:
        f.write(latex1)
    print(f"Table 1 saved: {table1_file}")
    
    # ========================================================================
    # TABLE 2: Phi Analysis (No Failures)
    # ========================================================================
    latex2 = "\\begin{table}[htbp]\n"
    latex2 += "\\centering\n"
    latex2 += "\\caption{Phi Analysis: Levels and Processes Needed for Φ > 50\\% (No Failures)}\n"
    latex2 += "\\label{tab:phi_no_fail}\n"
    latex2 += "\\begin{tabular}{lrrrrrrr}\n"
    latex2 += "\\toprule\n"
    latex2 += "\\textbf{Distribution} & \\textbf{n} & \\textbf{Levels (Before)} & \\textbf{Levels (After)} & \\textbf{Layer Gain (\\%)} & \\textbf{Proc. (Before)} & \\textbf{Proc. (After)} & \\textbf{Proc. Gain (\\%)} \\\\\n"
    latex2 += "\\midrule\n"
    
    for dist in distributions:
        data = df_no_fail[df_no_fail['distribution'] == dist]
        for _, row in data.iterrows():
            latex2 += f"{dist_labels[dist]} & {int(row['n'])} & {row['levels_before_mean']:.2f} $\\pm$ {row['levels_before_ci']:.2f} & {row['levels_after_mean']:.2f} $\\pm$ {row['levels_after_ci']:.2f} & {row['layer_gain_mean']:.2f} $\\pm$ {row['layer_gain_ci']:.2f} & {row['processes_before_mean']:.2f} $\\pm$ {row['processes_before_ci']:.2f} & {row['processes_after_mean']:.2f} $\\pm$ {row['processes_after_ci']:.2f} & {row['process_gain_mean']:.2f} $\\pm$ {row['process_gain_ci']:.2f} \\\\\n"
    
    latex2 += "\\bottomrule\n"
    latex2 += "\\end{tabular}\n"
    latex2 += "\\end{table}\n"
    
    table2_file = os.path.join(output_dir, f'table2_phi_no_fail.tex')
    with open(table2_file, 'w') as f:
        f.write(latex2)
    print(f"Table 2 saved: {table2_file}")
    
    # ========================================================================
    # TABLE 3: Performance Metrics with Failures (n=64)
    # ========================================================================
    df_n64 = results_df[results_df['n'] == 64]
    
    latex3 = "\\begin{table}[htbp]\n"
    latex3 += "\\centering\n"
    latex3 += "\\caption{Performance Metrics with Failures (n=64)}\n"
    latex3 += "\\label{tab:performance_with_failures}\n"
    latex3 += "\\begin{tabular}{lrrrrrr}\n"
    latex3 += "\\toprule\n"
    latex3 += "\\textbf{Distribution} & \\textbf{Failures (\\%)} & \\textbf{Gain (\\%)} & \\textbf{Gap (\\%)} & \\textbf{Swaps} & \\textbf{Rounds} & \\textbf{Layer Gain (\\%)} \\\\\n"
    latex3 += "\\midrule\n"
    
    for dist in distributions:
        data = df_n64[df_n64['distribution'] == dist]
        for fr in failure_rates:
            row = data[data['failure_rate'] == fr]
            if not row.empty:
                r = row.iloc[0]
                latex3 += f"{dist_labels[dist]} & {fr*100:.0f} & {r['gain_mean']:.2f} $\\pm$ {r['gain_ci']:.2f} & {r['gap_mean']:.2f} $\\pm$ {r['gap_ci']:.2f} & {r['swaps_mean']:.1f} $\\pm$ {r['swaps_ci']:.1f} & {r['rounds_mean']:.1f} $\\pm$ {r['rounds_ci']:.1f} & {r['layer_gain_mean']:.2f} $\\pm$ {r['layer_gain_ci']:.2f} \\\\\n"
    
    latex3 += "\\bottomrule\n"
    latex3 += "\\end{tabular}\n"
    latex3 += "\\end{table}\n"
    
    table3_file = os.path.join(output_dir, f'table3_performance_with_failures.tex')
    with open(table3_file, 'w') as f:
        f.write(latex3)
    print(f"Table 3 saved: {table3_file}")
    
    # ========================================================================
    # TABLE 4: Summary by Distribution (Average across all sizes, no failures)
    # ========================================================================
    latex4 = "\\begin{table}[htbp]\n"
    latex4 += "\\centering\n"
    latex4 += "\\caption{Summary of Metrics by Distribution (Average Across All System Sizes, No Failures)}\n"
    latex4 += "\\label{tab:distribution_summary}\n"
    latex4 += "\\begin{tabular}{lrrrrrr}\n"
    latex4 += "\\toprule\n"
    latex4 += "\\textbf{Distribution} & \\textbf{Avg Gain (\\%)} & \\textbf{Avg Gap (\\%)} & \\textbf{Avg Layer Gain (\\%)} & \\textbf{Avg Process Gain (\\%)} & \\textbf{Avg Swaps} & \\textbf{Avg Rounds} \\\\\n"
    latex4 += "\\midrule\n"
    
    for dist in distributions:
        data = df_no_fail[df_no_fail['distribution'] == dist]
        # Compute means of means and average CI for summary
        avg_gain_mean = data['gain_mean'].mean()
        avg_gain_ci = data['gain_ci'].mean()  # Average CI across configurations
        avg_gap_mean = data['gap_mean'].mean()
        avg_gap_ci = data['gap_ci'].mean()
        avg_layer_mean = data['layer_gain_mean'].mean()
        avg_layer_ci = data['layer_gain_ci'].mean()
        avg_proc_mean = data['process_gain_mean'].mean()
        avg_proc_ci = data['process_gain_ci'].mean()
        avg_swaps_mean = data['swaps_mean'].mean()
        avg_swaps_ci = data['swaps_ci'].mean()
        avg_rounds_mean = data['rounds_mean'].mean()
        avg_rounds_ci = data['rounds_ci'].mean()
        
        latex4 += f"{dist_labels[dist]} & {avg_gain_mean:.2f} $\\pm$ {avg_gain_ci:.2f} & {avg_gap_mean:.2f} $\\pm$ {avg_gap_ci:.2f} & {avg_layer_mean:.2f} $\\pm$ {avg_layer_ci:.2f} & {avg_proc_mean:.2f} $\\pm$ {avg_proc_ci:.2f} & {avg_swaps_mean:.1f} $\\pm$ {avg_swaps_ci:.1f} & {avg_rounds_mean:.1f} $\\pm$ {avg_rounds_ci:.1f} \\\\\n"
    
    latex4 += "\\bottomrule\n"
    latex4 += "\\end{tabular}\n"
    latex4 += "\\end{table}\n"
    
    table4_file = os.path.join(output_dir, f'table4_distribution_summary.tex')
    with open(table4_file, 'w') as f:
        f.write(latex4)
    print(f"Table 4 saved: {table4_file}")
    
    # ========================================================================
    # TABLE 5: Complete Summary with Failures (n=64, compact)
    # ========================================================================
    latex5 = "\\begin{table}[htbp]\n"
    latex5 += "\\centering\n"
    latex5 += "\\caption{Complete Performance Summary with Failures (n=64, Φ > 50\\%)}\n"
    latex5 += "\\label{tab:complete_with_failures}\n"
    latex5 += "\\begin{tabular}{lrrrrrrrrrrr}\n"
    latex5 += "\\toprule\n"
    latex5 += "\\textbf{Dist.} & \\textbf{Fail\\%} & \\textbf{Gain} & \\textbf{Gap} & \\textbf{Swaps} & \\textbf{Rounds} & \\textbf{Lvls(B)} & \\textbf{Lvls(A)} & \\textbf{Layer\\%} & \\textbf{Proc(B)} & \\textbf{Proc(A)} & \\textbf{Proc\\%} \\\\\n"
    latex5 += "\\midrule\n"
    
    for dist in distributions:
        data = df_n64[df_n64['distribution'] == dist]
        for fr in failure_rates:
            row = data[data['failure_rate'] == fr]
            if not row.empty:
                r = row.iloc[0]
                latex5 += f"{dist_labels[dist]} & {fr*100:.0f} & {r['gain_mean']:.2f} & {r['gap_mean']:.2f} & {r['swaps_mean']:.1f} & {r['rounds_mean']:.1f} & {r['levels_before_mean']:.2f} & {r['levels_after_mean']:.2f} & {r['layer_gain_mean']:.2f} & {r['processes_before_mean']:.2f} & {r['processes_after_mean']:.2f} & {r['process_gain_mean']:.2f} \\\\\n"
    
    latex5 += "\\bottomrule\n"
    latex5 += "\\end{tabular}\n"
    latex5 += "\\end{table}\n"
    
    table5_file = os.path.join(output_dir, f'table5_complete_with_failures.tex')
    with open(table5_file, 'w') as f:
        f.write(latex5)
    print(f"Table 5 saved: {table5_file}")
    
    # ========================================================================
    # Also save data as CSV
    # ========================================================================
    csv_file = os.path.join(output_dir, f'complete_data.csv')
    results_df.to_csv(csv_file, index=False)
    print(f"CSV data saved: {csv_file}")
    
    return [table1_file, table2_file, table3_file, table4_file, table5_file]


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main function to run all experiments and generate outputs."""
    
    print("=" * 80)
    print("IMPACT-VCUBE-D COMPLETE ANALYSIS (with CI95)")
    print("=" * 80)
    
    # Create output directories
    directories = ['plots', 'tables', 'data']
    for d in directories:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"Created directory: {d}")
    
    # Run experiments
    results_df = run_all_experiments()
    
    # Save data
    data_file = os.path.join('data', f'results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
    results_df.to_csv(data_file, index=False)
    print(f"\nResults data saved: {data_file}")
    
    # Generate consolidated plots
    print("\n" + "=" * 80)
    print("GENERATING CONSOLIDATED PLOTS")
    print("=" * 80)
    plot_files = plot_consolidated_metrics(results_df, 'plots')
    
    # Plot 10: n=1024 with Zipf and Failures
    print("\n" + "=" * 80)
    print("GENERATING PLOT 10: n=1024 with Zipf and Failures")
    print("=" * 80)
    plot_n1024_zipf_with_failures(results_df, 'plots')
    
    # Generate LaTeX tables
    print("\n" + "=" * 80)
    print("GENERATING LATEX TABLES")
    print("=" * 80)
    table_files = generate_latex_tables(results_df, 'tables')
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETED!")
    print("=" * 80)
    print("\nOutput files:")
    print("  plots/        - Consolidated plots (PNG)")
    print("  tables/       - LaTeX tables (TEX)")
    print("  data/         - Results data (CSV)")
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    for fr in sorted(results_df['failure_rate'].unique()):
        df_fr = results_df[results_df['failure_rate'] == fr]
        print(f"\nFAILURE RATE: {fr*100:.0f}%")
        print("-" * 40)
        for dist in results_df['distribution'].unique():
            data = df_fr[df_fr['distribution'] == dist]
            if not data.empty:
                print(f"  {dist.upper()}:")
                print(f"    Avg Gain: {data['gain_mean'].mean():.2f}% (CI95: ±{data['gain_ci'].mean():.2f})")
                print(f"    Avg Layer Gain: {data['layer_gain_mean'].mean():.2f}% (CI95: ±{data['layer_gain_ci'].mean():.2f})")
                print(f"    Avg Process Gain: {data['process_gain_mean'].mean():.2f}% (CI95: ±{data['process_gain_ci'].mean():.2f})")
                print(f"    Avg Gap: {data['gap_mean'].mean():.2f}% (CI95: ±{data['gap_ci'].mean():.2f})")
                print(f"    Avg Swaps: {data['swaps_mean'].mean():.1f} (CI95: ±{data['swaps_ci'].mean():.1f})")
                print(f"    Avg Rounds: {data['rounds_mean'].mean():.1f} (CI95: ±{data['rounds_ci'].mean():.1f})")
    
    return results_df


if __name__ == "__main__":
    results_df = main()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import networkx as nx
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class BidRiggingDetector:
    """
    Comprehensive Bid Rigging Detection System
    
    Implements multiple detection algorithms:
    1. Variance Analysis
    2. Bid Rotation Detection
    3. Geographic Collusion Detection
    4. Price Correlation Analysis
    5. Bid Distribution Analysis
    6. Network Analysis
    7. Statistical Anomaly Detection
    """
    
    def __init__(self, bid_data_path, firm_info_path):
        """Initialize the detector with bid data and firm information"""
        self.bid_data = self._load_bid_data(bid_data_path)
        self.firm_info = self._load_firm_info(firm_info_path)
        self.detection_results = {}
        
    def _load_bid_data(self, path):
        """Load and preprocess bid data"""
        try:
            # Try different delimiters
            for delimiter in [';', ',', '\t']:
                try:
                    df = pd.read_csv(path, delimiter=delimiter)
                    if len(df.columns) > 3:  # Multiple firms per contract
                        break
                except:
                    continue
            
            # Reshape data to long format
            contracts = []
            for _, row in df.iterrows():
                contract_id = row.iloc[0]
                date = row.iloc[1]
                
                # Extract firm-bid pairs
                for i in range(2, len(row), 2):
                    if pd.notna(row.iloc[i]) and pd.notna(row.iloc[i+1]):
                        firm = row.iloc[i]
                        bid = row.iloc[i+1]
                        if firm and bid and str(bid).replace('.', '').replace(',', '').isdigit():
                            contracts.append({
                                'contract_id': contract_id,
                                'date': date,
                                'firm': firm,
                                'bid': float(str(bid).replace(',', ''))
                            })
            
            return pd.DataFrame(contracts)
        except Exception as e:
            print(f"Error loading bid data: {e}")
            return pd.DataFrame()
    
    def _load_firm_info(self, path):
        """Load firm information"""
        try:
            for delimiter in [';', ',', '\t']:
                try:
                    return pd.read_csv(path, delimiter=delimiter)
                except:
                    continue
            return pd.DataFrame()
        except Exception as e:
            print(f"Error loading firm info: {e}")
            return pd.DataFrame()
    
    def detect_variance_anomalies(self, threshold=0.05):
        """Detect contracts with unusually low bid variance (potential collusion)"""
        contract_stats = self.bid_data.groupby('contract_id')['bid'].agg(['count', 'mean', 'std', 'var'])
        contract_stats['cv'] = contract_stats['std'] / contract_stats['mean']  # Coefficient of variation
        
        # Identify contracts with suspiciously low variance
        suspicious_contracts = contract_stats[
            (contract_stats['count'] >= 3) &  # At least 3 bids
            (contract_stats['cv'] < threshold)  # Low coefficient of variation
        ]
        
        self.detection_results['variance_anomalies'] = {
            'suspicious_contracts': suspicious_contracts,
            'threshold': threshold,
            'total_suspicious': len(suspicious_contracts)
        }
        
        return suspicious_contracts
    
    def detect_bid_rotation(self, min_contracts=5):
        """Detect bid rotation patterns where firms take turns winning"""
        # Analyze winning patterns
        winners = self.bid_data.loc[self.bid_data.groupby('contract_id')['bid'].idxmin()]
        winner_counts = winners['firm'].value_counts()
        
        # Check for unusual rotation patterns
        total_contracts = len(winners)
        expected_wins = total_contracts / len(winner_counts)
        
        rotation_scores = {}
        for firm in winner_counts.index:
            actual_wins = winner_counts[firm]
            rotation_score = abs(actual_wins - expected_wins) / expected_wins
            rotation_scores[firm] = rotation_score
        
        # Firms with unusually high or low win rates
        suspicious_firms = {firm: score for firm, score in rotation_scores.items() 
                          if score > 0.5}  # 50% deviation from expected
        
        self.detection_results['bid_rotation'] = {
            'winner_counts': winner_counts,
            'expected_wins': expected_wins,
            'rotation_scores': rotation_scores,
            'suspicious_firms': suspicious_firms
        }
        
        return suspicious_firms
    
    def detect_geographic_collusion(self):
        """Detect collusion based on geographic proximity and bidding patterns"""
        if self.firm_info.empty:
            return {}
        
        # Merge firm info with bid data
        merged_data = self.bid_data.merge(self.firm_info, left_on='firm', right_on='Firm', how='left')
        
        # Analyze bidding patterns by zone
        zone_analysis = {}
        for zone in merged_data['Zone'].unique():
            if pd.isna(zone):
                continue
                
            zone_data = merged_data[merged_data['Zone'] == zone]
            zone_contracts = zone_data['contract_id'].unique()
            
            # Check if firms in same zone bid together frequently
            zone_firms = zone_data['firm'].unique()
            collusion_score = 0
            
            for contract_id in zone_contracts:
                contract_bids = zone_data[zone_data['contract_id'] == contract_id]
                if len(contract_bids) >= 2:  # Multiple firms from same zone
                    collusion_score += 1
            
            zone_analysis[zone] = {
                'firms': zone_firms,
                'contracts': zone_contracts,
                'collusion_score': collusion_score / len(zone_contracts) if zone_contracts else 0
            }
        
        # Identify zones with high collusion scores
        suspicious_zones = {zone: data for zone, data in zone_analysis.items() 
                          if data['collusion_score'] > 0.7}
        
        self.detection_results['geographic_collusion'] = {
            'zone_analysis': zone_analysis,
            'suspicious_zones': suspicious_zones
        }
        
        return suspicious_zones
    
    def detect_price_correlation(self, correlation_threshold=0.8):
        """Detect suspicious price correlations between firms"""
        # Create pivot table of bids by firm and contract
        bid_matrix = self.bid_data.pivot(index='contract_id', columns='firm', values='bid')
        
        # Calculate correlation matrix
        correlation_matrix = bid_matrix.corr()
        
        # Find high correlations (potential collusion)
        high_correlations = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                firm1 = correlation_matrix.columns[i]
                firm2 = correlation_matrix.columns[j]
                corr = correlation_matrix.iloc[i, j]
                
                if abs(corr) > correlation_threshold:
                    high_correlations.append({
                        'firm1': firm1,
                        'firm2': firm2,
                        'correlation': corr
                    })
        
        self.detection_results['price_correlation'] = {
            'correlation_matrix': correlation_matrix,
            'high_correlations': high_correlations,
            'threshold': correlation_threshold
        }
        
        return high_correlations
    
    def detect_bid_distribution_anomalies(self):
        """Detect anomalies in bid distributions"""
        # Analyze bid distributions by firm
        firm_bids = self.bid_data.groupby('firm')['bid'].agg(['count', 'mean', 'std', 'min', 'max'])
        
        # Detect firms with unusual bid patterns
        anomalies = {}
        
        for firm in firm_bids.index:
            firm_data = self.bid_data[self.bid_data['firm'] == firm]['bid']
            
            # Check for uniform distribution (suspicious)
            if len(firm_data) >= 10:
                # Kolmogorov-Smirnov test for uniform distribution
                min_bid, max_bid = firm_data.min(), firm_data.max()
                uniform_dist = stats.uniform(min_bid, max_bid - min_bid)
                ks_stat, p_value = stats.kstest(firm_data, uniform_dist.cdf)
                
                if p_value < 0.05:  # Reject uniform distribution hypothesis
                    anomalies[firm] = {
                        'test': 'KS_test',
                        'p_value': p_value,
                        'ks_statistic': ks_stat,
                        'interpretation': 'Non-uniform distribution detected'
                    }
        
        self.detection_results['bid_distribution_anomalies'] = {
            'firm_bids': firm_bids,
            'anomalies': anomalies
        }
        
        return anomalies
    
    def detect_network_collusion(self, min_interactions=3):
        """Detect collusion using network analysis of firm interactions"""
        # Create network of firm interactions
        G = nx.Graph()
        
        # Add nodes (firms)
        firms = self.bid_data['firm'].unique()
        G.add_nodes_from(firms)
        
        # Add edges based on bidding together
        for contract_id in self.bid_data['contract_id'].unique():
            contract_firms = self.bid_data[self.bid_data['contract_id'] == contract_id]['firm'].unique()
            
            # Add edges between all firms that bid on the same contract
            for i in range(len(contract_firms)):
                for j in range(i+1, len(contract_firms)):
                    if G.has_edge(contract_firms[i], contract_firms[j]):
                        G[contract_firms[i]][contract_firms[j]]['weight'] += 1
                    else:
                        G.add_edge(contract_firms[i], contract_firms[j], weight=1)
        
        # Analyze network properties
        suspicious_clusters = []
        
        # Find communities/clusters
        communities = list(nx.community.greedy_modularity_communities(G))
        
        for community in communities:
            if len(community) >= 2:  # At least 2 firms
                # Calculate average edge weight within community
                avg_weight = np.mean([G[u][v]['weight'] 
                                    for u, v in nx.edges(G, community)])
                
                if avg_weight > min_interactions:
                    suspicious_clusters.append({
                        'firms': list(community),
                        'avg_interactions': avg_weight,
                        'size': len(community)
                    })
        
        # Calculate centrality measures
        centrality = nx.degree_centrality(G)
        betweenness = nx.betweenness_centrality(G)
        
        self.detection_results['network_collusion'] = {
            'graph': G,
            'communities': communities,
            'suspicious_clusters': suspicious_clusters,
            'centrality': centrality,
            'betweenness': betweenness
        }
        
        return suspicious_clusters
    
    def detect_statistical_anomalies(self, z_threshold=2.5):
        """Detect statistical anomalies using z-scores and other methods"""
        # Calculate z-scores for bids
        self.bid_data['bid_zscore'] = stats.zscore(self.bid_data['bid'])
        
        # Find outliers
        outliers = self.bid_data[abs(self.bid_data['bid_zscore']) > z_threshold]
        
        # Analyze bid timing patterns (if dates are available)
        timing_anomalies = {}
        if 'date' in self.bid_data.columns:
            try:
                # Convert dates and analyze patterns
                self.bid_data['date_parsed'] = pd.to_datetime(self.bid_data['date'], errors='coerce')
                self.bid_data = self.bid_data.dropna(subset=['date_parsed'])
                
                # Check for unusual bidding timing
                for firm in self.bid_data['firm'].unique():
                    firm_data = self.bid_data[self.bid_data['firm'] == firm]
                    if len(firm_data) >= 5:
                        # Check for very regular bidding intervals
                        dates = firm_data['date_parsed'].sort_values()
                        intervals = (dates.diff().dt.days).dropna()
                        
                        if len(intervals) > 0:
                            interval_std = intervals.std()
                            if interval_std < 2:  # Very regular intervals
                                timing_anomalies[firm] = {
                                    'avg_interval': intervals.mean(),
                                    'std_interval': interval_std,
                                    'regularity_score': 1 / (1 + interval_std)
                                }
            except:
                pass
        
        self.detection_results['statistical_anomalies'] = {
            'outliers': outliers,
            'timing_anomalies': timing_anomalies,
            'z_threshold': z_threshold
        }
        
        return {'outliers': outliers, 'timing_anomalies': timing_anomalies}
    
    def run_full_analysis(self):
        """Run all detection algorithms"""
        print("Running comprehensive bid rigging detection analysis...")
        
        results = {}
        
        # Run all detection methods
        results['variance'] = self.detect_variance_anomalies()
        results['rotation'] = self.detect_bid_rotation()
        results['geographic'] = self.detect_geographic_collusion()
        results['correlation'] = self.detect_price_correlation()
        results['distribution'] = self.detect_bid_distribution_anomalies()
        results['network'] = self.detect_network_collusion()
        results['statistical'] = self.detect_statistical_anomalies()
        
        # Calculate overall risk scores
        risk_scores = self._calculate_risk_scores(results)
        results['risk_scores'] = risk_scores
        
        print("Analysis complete!")
        return results
    
    def _calculate_risk_scores(self, results):
        """Calculate overall risk scores for contracts and firms"""
        # Contract risk scores
        contract_risk = {}
        
        for contract_id in self.bid_data['contract_id'].unique():
            risk_score = 0
            contract_data = self.bid_data[self.bid_data['contract_id'] == contract_id]
            
            # Variance risk
            if 'variance_anomalies' in self.detection_results:
                if contract_id in self.detection_results['variance_anomalies']['suspicious_contracts'].index:
                    risk_score += 25
            
            # Number of bidders risk
            if len(contract_data) < 3:
                risk_score += 20
            elif len(contract_data) < 5:
                risk_score += 10
            
            # Bid spread risk
            bid_range = contract_data['bid'].max() - contract_data['bid'].min()
            bid_mean = contract_data['bid'].mean()
            if bid_range / bid_mean < 0.1:  # Very small spread
                risk_score += 30
            
            contract_risk[contract_id] = min(risk_score, 100)
        
        # Firm risk scores
        firm_risk = {}
        for firm in self.bid_data['firm'].unique():
            risk_score = 0
            firm_data = self.bid_data[self.bid_data['firm'] == firm]
            
            # Rotation risk
            if 'rotation' in self.detection_results:
                if firm in self.detection_results['rotation']['suspicious_firms']:
                    risk_score += 30
            
            # Geographic risk
            if 'geographic' in self.detection_results:
                for zone, data in self.detection_results['geographic']['suspicious_zones'].items():
                    if firm in data['firms']:
                        risk_score += 20
            
            # Correlation risk
            if 'correlation' in self.detection_results:
                for corr in self.detection_results['correlation']['high_correlations']:
                    if firm in [corr['firm1'], corr['firm2']]:
                        risk_score += 25
            
            firm_risk[firm] = min(risk_score, 100)
        
        return {
            'contract_risk': contract_risk,
            'firm_risk': firm_risk
        }
    
    def generate_report(self, output_path=None):
        """Generate comprehensive detection report"""
        if not self.detection_results:
            print("No detection results available. Run analysis first.")
            return
        
        report = []
        report.append("=" * 60)
        report.append("BID RIGGING DETECTION REPORT")
        report.append("=" * 60)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total contracts analyzed: {len(self.bid_data['contract_id'].unique())}")
        report.append(f"Total firms analyzed: {len(self.bid_data['firm'].unique())}")
        report.append("")
        
        # Summary of findings
        total_suspicious = 0
        for method, results in self.detection_results.items():
            if isinstance(results, dict) and 'suspicious' in str(results).lower():
                count = 0
                for key, value in results.items():
                    if 'suspicious' in key.lower():
                        if isinstance(value, dict):
                            count += len(value)
                        elif isinstance(value, list):
                            count += len(value)
                        elif isinstance(value, pd.DataFrame):
                            count += len(value)
                total_suspicious += count
        
        report.append(f"TOTAL SUSPICIOUS INDICATORS: {total_suspicious}")
        report.append("")
        
        # Detailed findings by method
        for method, results in self.detection_results.items():
            report.append(f"{method.upper().replace('_', ' ')}:")
            report.append("-" * 40)
            
            if method == 'variance_anomalies':
                if 'total_suspicious' in results:
                    report.append(f"Suspicious contracts: {results['total_suspicious']}")
                    if results['total_suspicious'] > 0:
                        report.append("Top suspicious contracts:")
                        for contract_id in results['suspicious_contracts'].head(5).index:
                            report.append(f"  Contract {contract_id}: CV = {results['suspicious_contracts'].loc[contract_id, 'cv']:.4f}")
            
            elif method == 'bid_rotation':
                if 'suspicious_firms' in results:
                    report.append(f"Suspicious firms: {len(results['suspicious_firms'])}")
                    for firm, score in list(results['suspicious_firms'].items())[:5]:
                        report.append(f"  {firm}: rotation score = {score:.3f}")
            
            elif method == 'geographic_collusion':
                if 'suspicious_zones' in results:
                    report.append(f"Suspicious zones: {len(results['suspicious_zones'])}")
                    for zone, data in results['suspicious_zones'].items():
                        report.append(f"  {zone}: collusion score = {data['collusion_score']:.3f}")
            
            elif method == 'price_correlation':
                if 'high_correlations' in results:
                    report.append(f"High correlations: {len(results['high_correlations'])}")
                    for corr in results['high_correlations'][:5]:
                        report.append(f"  {corr['firm1']} - {corr['firm2']}: {corr['correlation']:.3f}")
            
            elif method == 'network_collusion':
                if 'suspicious_clusters' in results:
                    report.append(f"Suspicious clusters: {len(results['suspicious_clusters'])}")
                    for cluster in results['suspicious_clusters'][:3]:
                        report.append(f"  Cluster size {cluster['size']}: {', '.join(cluster['firms'][:3])}")
            
            elif method == 'risk_scores':
                if 'contract_risk' in results:
                    high_risk_contracts = {k: v for k, v in results['contract_risk'].items() if v > 50}
                    report.append(f"High-risk contracts (>50): {len(high_risk_contracts)}")
                    for contract, risk in sorted(high_risk_contracts.items(), key=lambda x: x[1], reverse=True)[:5]:
                        report.append(f"  Contract {contract}: risk = {risk}")
                
                if 'firm_risk' in results:
                    high_risk_firms = {k: v for k, v in results['firm_risk'].items() if v > 50}
                    report.append(f"High-risk firms (>50): {len(high_risk_firms)}")
                    for firm, risk in sorted(high_risk_firms.items(), key=lambda x: x[1], reverse=True)[:5]:
                        report.append(f"  {firm}: risk = {risk}")
            
            report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS:")
        report.append("-" * 40)
        
        if total_suspicious > 10:
            report.append("HIGH RISK: Immediate investigation recommended")
            report.append("- Review all contracts with risk scores > 70")
            report.append("- Investigate firms with multiple suspicious indicators")
            report.append("- Consider implementing stricter bidding requirements")
        elif total_suspicious > 5:
            report.append("MEDIUM RISK: Enhanced monitoring recommended")
            report.append("- Monitor high-risk contracts and firms")
            report.append("- Implement additional verification procedures")
            report.append("- Review bidding patterns quarterly")
        else:
            report.append("LOW RISK: Standard monitoring sufficient")
            report.append("- Continue regular oversight")
            report.append("- Monitor for emerging patterns")
        
        report_text = "\n".join(report)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            print(f"Report saved to {output_path}")
        
        return report_text
    
    def plot_detection_results(self, save_path=None):
        """Create visualizations of detection results"""
        if not self.detection_results:
            print("No detection results available. Run analysis first.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Bid Rigging Detection Analysis Results', fontsize=16)
        
        # 1. Variance analysis
        if 'variance_anomalies' in self.detection_results:
            ax = axes[0, 0]
            contract_stats = self.bid_data.groupby('contract_id')['bid'].agg(['count', 'std', 'mean'])
            contract_stats['cv'] = contract_stats['std'] / contract_stats['mean']
            ax.scatter(contract_stats['count'], contract_stats['cv'], alpha=0.6)
            ax.axhline(y=0.05, color='red', linestyle='--', label='Threshold')
            ax.set_xlabel('Number of Bids')
            ax.set_ylabel('Coefficient of Variation')
            ax.set_title('Bid Variance Analysis')
            ax.legend()
        
        # 2. Winner distribution
        if 'bid_rotation' in self.detection_results:
            ax = axes[0, 1]
            winners = self.bid_data.loc[self.bid_data.groupby('contract_id')['bid'].idxmin()]
            winner_counts = winners['firm'].value_counts()
            ax.bar(range(len(winner_counts)), winner_counts.values)
            ax.set_xticks(range(len(winner_counts)))
            ax.set_xticklabels(winner_counts.index, rotation=45)
            ax.set_ylabel('Number of Wins')
            ax.set_title('Contract Win Distribution')
        
        # 3. Geographic analysis
        if 'geographic_collusion' in self.detection_results:
            ax = axes[0, 2]
            zones = list(self.detection_results['geographic_collusion']['zone_analysis'].keys())
            collusion_scores = [self.detection_results['geographic_collusion']['zone_analysis'][z]['collusion_score'] 
                              for z in zones]
            ax.bar(range(len(zones)), collusion_scores)
            ax.set_xticks(range(len(zones)))
            ax.set_xticklabels(zones, rotation=45)
            ax.set_ylabel('Collusion Score')
            ax.set_title('Geographic Collusion Analysis')
        
        # 4. Price correlation heatmap
        if 'price_correlation' in self.detection_results:
            ax = axes[1, 0]
            corr_matrix = self.detection_results['price_correlation']['correlation_matrix']
            im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
            ax.set_xticks(range(len(corr_matrix.columns)))
            ax.set_yticks(range(len(corr_matrix.columns)))
            ax.set_xticklabels(corr_matrix.columns, rotation=45)
            ax.set_yticklabels(corr_matrix.columns)
            ax.set_title('Firm Price Correlations')
            plt.colorbar(im, ax=ax)
        
        # 5. Risk score distribution
        if 'risk_scores' in self.detection_results:
            ax = axes[1, 1]
            contract_risks = list(self.detection_results['risk_scores']['contract_risk'].values())
            ax.hist(contract_risks, bins=20, alpha=0.7, edgecolor='black')
            ax.axvline(x=50, color='red', linestyle='--', label='High Risk Threshold')
            ax.set_xlabel('Risk Score')
            ax.set_ylabel('Number of Contracts')
            ax.set_title('Contract Risk Distribution')
            ax.legend()
        
        # 6. Network visualization
        if 'network_collusion' in self.detection_results:
            ax = axes[1, 2]
            G = self.detection_results['network_collusion']['graph']
            pos = nx.spring_layout(G)
            nx.draw(G, pos, ax=ax, with_labels=True, node_color='lightblue', 
                   node_size=1000, font_size=8)
            ax.set_title('Firm Interaction Network')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()

# Example usage
if __name__ == "__main__":
    # Initialize detector
    detector = BidRiggingDetector('Bid data.csv', 'Firm information.csv')
    
    # Run full analysis
    results = detector.run_full_analysis()
    
    # Generate report
    report = detector.generate_report('bid_rigging_report.txt')
    print(report)
    
    # Create visualizations
    detector.plot_detection_results('detection_results.png')
"""
Bid rigging detection algorithms for identifying suspicious patterns
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session
from database import SessionLocal
from models import Contract, Firm, Bid, Alert, AnalysisResult
import networkx as nx
from datetime import datetime, timedelta
import json
from typing import List, Dict, Tuple, Optional

class BidRiggingDetector:
    """Main class for detecting bid rigging patterns"""
    
    def __init__(self):
        self.db = SessionLocal()
        self.detection_methods = {
            'price_clustering': self.detect_price_clustering,
            'bid_rotation': self.detect_bid_rotation, 
            'statistical_outliers': self.detect_statistical_outliers,
            'bid_suppression': self.detect_bid_suppression,
            'geographic_patterns': self.detect_geographic_patterns,
            'temporal_patterns': self.detect_temporal_patterns,
            'network_analysis': self.detect_network_patterns,
            'price_escalation': self.detect_price_escalation,
            'complementary_bidding': self.detect_complementary_bidding
        }
    
    def run_detection(self, analysis_types: List[str] = ["all"], 
                     contract_ids: Optional[List[int]] = None,
                     firm_ids: Optional[List[int]] = None,
                     date_from: Optional[datetime] = None,
                     date_to: Optional[datetime] = None,
                     zone: Optional[str] = None) -> Dict:
        """Run bid rigging detection algorithms"""
        
        if "all" in analysis_types:
            analysis_types = list(self.detection_methods.keys())
        
        results = {
            'total_contracts_analyzed': 0,
            'total_bids_analyzed': 0,
            'alerts_generated': 0,
            'risk_scores': {},
            'summary': {},
            'analysis_results': {}
        }
        
        # Get filtered data
        bid_data = self._get_filtered_bid_data(contract_ids, firm_ids, date_from, date_to, zone)
        
        if bid_data.empty:
            return results
        
        results['total_contracts_analyzed'] = bid_data['contract_id'].nunique()
        results['total_bids_analyzed'] = len(bid_data)
        
        # Run each detection method
        for analysis_type in analysis_types:
            if analysis_type in self.detection_methods:
                try:
                    method_results = self.detection_methods[analysis_type](bid_data)
                    results['analysis_results'][analysis_type] = method_results
                    
                    # Generate alerts from results
                    alerts_count = self._generate_alerts_from_results(analysis_type, method_results)
                    results['alerts_generated'] += alerts_count
                    
                except Exception as e:
                    print(f"Error in {analysis_type}: {e}")
                    results['analysis_results'][analysis_type] = {'error': str(e)}
        
        # Calculate overall risk scores
        results['risk_scores'] = self._calculate_risk_scores(results['analysis_results'])
        results['summary'] = self._generate_summary(results)
        
        return results
    
    def _get_filtered_bid_data(self, contract_ids=None, firm_ids=None, 
                              date_from=None, date_to=None, zone=None) -> pd.DataFrame:
        """Get filtered bid data for analysis"""
        
        query = """
        SELECT 
            b.id as bid_id,
            b.contract_id,
            b.firm_id,
            b.bid_amount,
            b.submission_time,
            b.is_winning_bid,
            b.bid_rank,
            b.price_ratio_to_min,
            c.contract_number,
            c.date as contract_date,
            c.zone as contract_zone,
            c.estimated_value,
            f.name as firm_name,
            f.zone as firm_zone,
            f.firm_type
        FROM bids b
        JOIN contracts c ON b.contract_id = c.id
        JOIN firms f ON b.firm_id = f.id
        WHERE 1=1
        """
        
        params = {}
        
        if contract_ids:
            placeholders = ','.join([':contract_id_%d' % i for i in range(len(contract_ids))])
            query += f" AND b.contract_id IN ({placeholders})"
            for i, cid in enumerate(contract_ids):
                params[f'contract_id_{i}'] = cid
        
        if firm_ids:
            placeholders = ','.join([':firm_id_%d' % i for i in range(len(firm_ids))])
            query += f" AND b.firm_id IN ({placeholders})"
            for i, fid in enumerate(firm_ids):
                params[f'firm_id_{i}'] = fid
        
        if date_from:
            query += " AND c.date >= :date_from"
            params['date_from'] = date_from
        
        if date_to:
            query += " AND c.date <= :date_to"
            params['date_to'] = date_to
        
        if zone:
            query += " AND c.zone = :zone"
            params['zone'] = zone
        
        query += " ORDER BY c.date, c.contract_number"
        
        return pd.read_sql(query, self.db.bind, params=params)
    
    def detect_price_clustering(self, bid_data: pd.DataFrame) -> Dict:
        """Detect price clustering patterns that may indicate collusion"""
        results = {
            'suspicious_contracts': [],
            'clustering_score': 0.0,
            'total_contracts_analyzed': 0,
            'method': 'price_clustering'
        }
        
        suspicious_contracts = []
        
        # Group by contract
        for contract_id, contract_bids in bid_data.groupby('contract_id'):
            if len(contract_bids) < 3:  # Need at least 3 bids
                continue
            
            results['total_contracts_analyzed'] += 1
            
            bid_amounts = contract_bids['bid_amount'].values
            
            # Check for tight clustering using coefficient of variation
            cv = np.std(bid_amounts) / np.mean(bid_amounts)
            
            # Check for round number bidding
            round_numbers = sum(1 for amount in bid_amounts if amount % 10 == 0 or amount % 5 == 0)
            round_number_ratio = round_numbers / len(bid_amounts)
            
            # Check for similar price increments
            sorted_bids = np.sort(bid_amounts)
            if len(sorted_bids) > 1:
                increments = np.diff(sorted_bids)
                increment_cv = np.std(increments) / np.mean(increments) if np.mean(increments) > 0 else 1
            else:
                increment_cv = 1
            
            # Suspicious if:
            # 1. Low coefficient of variation (prices too similar)
            # 2. High proportion of round numbers
            # 3. Regular price increments
            risk_score = 0
            
            if cv < 0.05:  # Very tight clustering
                risk_score += 40
            elif cv < 0.1:  # Moderate clustering
                risk_score += 20
            
            if round_number_ratio > 0.7:  # Most bids are round numbers
                risk_score += 30
            
            if increment_cv < 0.3:  # Regular increments
                risk_score += 30
            
            if risk_score >= 50:  # Threshold for suspicion
                suspicious_contracts.append({
                    'contract_id': contract_id,
                    'contract_number': contract_bids.iloc[0]['contract_number'],
                    'zone': contract_bids.iloc[0]['contract_zone'],
                    'coefficient_variation': cv,
                    'round_number_ratio': round_number_ratio,
                    'increment_cv': increment_cv,
                    'risk_score': risk_score,
                    'bid_amounts': bid_amounts.tolist(),
                    'firm_names': contract_bids['firm_name'].tolist()
                })
        
        results['suspicious_contracts'] = suspicious_contracts
        results['clustering_score'] = len(suspicious_contracts) / max(results['total_contracts_analyzed'], 1)
        
        return results
    
    def detect_bid_rotation(self, bid_data: pd.DataFrame) -> Dict:
        """Detect bid rotation patterns where firms take turns winning"""
        results = {
            'suspicious_patterns': [],
            'rotation_score': 0.0,
            'total_firms_analyzed': 0,
            'method': 'bid_rotation'
        }
        
        # Group by firm and analyze winning patterns
        firm_wins = bid_data[bid_data['is_winning_bid'] == True].groupby('firm_id')
        
        if len(firm_wins) < 2:
            return results
        
        # Analyze temporal patterns of wins
        for firm_id, wins in firm_wins:
            firm_name = wins.iloc[0]['firm_name']
            win_dates = pd.to_datetime(wins['contract_date']).sort_values()
            
            if len(win_dates) < 2:
                continue
            
            # Check for regular intervals between wins
            intervals = win_dates.diff().dropna()
            
            if len(intervals) > 1:
                # Check for regular patterns
                interval_days = intervals.dt.days
                interval_std = np.std(interval_days)
                interval_mean = np.mean(interval_days)
                
                # Regular if standard deviation is low relative to mean
                regularity_score = 1 - (interval_std / interval_mean) if interval_mean > 0 else 0
                
                if regularity_score > 0.7:  # High regularity indicates potential rotation
                    results['suspicious_patterns'].append({
                        'firm_id': firm_id,
                        'firm_name': firm_name,
                        'win_count': len(win_dates),
                        'avg_interval_days': interval_mean,
                        'regularity_score': regularity_score,
                        'win_dates': win_dates.dt.strftime('%Y-%m-%d').tolist()
                    })
        
        results['total_firms_analyzed'] = len(firm_wins)
        results['rotation_score'] = len(results['suspicious_patterns']) / max(results['total_firms_analyzed'], 1)
        
        return results
    
    def detect_statistical_outliers(self, bid_data: pd.DataFrame) -> Dict:
        """Detect statistical outliers in bidding patterns"""
        results = {
            'outlier_contracts': [],
            'outlier_firms': [],
            'anomaly_score': 0.0,
            'method': 'statistical_outliers'
        }
        
        if len(bid_data) < 10:  # Need sufficient data
            return results
        
        # Prepare features for anomaly detection
        features = []
        contract_info = []
        
        for contract_id, contract_bids in bid_data.groupby('contract_id'):
            if len(contract_bids) < 2:
                continue
            
            bid_amounts = contract_bids['bid_amount'].values
            
            # Calculate features
            feature_vector = [
                np.mean(bid_amounts),
                np.std(bid_amounts),
                np.min(bid_amounts),
                np.max(bid_amounts),
                len(bid_amounts),
                np.std(bid_amounts) / np.mean(bid_amounts),  # CV
                (np.max(bid_amounts) - np.min(bid_amounts)) / np.mean(bid_amounts),  # Range ratio
            ]
            
            features.append(feature_vector)
            contract_info.append({
                'contract_id': contract_id,
                'contract_number': contract_bids.iloc[0]['contract_number'],
                'zone': contract_bids.iloc[0]['contract_zone']
            })
        
        if len(features) < 5:  # Need minimum data for anomaly detection
            return results
        
        # Use Isolation Forest for anomaly detection
        features_array = np.array(features)
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features_array)
        
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        outlier_labels = iso_forest.fit_predict(features_scaled)
        outlier_scores = iso_forest.score_samples(features_scaled)
        
        # Identify outliers
        for i, (label, score) in enumerate(zip(outlier_labels, outlier_scores)):
            if label == -1:  # Outlier
                contract_info[i]['anomaly_score'] = -score  # Convert to positive score
                results['outlier_contracts'].append(contract_info[i])
        
        results['anomaly_score'] = len(results['outlier_contracts']) / len(features)
        
        return results
    
    def detect_bid_suppression(self, bid_data: pd.DataFrame) -> Dict:
        """Detect bid suppression (unusually low number of bidders)"""
        results = {
            'suppressed_contracts': [],
            'suppression_score': 0.0,
            'avg_bidders_per_contract': 0.0,
            'method': 'bid_suppression'
        }
        
        # Calculate bidders per contract
        bidders_per_contract = bid_data.groupby('contract_id').size()
        avg_bidders = bidders_per_contract.mean()
        std_bidders = bidders_per_contract.std()
        
        results['avg_bidders_per_contract'] = avg_bidders
        
        # Identify contracts with unusually few bidders
        threshold = max(2, avg_bidders - 1.5 * std_bidders)
        
        for contract_id, contract_bids in bid_data.groupby('contract_id'):
            num_bidders = len(contract_bids)
            
            if num_bidders < threshold:
                results['suppressed_contracts'].append({
                    'contract_id': contract_id,
                    'contract_number': contract_bids.iloc[0]['contract_number'],
                    'zone': contract_bids.iloc[0]['contract_zone'],
                    'num_bidders': num_bidders,
                    'expected_range': f"{threshold:.1f}-{avg_bidders + std_bidders:.1f}",
                    'suppression_severity': (threshold - num_bidders) / threshold
                })
        
        results['suppression_score'] = len(results['suppressed_contracts']) / len(bidders_per_contract)
        
        return results
    
    def detect_geographic_patterns(self, bid_data: pd.DataFrame) -> Dict:
        """Detect geographic market allocation patterns"""
        results = {
            'zone_patterns': [],
            'firm_dominance': [],
            'geographic_score': 0.0,
            'method': 'geographic_patterns'
        }
        
        # Analyze firm dominance by zone
        zone_wins = bid_data[bid_data['is_winning_bid'] == True].groupby(['contract_zone', 'firm_id']).size()
        
        for zone in bid_data['contract_zone'].unique():
            zone_data = bid_data[bid_data['contract_zone'] == zone]
            zone_contracts = zone_data['contract_id'].nunique()
            
            if zone_contracts < 3:  # Need sufficient data
                continue
            
            # Calculate market share for each firm in this zone
            firm_wins = zone_data[zone_data['is_winning_bid'] == True].groupby('firm_id').size()
            
            if len(firm_wins) == 0:
                continue
            
            total_wins = firm_wins.sum()
            market_shares = firm_wins / total_wins
            
            # Check for dominance (one firm winning most contracts)
            max_share = market_shares.max()
            dominant_firm_id = market_shares.idxmax()
            dominant_firm_name = zone_data[zone_data['firm_id'] == dominant_firm_id].iloc[0]['firm_name']
            
            if max_share > 0.6:  # More than 60% market share
                results['zone_patterns'].append({
                    'zone': zone,
                    'dominant_firm_id': dominant_firm_id,
                    'dominant_firm_name': dominant_firm_name,
                    'market_share': max_share,
                    'total_contracts': zone_contracts,
                    'wins': firm_wins[dominant_firm_id]
                })
        
        results['geographic_score'] = len(results['zone_patterns']) / max(bid_data['contract_zone'].nunique(), 1)
        
        return results
    
    def detect_temporal_patterns(self, bid_data: pd.DataFrame) -> Dict:
        """Detect temporal patterns in bidding behavior"""
        results = {
            'temporal_anomalies': [],
            'seasonal_patterns': [],
            'temporal_score': 0.0,
            'method': 'temporal_patterns'
        }
        
        # Convert dates and analyze temporal trends
        bid_data_temp = bid_data.copy()
        bid_data_temp['contract_date'] = pd.to_datetime(bid_data_temp['contract_date'])
        bid_data_temp['month'] = bid_data_temp['contract_date'].dt.month
        bid_data_temp['day_of_week'] = bid_data_temp['contract_date'].dt.dayofweek
        
        # Analyze bid amounts over time
        monthly_stats = bid_data_temp.groupby('month')['bid_amount'].agg(['mean', 'std', 'count'])
        
        # Look for unusual patterns in monthly data
        if len(monthly_stats) > 3:
            monthly_means = monthly_stats['mean']
            overall_mean = monthly_means.mean()
            overall_std = monthly_means.std()
            
            for month, stats in monthly_stats.iterrows():
                if abs(stats['mean'] - overall_mean) > 2 * overall_std:
                    results['temporal_anomalies'].append({
                        'month': month,
                        'avg_bid': stats['mean'],
                        'deviation_factor': abs(stats['mean'] - overall_mean) / overall_std,
                        'contract_count': stats['count']
                    })
        
        results['temporal_score'] = len(results['temporal_anomalies']) / 12  # 12 months
        
        return results
    
    def detect_network_patterns(self, bid_data: pd.DataFrame) -> Dict:
        """Detect network patterns between firms"""
        results = {
            'firm_clusters': [],
            'network_metrics': {},
            'network_score': 0.0,
            'method': 'network_analysis'
        }
        
        # Create firm co-bidding network
        G = nx.Graph()
        
        # Add nodes (firms)
        firms = bid_data['firm_id'].unique()
        G.add_nodes_from(firms)
        
        # Add edges based on co-bidding frequency
        for contract_id, contract_bids in bid_data.groupby('contract_id'):
            contract_firms = contract_bids['firm_id'].tolist()
            
            # Create edges between all pairs of firms in same contract
            for i in range(len(contract_firms)):
                for j in range(i + 1, len(contract_firms)):
                    firm1, firm2 = contract_firms[i], contract_firms[j]
                    if G.has_edge(firm1, firm2):
                        G[firm1][firm2]['weight'] += 1
                    else:
                        G.add_edge(firm1, firm2, weight=1)
        
        # Calculate network metrics
        if len(G.nodes()) > 1:
            try:
                density = nx.density(G)
                avg_clustering = nx.average_clustering(G)
                
                results['network_metrics'] = {
                    'density': density,
                    'avg_clustering': avg_clustering,
                    'num_firms': len(G.nodes()),
                    'num_connections': len(G.edges())
                }
                
                # High clustering might indicate collusive groups
                results['network_score'] = avg_clustering
                
            except:
                results['network_score'] = 0.0
        
        return results
    
    def detect_price_escalation(self, bid_data: pd.DataFrame) -> Dict:
        """Detect unusual price escalation patterns"""
        results = {
            'escalation_patterns': [],
            'escalation_score': 0.0,
            'method': 'price_escalation'
        }
        
        # Sort by date and analyze price trends
        bid_data_sorted = bid_data.sort_values('contract_date')
        
        # Calculate rolling averages of winning bids
        winning_bids = bid_data_sorted[bid_data_sorted['is_winning_bid'] == True]
        
        if len(winning_bids) < 5:
            return results
        
        # Calculate price escalation rate
        winning_bids['price_change'] = winning_bids['bid_amount'].pct_change()
        
        # Look for sudden price jumps
        escalation_threshold = 0.2  # 20% increase
        
        escalations = winning_bids[winning_bids['price_change'] > escalation_threshold]
        
        for _, escalation in escalations.iterrows():
            results['escalation_patterns'].append({
                'contract_id': escalation['contract_id'],
                'contract_number': escalation['contract_number'],
                'price_increase': escalation['price_change'],
                'winning_bid': escalation['bid_amount'],
                'firm_name': escalation['firm_name'],
                'date': escalation['contract_date'].strftime('%Y-%m-%d') if pd.notnull(escalation['contract_date']) else 'Unknown'
            })
        
        results['escalation_score'] = len(results['escalation_patterns']) / len(winning_bids)
        
        return results
    
    def detect_complementary_bidding(self, bid_data: pd.DataFrame) -> Dict:
        """Detect complementary bidding (cover bids)"""
        results = {
            'complementary_patterns': [],
            'complementary_score': 0.0,
            'method': 'complementary_bidding'
        }
        
        # Look for patterns where non-winning bids are consistently higher
        for contract_id, contract_bids in bid_data.groupby('contract_id'):
            if len(contract_bids) < 3:
                continue
            
            sorted_bids = contract_bids.sort_values('bid_amount')
            winning_bid = sorted_bids.iloc[0]['bid_amount']
            
            # Check if other bids are suspiciously higher
            other_bids = sorted_bids.iloc[1:]['bid_amount']
            
            if len(other_bids) > 0:
                # Calculate ratios to winning bid
                ratios = other_bids / winning_bid
                
                # Look for consistent patterns (e.g., all bids 10-15% higher)
                if len(ratios) >= 2:
                    ratio_std = ratios.std()
                    ratio_mean = ratios.mean()
                    
                    # Suspicious if ratios are similar (low standard deviation) and above threshold
                    if ratio_std < 0.05 and ratio_mean > 1.05:
                        results['complementary_patterns'].append({
                            'contract_id': contract_id,
                            'contract_number': contract_bids.iloc[0]['contract_number'],
                            'winning_bid': winning_bid,
                            'avg_ratio': ratio_mean,
                            'ratio_consistency': 1 - ratio_std,
                            'num_cover_bids': len(other_bids)
                        })
        
        total_contracts = bid_data['contract_id'].nunique()
        results['complementary_score'] = len(results['complementary_patterns']) / max(total_contracts, 1)
        
        return results
    
    def _generate_alerts_from_results(self, analysis_type: str, method_results: Dict) -> int:
        """Generate alerts based on detection results"""
        alerts_count = 0
        
        try:
            # Price clustering alerts
            if analysis_type == 'price_clustering':
                for contract in method_results.get('suspicious_contracts', []):
                    if contract['risk_score'] >= 70:
                        severity = 'high'
                    elif contract['risk_score'] >= 50:
                        severity = 'medium'
                    else:
                        continue
                    
                    alert = Alert(
                        contract_id=contract['contract_id'],
                        alert_type='price_clustering',
                        severity=severity,
                        description=f"Price clustering detected in contract {contract['contract_number']} with CV={contract['coefficient_variation']:.4f}",
                        confidence_score=contract['risk_score'] / 100.0
                    )
                    self.db.add(alert)
                    alerts_count += 1
            
            # Bid rotation alerts
            elif analysis_type == 'bid_rotation':
                for pattern in method_results.get('suspicious_patterns', []):
                    if pattern['regularity_score'] >= 0.8:
                        severity = 'high'
                    elif pattern['regularity_score'] >= 0.7:
                        severity = 'medium'
                    else:
                        continue
                    
                    # Get a recent contract for this firm
                    recent_contract = self.db.query(Bid).filter(
                        Bid.firm_id == pattern['firm_id']
                    ).join(Contract).order_by(Contract.date.desc()).first()
                    
                    if recent_contract:
                        alert = Alert(
                            contract_id=recent_contract.contract_id,
                            alert_type='bid_rotation',
                            severity=severity,
                            description=f"Bid rotation pattern detected for firm {pattern['firm_name']} with regularity score {pattern['regularity_score']:.3f}",
                            confidence_score=pattern['regularity_score']
                        )
                        self.db.add(alert)
                        alerts_count += 1
            
            # Add similar logic for other alert types...
            
            self.db.commit()
            
        except Exception as e:
            print(f"Error generating alerts for {analysis_type}: {e}")
            self.db.rollback()
        
        return alerts_count
    
    def _calculate_risk_scores(self, analysis_results: Dict) -> Dict:
        """Calculate overall risk scores from analysis results"""
        risk_scores = {}
        
        # Weight different detection methods
        method_weights = {
            'price_clustering': 0.25,
            'bid_rotation': 0.20,
            'statistical_outliers': 0.15,
            'bid_suppression': 0.10,
            'geographic_patterns': 0.10,
            'temporal_patterns': 0.05,
            'network_analysis': 0.10,
            'price_escalation': 0.05
        }
        
        overall_risk = 0.0
        total_weight = 0.0
        
        for method, results in analysis_results.items():
            if method in method_weights and 'error' not in results:
                # Extract score based on method type
                if method == 'price_clustering':
                    score = results.get('clustering_score', 0.0)
                elif method == 'bid_rotation':
                    score = results.get('rotation_score', 0.0)
                elif method == 'statistical_outliers':
                    score = results.get('anomaly_score', 0.0)
                elif method == 'bid_suppression':
                    score = results.get('suppression_score', 0.0)
                elif method == 'geographic_patterns':
                    score = results.get('geographic_score', 0.0)
                elif method == 'temporal_patterns':
                    score = results.get('temporal_score', 0.0)
                elif method == 'network_analysis':
                    score = results.get('network_score', 0.0)
                elif method == 'price_escalation':
                    score = results.get('escalation_score', 0.0)
                else:
                    score = 0.0
                
                risk_scores[method] = score
                overall_risk += score * method_weights[method]
                total_weight += method_weights[method]
        
        if total_weight > 0:
            risk_scores['overall'] = overall_risk / total_weight
        else:
            risk_scores['overall'] = 0.0
        
        return risk_scores
    
    def _generate_summary(self, results: Dict) -> Dict:
        """Generate summary of detection results"""
        summary = {
            'risk_level': 'low',
            'key_findings': [],
            'recommendations': []
        }
        
        overall_risk = results['risk_scores'].get('overall', 0.0)
        
        if overall_risk >= 0.7:
            summary['risk_level'] = 'critical'
        elif overall_risk >= 0.5:
            summary['risk_level'] = 'high'
        elif overall_risk >= 0.3:
            summary['risk_level'] = 'medium'
        
        # Generate key findings
        for method, method_results in results['analysis_results'].items():
            if 'error' in method_results:
                continue
            
            if method == 'price_clustering' and method_results.get('clustering_score', 0) > 0.3:
                summary['key_findings'].append(f"Significant price clustering detected in {len(method_results.get('suspicious_contracts', []))} contracts")
            
            if method == 'bid_rotation' and method_results.get('rotation_score', 0) > 0.2:
                summary['key_findings'].append(f"Potential bid rotation patterns identified for {len(method_results.get('suspicious_patterns', []))} firms")
            
            if method == 'geographic_patterns' and method_results.get('geographic_score', 0) > 0.3:
                summary['key_findings'].append(f"Geographic market allocation detected in {len(method_results.get('zone_patterns', []))} zones")
        
        # Generate recommendations
        if summary['risk_level'] in ['high', 'critical']:
            summary['recommendations'].extend([
                "Conduct detailed investigation of flagged contracts",
                "Review bid submission processes and timelines",
                "Implement additional monitoring measures"
            ])
        elif summary['risk_level'] == 'medium':
            summary['recommendations'].extend([
                "Monitor flagged patterns closely",
                "Consider additional data collection"
            ])
        
        return summary
    
    def __del__(self):
        """Close database connection"""
        if hasattr(self, 'db'):
            self.db.close()
"""
Main analysis engine that orchestrates all bid rigging detection methods
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json
import logging
from sqlalchemy.orm import Session

from database import SessionLocal
from models import Contract, Firm, Bid, Alert, AnalysisResult
from detection_algorithms import BidRiggingDetector
from ml_detection import MLBidRiggingDetector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BidRiggingAnalysisEngine:
    """
    Main analysis engine that orchestrates all detection methods
    """
    
    def __init__(self):
        self.db = SessionLocal()
        self.statistical_detector = BidRiggingDetector()
        self.ml_detector = MLBidRiggingDetector()
        
        # Analysis configuration
        self.analysis_config = {
            'statistical_methods': [
                'price_clustering',
                'bid_rotation',
                'statistical_outliers',
                'bid_suppression',
                'geographic_patterns',
                'temporal_patterns',
                'network_analysis',
                'price_escalation',
                'complementary_bidding'
            ],
            'ml_methods': [
                'isolation_forest',
                'one_class_svm',
                'local_outlier_factor',
                'clustering'
            ],
            'thresholds': {
                'risk_score_high': 0.7,
                'risk_score_medium': 0.4,
                'confidence_threshold': 0.6,
                'consensus_threshold': 2
            }
        }
    
    def run_comprehensive_analysis(self, 
                                 contract_ids: Optional[List[int]] = None,
                                 firm_ids: Optional[List[int]] = None,
                                 date_from: Optional[datetime] = None,
                                 date_to: Optional[datetime] = None,
                                 zone: Optional[str] = None,
                                 analysis_types: List[str] = ["all"]) -> Dict:
        """
        Run comprehensive bid rigging analysis using all available methods
        """
        
        logger.info("Starting comprehensive bid rigging analysis")
        
        start_time = datetime.now()
        
        # Initialize results structure
        results = {
            'analysis_metadata': {
                'start_time': start_time.isoformat(),
                'analysis_types': analysis_types,
                'filters': {
                    'contract_ids': contract_ids,
                    'firm_ids': firm_ids,
                    'date_from': date_from.isoformat() if date_from else None,
                    'date_to': date_to.isoformat() if date_to else None,
                    'zone': zone
                }
            },
            'statistical_analysis': {},
            'ml_analysis': {},
            'combined_results': {},
            'alerts': [],
            'recommendations': [],
            'summary': {}
        }
        
        try:
            # Run statistical analysis
            if "all" in analysis_types or any(method in analysis_types for method in self.analysis_config['statistical_methods']):
                logger.info("Running statistical analysis")
                
                statistical_methods = analysis_types if "all" not in analysis_types else self.analysis_config['statistical_methods']
                
                results['statistical_analysis'] = self.statistical_detector.run_detection(
                    analysis_types=statistical_methods,
                    contract_ids=contract_ids,
                    firm_ids=firm_ids,
                    date_from=date_from,
                    date_to=date_to,
                    zone=zone
                )
            
            # Run ML analysis
            if "all" in analysis_types or "ml_analysis" in analysis_types:
                logger.info("Running ML analysis")
                
                # Filter contract IDs based on statistical analysis if needed
                ml_contract_ids = contract_ids
                if not ml_contract_ids and results['statistical_analysis']:
                    # Use all contracts from statistical analysis
                    ml_contract_ids = None
                
                results['ml_analysis'] = self.ml_detector.generate_anomaly_report(
                    contract_ids=ml_contract_ids
                )
            
            # Combine and correlate results
            results['combined_results'] = self._combine_analysis_results(
                results['statistical_analysis'],
                results['ml_analysis']
            )
            
            # Generate alerts based on findings
            results['alerts'] = self._generate_comprehensive_alerts(results['combined_results'])
            
            # Generate recommendations
            results['recommendations'] = self._generate_recommendations(results['combined_results'])
            
            # Create summary
            results['summary'] = self._create_analysis_summary(results)
            
            # Store analysis results in database
            self._store_analysis_results(results)
            
            end_time = datetime.now()
            results['analysis_metadata']['end_time'] = end_time.isoformat()
            results['analysis_metadata']['duration_seconds'] = (end_time - start_time).total_seconds()
            
            logger.info(f"Analysis completed in {results['analysis_metadata']['duration_seconds']:.2f} seconds")
            
        except Exception as e:
            logger.error(f"Error during analysis: {e}")
            results['error'] = str(e)
        
        return results
    
    def _combine_analysis_results(self, statistical_results: Dict, ml_results: Dict) -> Dict:
        """
        Combine and correlate statistical and ML analysis results
        """
        
        combined = {
            'high_risk_contracts': [],
            'medium_risk_contracts': [],
            'low_risk_contracts': [],
            'consensus_anomalies': [],
            'pattern_correlations': {},
            'overall_risk_assessment': {},
            'contract_risk_scores': {}
        }
        
        try:
            # Get contract risk scores from both methods
            stat_contracts = set()
            ml_contracts = set()
            
            # Extract contract IDs from statistical analysis
            if statistical_results and 'analysis_results' in statistical_results:
                for method, method_results in statistical_results['analysis_results'].items():
                    if 'suspicious_contracts' in method_results:
                        for contract in method_results['suspicious_contracts']:
                            stat_contracts.add(contract['contract_id'])
                    elif 'outlier_contracts' in method_results:
                        for contract in method_results['outlier_contracts']:
                            stat_contracts.add(contract['contract_id'])
                    elif 'suppressed_contracts' in method_results:
                        for contract in method_results['suppressed_contracts']:
                            stat_contracts.add(contract['contract_id'])
            
            # Extract contract IDs from ML analysis
            if ml_results and 'predictions' in ml_results:
                if 'consensus' in ml_results['predictions']:
                    consensus_contracts = ml_results['predictions']['consensus'].get('consensus_contracts', [])
                    ml_contracts.update(consensus_contracts)
                
                # Also check individual ML models
                for model_name in ['isolation_forest', 'one_class_svm', 'local_outlier_factor']:
                    if model_name in ml_results['predictions']:
                        anomaly_contracts = ml_results['predictions'][model_name].get('anomaly_contracts', [])
                        ml_contracts.update(anomaly_contracts)
            
            # Find consensus between statistical and ML methods
            consensus_contracts = stat_contracts.intersection(ml_contracts)
            combined['consensus_anomalies'] = list(consensus_contracts)
            
            # Calculate combined risk scores for all contracts
            all_contracts = stat_contracts.union(ml_contracts)
            
            for contract_id in all_contracts:
                risk_score = 0.0
                evidence_count = 0
                
                # Statistical evidence
                if contract_id in stat_contracts:
                    risk_score += 0.6  # High weight for statistical detection
                    evidence_count += 1
                
                # ML evidence
                if contract_id in ml_contracts:
                    risk_score += 0.4  # Moderate weight for ML detection
                    evidence_count += 1
                
                # Consensus bonus
                if contract_id in consensus_contracts:
                    risk_score += 0.3  # Bonus for consensus
                
                # Normalize by evidence count
                if evidence_count > 0:
                    risk_score = min(risk_score, 1.0)  # Cap at 1.0
                
                combined['contract_risk_scores'][contract_id] = {
                    'risk_score': risk_score,
                    'evidence_count': evidence_count,
                    'statistical_detection': contract_id in stat_contracts,
                    'ml_detection': contract_id in ml_contracts,
                    'consensus': contract_id in consensus_contracts
                }
                
                # Categorize by risk level
                if risk_score >= self.analysis_config['thresholds']['risk_score_high']:
                    combined['high_risk_contracts'].append(contract_id)
                elif risk_score >= self.analysis_config['thresholds']['risk_score_medium']:
                    combined['medium_risk_contracts'].append(contract_id)
                else:
                    combined['low_risk_contracts'].append(contract_id)
            
            # Calculate overall risk assessment
            total_contracts = len(all_contracts) if all_contracts else 1
            combined['overall_risk_assessment'] = {
                'total_flagged_contracts': len(all_contracts),
                'high_risk_count': len(combined['high_risk_contracts']),
                'medium_risk_count': len(combined['medium_risk_contracts']),
                'consensus_count': len(consensus_contracts),
                'overall_risk_ratio': len(combined['high_risk_contracts']) / total_contracts,
                'consensus_ratio': len(consensus_contracts) / total_contracts
            }
            
            # Analyze pattern correlations
            combined['pattern_correlations'] = self._analyze_pattern_correlations(
                statistical_results, ml_results
            )
            
        except Exception as e:
            logger.error(f"Error combining analysis results: {e}")
            combined['error'] = str(e)
        
        return combined
    
    def _analyze_pattern_correlations(self, statistical_results: Dict, ml_results: Dict) -> Dict:
        """
        Analyze correlations between different detection patterns
        """
        
        correlations = {
            'clustering_vs_statistical': 0.0,
            'rotation_vs_geographic': 0.0,
            'temporal_vs_ml': 0.0,
            'correlation_matrix': {}
        }
        
        try:
            # Extract pattern indicators
            patterns = {}
            
            # Statistical patterns
            if statistical_results and 'analysis_results' in statistical_results:
                for method, results in statistical_results['analysis_results'].items():
                    score_key = f"{method}_score"
                    if method == 'price_clustering':
                        patterns['price_clustering'] = results.get('clustering_score', 0.0)
                    elif method == 'bid_rotation':
                        patterns['bid_rotation'] = results.get('rotation_score', 0.0)
                    elif method == 'geographic_patterns':
                        patterns['geographic'] = results.get('geographic_score', 0.0)
                    elif method == 'temporal_patterns':
                        patterns['temporal'] = results.get('temporal_score', 0.0)
                    elif method == 'bid_suppression':
                        patterns['bid_suppression'] = results.get('suppression_score', 0.0)
            
            # ML patterns
            if ml_results and 'summary' in ml_results:
                consensus_count = ml_results['summary'].get('consensus_anomalies', 0)
                total_analyzed = ml_results['summary'].get('total_contracts_analyzed', 1)
                patterns['ml_consensus'] = consensus_count / total_analyzed
            
            # Calculate simple correlations between key patterns
            if 'price_clustering' in patterns and 'ml_consensus' in patterns:
                correlations['clustering_vs_ml'] = min(patterns['price_clustering'], patterns['ml_consensus'])
            
            if 'bid_rotation' in patterns and 'geographic' in patterns:
                correlations['rotation_vs_geographic'] = min(patterns['bid_rotation'], patterns['geographic'])
            
            correlations['correlation_matrix'] = patterns
            
        except Exception as e:
            logger.error(f"Error analyzing pattern correlations: {e}")
            correlations['error'] = str(e)
        
        return correlations
    
    def _generate_comprehensive_alerts(self, combined_results: Dict) -> List[Dict]:
        """
        Generate comprehensive alerts based on combined analysis results
        """
        
        alerts = []
        
        try:
            # High-risk contract alerts
            for contract_id in combined_results.get('high_risk_contracts', []):
                contract_info = combined_results['contract_risk_scores'].get(contract_id, {})
                
                alert = {
                    'alert_type': 'high_risk_contract',
                    'contract_id': contract_id,
                    'severity': 'high',
                    'risk_score': contract_info.get('risk_score', 0.0),
                    'evidence_count': contract_info.get('evidence_count', 0),
                    'statistical_detection': contract_info.get('statistical_detection', False),
                    'ml_detection': contract_info.get('ml_detection', False),
                    'consensus': contract_info.get('consensus', False),
                    'description': f"Contract {contract_id} flagged as high-risk with score {contract_info.get('risk_score', 0.0):.3f}",
                    'timestamp': datetime.now().isoformat()
                }
                alerts.append(alert)
            
            # Consensus anomaly alerts
            for contract_id in combined_results.get('consensus_anomalies', []):
                alert = {
                    'alert_type': 'consensus_anomaly',
                    'contract_id': contract_id,
                    'severity': 'critical',
                    'description': f"Contract {contract_id} flagged by both statistical and ML methods",
                    'timestamp': datetime.now().isoformat()
                }
                alerts.append(alert)
            
            # Overall risk assessment alerts
            overall_risk = combined_results.get('overall_risk_assessment', {})
            if overall_risk.get('overall_risk_ratio', 0.0) > 0.3:
                alert = {
                    'alert_type': 'system_wide_risk',
                    'severity': 'high',
                    'description': f"High system-wide risk detected: {overall_risk.get('overall_risk_ratio', 0.0):.2%} of contracts flagged",
                    'total_flagged': overall_risk.get('total_flagged_contracts', 0),
                    'timestamp': datetime.now().isoformat()
                }
                alerts.append(alert)
            
        except Exception as e:
            logger.error(f"Error generating alerts: {e}")
            alerts.append({
                'alert_type': 'system_error',
                'severity': 'medium',
                'description': f"Error in alert generation: {e}",
                'timestamp': datetime.now().isoformat()
            })
        
        return alerts
    
    def _generate_recommendations(self, combined_results: Dict) -> List[Dict]:
        """
        Generate actionable recommendations based on analysis results
        """
        
        recommendations = []
        
        try:
            overall_risk = combined_results.get('overall_risk_assessment', {})
            high_risk_count = overall_risk.get('high_risk_count', 0)
            consensus_count = overall_risk.get('consensus_count', 0)
            
            # High-risk specific recommendations
            if high_risk_count > 0:
                recommendations.append({
                    'type': 'investigation',
                    'priority': 'high',
                    'title': 'Immediate Investigation Required',
                    'description': f"Investigate {high_risk_count} high-risk contracts identified by the analysis",
                    'contracts': combined_results.get('high_risk_contracts', []),
                    'timeline': 'immediate'
                })
            
            # Consensus anomalies
            if consensus_count > 0:
                recommendations.append({
                    'type': 'urgent_review',
                    'priority': 'critical',
                    'title': 'Consensus Anomalies Detected',
                    'description': f"Review {consensus_count} contracts flagged by multiple detection methods",
                    'contracts': combined_results.get('consensus_anomalies', []),
                    'timeline': 'within 24 hours'
                })
            
            # System-wide recommendations
            if overall_risk.get('overall_risk_ratio', 0.0) > 0.2:
                recommendations.append({
                    'type': 'process_improvement',
                    'priority': 'medium',
                    'title': 'Enhance Bidding Process Controls',
                    'description': 'Consider implementing additional controls and monitoring measures',
                    'timeline': 'within 1 month'
                })
            
            # Pattern-specific recommendations
            patterns = combined_results.get('pattern_correlations', {}).get('correlation_matrix', {})
            
            if patterns.get('price_clustering', 0.0) > 0.3:
                recommendations.append({
                    'type': 'monitoring',
                    'priority': 'medium',
                    'title': 'Price Clustering Monitoring',
                    'description': 'Implement enhanced monitoring for price clustering patterns',
                    'timeline': 'within 2 weeks'
                })
            
            if patterns.get('bid_rotation', 0.0) > 0.2:
                recommendations.append({
                    'type': 'investigation',
                    'priority': 'medium',
                    'title': 'Bid Rotation Analysis',
                    'description': 'Analyze bidding patterns across time to identify potential rotation schemes',
                    'timeline': 'within 1 week'
                })
            
        except Exception as e:
            logger.error(f"Error generating recommendations: {e}")
            recommendations.append({
                'type': 'system_error',
                'priority': 'low',
                'title': 'Recommendation Generation Error',
                'description': f"Error generating recommendations: {e}",
                'timeline': 'when possible'
            })
        
        return recommendations
    
    def _create_analysis_summary(self, results: Dict) -> Dict:
        """
        Create a comprehensive summary of the analysis
        """
        
        summary = {
            'analysis_status': 'completed',
            'total_methods_used': 0,
            'total_contracts_analyzed': 0,
            'total_alerts_generated': 0,
            'risk_assessment': 'low',
            'key_findings': [],
            'methodology_summary': {},
            'data_quality': {}
        }
        
        try:
            # Count methods used
            methods_used = []
            
            if results.get('statistical_analysis'):
                stat_methods = len(results['statistical_analysis'].get('analysis_results', {}))
                methods_used.append(f"{stat_methods} statistical methods")
                summary['total_methods_used'] += stat_methods
            
            if results.get('ml_analysis'):
                ml_methods = len(results['ml_analysis'].get('predictions', {}))
                methods_used.append(f"{ml_methods} ML models")
                summary['total_methods_used'] += ml_methods
            
            summary['methodology_summary']['methods_used'] = methods_used
            
            # Contract analysis count
            if results.get('statistical_analysis'):
                summary['total_contracts_analyzed'] = results['statistical_analysis'].get('total_contracts_analyzed', 0)
            
            # Alert count
            summary['total_alerts_generated'] = len(results.get('alerts', []))
            
            # Risk assessment
            combined = results.get('combined_results', {})
            high_risk_count = len(combined.get('high_risk_contracts', []))
            total_flagged = combined.get('overall_risk_assessment', {}).get('total_flagged_contracts', 0)
            
            if high_risk_count > 5:
                summary['risk_assessment'] = 'critical'
            elif high_risk_count > 2:
                summary['risk_assessment'] = 'high'
            elif total_flagged > 0:
                summary['risk_assessment'] = 'medium'
            
            # Key findings
            if high_risk_count > 0:
                summary['key_findings'].append(f"{high_risk_count} high-risk contracts identified")
            
            consensus_count = len(combined.get('consensus_anomalies', []))
            if consensus_count > 0:
                summary['key_findings'].append(f"{consensus_count} contracts flagged by multiple methods")
            
            # Statistical findings
            stat_results = results.get('statistical_analysis', {}).get('analysis_results', {})
            for method, method_results in stat_results.items():
                if method == 'price_clustering' and method_results.get('clustering_score', 0) > 0.3:
                    suspicious_count = len(method_results.get('suspicious_contracts', []))
                    summary['key_findings'].append(f"Price clustering detected in {suspicious_count} contracts")
                
                if method == 'bid_rotation' and method_results.get('rotation_score', 0) > 0.2:
                    pattern_count = len(method_results.get('suspicious_patterns', []))
                    summary['key_findings'].append(f"Bid rotation patterns found for {pattern_count} firms")
            
            # Data quality assessment
            if summary['total_contracts_analyzed'] > 0:
                summary['data_quality']['status'] = 'sufficient'
                summary['data_quality']['contracts_analyzed'] = summary['total_contracts_analyzed']
            else:
                summary['data_quality']['status'] = 'insufficient'
                summary['data_quality']['issue'] = 'No contracts available for analysis'
            
        except Exception as e:
            logger.error(f"Error creating analysis summary: {e}")
            summary['analysis_status'] = 'completed_with_errors'
            summary['error'] = str(e)
        
        return summary
    
    def _store_analysis_results(self, results: Dict) -> bool:
        """
        Store analysis results in the database
        """
        
        try:
            # Create analysis result record
            analysis_result = AnalysisResult(
                analysis_type='comprehensive',
                target_type='system',
                target_id='all',
                result_data=json.dumps(results, default=str),
                risk_score=results.get('combined_results', {}).get('overall_risk_assessment', {}).get('overall_risk_ratio', 0.0)
            )
            
            self.db.add(analysis_result)
            
            # Store individual alerts
            for alert_data in results.get('alerts', []):
                if 'contract_id' in alert_data:
                    alert = Alert(
                        contract_id=alert_data['contract_id'],
                        alert_type=alert_data['alert_type'],
                        severity=alert_data['severity'],
                        description=alert_data['description'],
                        confidence_score=alert_data.get('risk_score', 0.5)
                    )
                    self.db.add(alert)
            
            self.db.commit()
            logger.info("Analysis results stored successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error storing analysis results: {e}")
            self.db.rollback()
            return False
    
    def get_analysis_history(self, limit: int = 10) -> List[Dict]:
        """
        Get history of previous analyses
        """
        
        try:
            analyses = self.db.query(AnalysisResult).filter(
                AnalysisResult.analysis_type == 'comprehensive'
            ).order_by(AnalysisResult.created_at.desc()).limit(limit).all()
            
            history = []
            for analysis in analyses:
                try:
                    result_data = json.loads(analysis.result_data)
                    history.append({
                        'id': analysis.id,
                        'created_at': analysis.created_at.isoformat(),
                        'risk_score': analysis.risk_score,
                        'summary': result_data.get('summary', {}),
                        'alerts_count': len(result_data.get('alerts', []))
                    })
                except:
                    # Skip corrupted records
                    continue
            
            return history
            
        except Exception as e:
            logger.error(f"Error retrieving analysis history: {e}")
            return []
    
    def __del__(self):
        """Close database connection"""
        if hasattr(self, 'db'):
            self.db.close()

# Convenience functions
def run_quick_analysis(zone: Optional[str] = None) -> Dict:
    """Run a quick analysis on recent contracts"""
    
    engine = BidRiggingAnalysisEngine()
    
    # Analyze contracts from the last 6 months
    date_from = datetime.now() - timedelta(days=180)
    
    return engine.run_comprehensive_analysis(
        date_from=date_from,
        zone=zone,
        analysis_types=["price_clustering", "bid_rotation", "ml_analysis"]
    )

def run_full_system_analysis() -> Dict:
    """Run a comprehensive analysis on all available data"""
    
    engine = BidRiggingAnalysisEngine()
    
    return engine.run_comprehensive_analysis(
        analysis_types=["all"]
    )
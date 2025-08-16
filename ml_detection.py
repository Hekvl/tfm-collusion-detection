"""
Machine Learning-based bid rigging detection models
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
import joblib
import os
from typing import Dict, List, Tuple, Optional
from database import SessionLocal
from models import Contract, Firm, Bid
import warnings
warnings.filterwarnings('ignore')

class MLBidRiggingDetector:
    """Machine Learning-based bid rigging detection"""
    
    def __init__(self, model_path: str = "/workspace/models/"):
        self.model_path = model_path
        self.db = SessionLocal()
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        
        # Create models directory if it doesn't exist
        os.makedirs(model_path, exist_ok=True)
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize ML models"""
        self.models = {
            'isolation_forest': IsolationForest(
                contamination=0.1,
                random_state=42,
                n_estimators=100
            ),
            'one_class_svm': OneClassSVM(
                gamma='scale',
                nu=0.1
            ),
            'local_outlier_factor': LocalOutlierFactor(
                n_neighbors=20,
                contamination=0.1,
                novelty=True
            ),
            'clustering': DBSCAN(
                eps=0.5,
                min_samples=5
            )
        }
        
        self.scalers = {
            'standard': StandardScaler(),
            'robust': StandardScaler()  # Can be replaced with RobustScaler if needed
        }
    
    def extract_features(self, contract_ids: Optional[List[int]] = None) -> pd.DataFrame:
        """Extract features for ML models"""
        
        # Base query for bid data
        query = """
        SELECT 
            b.contract_id,
            b.firm_id,
            b.bid_amount,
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
        """
        
        if contract_ids:
            placeholders = ','.join([str(cid) for cid in contract_ids])
            query += f" WHERE b.contract_id IN ({placeholders})"
        
        query += " ORDER BY c.date, c.contract_number"
        
        bid_data = pd.read_sql(query, self.db.bind)
        
        if bid_data.empty:
            return pd.DataFrame()
        
        # Feature engineering
        features = []
        
        # Contract-level features
        for contract_id, contract_bids in bid_data.groupby('contract_id'):
            if len(contract_bids) < 2:
                continue
            
            bid_amounts = contract_bids['bid_amount'].values
            
            # Basic statistical features
            feature_dict = {
                'contract_id': contract_id,
                'num_bidders': len(contract_bids),
                'min_bid': np.min(bid_amounts),
                'max_bid': np.max(bid_amounts),
                'mean_bid': np.mean(bid_amounts),
                'std_bid': np.std(bid_amounts),
                'median_bid': np.median(bid_amounts),
                'cv_bid': np.std(bid_amounts) / np.mean(bid_amounts) if np.mean(bid_amounts) > 0 else 0,
                'range_bid': np.max(bid_amounts) - np.min(bid_amounts),
                'range_ratio': (np.max(bid_amounts) - np.min(bid_amounts)) / np.mean(bid_amounts) if np.mean(bid_amounts) > 0 else 0,
                'q75_q25_ratio': np.percentile(bid_amounts, 75) / np.percentile(bid_amounts, 25) if np.percentile(bid_amounts, 25) > 0 else 0
            }
            
            # Increment-based features
            sorted_bids = np.sort(bid_amounts)
            if len(sorted_bids) > 1:
                increments = np.diff(sorted_bids)
                feature_dict.update({
                    'avg_increment': np.mean(increments),
                    'std_increment': np.std(increments),
                    'cv_increment': np.std(increments) / np.mean(increments) if np.mean(increments) > 0 else 0,
                    'min_increment': np.min(increments),
                    'max_increment': np.max(increments)
                })
            else:
                feature_dict.update({
                    'avg_increment': 0,
                    'std_increment': 0,
                    'cv_increment': 0,
                    'min_increment': 0,
                    'max_increment': 0
                })
            
            # Round number features
            round_10 = sum(1 for x in bid_amounts if x % 10 == 0)
            round_5 = sum(1 for x in bid_amounts if x % 5 == 0)
            round_100 = sum(1 for x in bid_amounts if x % 100 == 0)
            
            feature_dict.update({
                'round_10_ratio': round_10 / len(bid_amounts),
                'round_5_ratio': round_5 / len(bid_amounts),
                'round_100_ratio': round_100 / len(bid_amounts)
            })
            
            # Zone and temporal features
            contract_info = contract_bids.iloc[0]
            feature_dict.update({
                'zone': contract_info['contract_zone'],
                'month': pd.to_datetime(contract_info['contract_date']).month if pd.notnull(contract_info['contract_date']) else 0,
                'day_of_week': pd.to_datetime(contract_info['contract_date']).dayofweek if pd.notnull(contract_info['contract_date']) else 0
            })
            
            # Firm type distribution
            firm_types = contract_bids['firm_type'].value_counts()
            feature_dict.update({
                'big_firms': firm_types.get('Big', 0),
                'medium_firms': firm_types.get('Medium', 0),
                'small_firms': firm_types.get('Small', 0)
            })
            
            # Winning margin features
            winning_bid = contract_bids[contract_bids['is_winning_bid'] == True]
            if not winning_bid.empty:
                win_amount = winning_bid.iloc[0]['bid_amount']
                second_lowest = sorted_bids[1] if len(sorted_bids) > 1 else win_amount
                feature_dict.update({
                    'winning_margin': (second_lowest - win_amount) / win_amount if win_amount > 0 else 0,
                    'winning_margin_abs': second_lowest - win_amount
                })
            else:
                feature_dict.update({
                    'winning_margin': 0,
                    'winning_margin_abs': 0
                })
            
            features.append(feature_dict)
        
        features_df = pd.DataFrame(features)
        
        # Encode categorical variables
        if 'zone' in features_df.columns:
            le_zone = LabelEncoder()
            features_df['zone_encoded'] = le_zone.fit_transform(features_df['zone'].astype(str))
        
        # Select numeric features for ML
        numeric_features = features_df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_features = [col for col in numeric_features if col != 'contract_id']
        
        self.feature_columns = numeric_features
        
        return features_df[['contract_id'] + numeric_features]
    
    def train_models(self, features_df: pd.DataFrame, 
                    labeled_data: Optional[pd.DataFrame] = None) -> Dict:
        """Train ML models for anomaly detection"""
        
        if features_df.empty:
            return {"error": "No features provided for training"}
        
        # Prepare feature matrix
        X = features_df[self.feature_columns].fillna(0)
        
        # Scale features
        X_scaled = self.scalers['standard'].fit_transform(X)
        
        training_results = {}
        
        # Train unsupervised models
        for model_name in ['isolation_forest', 'one_class_svm', 'local_outlier_factor']:
            try:
                model = self.models[model_name]
                model.fit(X_scaled)
                
                # Get anomaly scores/predictions
                if model_name == 'local_outlier_factor':
                    predictions = model.predict(X_scaled)
                    scores = model.negative_outlier_factor_
                else:
                    predictions = model.predict(X_scaled)
                    scores = model.score_samples(X_scaled) if hasattr(model, 'score_samples') else predictions
                
                # Calculate metrics
                anomaly_ratio = np.sum(predictions == -1) / len(predictions)
                
                training_results[model_name] = {
                    'anomaly_ratio': anomaly_ratio,
                    'anomaly_count': np.sum(predictions == -1),
                    'total_samples': len(predictions),
                    'model_trained': True
                }
                
                # Save model
                model_file = os.path.join(self.model_path, f"{model_name}.joblib")
                joblib.dump(model, model_file)
                
            except Exception as e:
                training_results[model_name] = {'error': str(e), 'model_trained': False}
        
        # Train clustering model
        try:
            clustering_model = self.models['clustering']
            cluster_labels = clustering_model.fit_predict(X_scaled)
            
            n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
            n_noise = list(cluster_labels).count(-1)
            
            training_results['clustering'] = {
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'noise_ratio': n_noise / len(cluster_labels),
                'model_trained': True
            }
            
            # Save clustering model
            model_file = os.path.join(self.model_path, "clustering.joblib")
            joblib.dump(clustering_model, model_file)
            
        except Exception as e:
            training_results['clustering'] = {'error': str(e), 'model_trained': False}
        
        # Save scaler
        scaler_file = os.path.join(self.model_path, "scaler.joblib")
        joblib.dump(self.scalers['standard'], scaler_file)
        
        # Save feature columns
        features_file = os.path.join(self.model_path, "feature_columns.joblib")
        joblib.dump(self.feature_columns, features_file)
        
        return training_results
    
    def load_models(self) -> bool:
        """Load trained models from disk"""
        try:
            # Load feature columns
            features_file = os.path.join(self.model_path, "feature_columns.joblib")
            if os.path.exists(features_file):
                self.feature_columns = joblib.load(features_file)
            
            # Load scaler
            scaler_file = os.path.join(self.model_path, "scaler.joblib")
            if os.path.exists(scaler_file):
                self.scalers['standard'] = joblib.load(scaler_file)
            
            # Load models
            for model_name in ['isolation_forest', 'one_class_svm', 'local_outlier_factor', 'clustering']:
                model_file = os.path.join(self.model_path, f"{model_name}.joblib")
                if os.path.exists(model_file):
                    self.models[model_name] = joblib.load(model_file)
            
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            return False
    
    def predict_anomalies(self, features_df: pd.DataFrame) -> Dict:
        """Predict anomalies using trained models"""
        
        if features_df.empty:
            return {"error": "No features provided for prediction"}
        
        if not self.feature_columns:
            return {"error": "Models not trained or feature columns not defined"}
        
        # Prepare feature matrix
        X = features_df[self.feature_columns].fillna(0)
        
        try:
            X_scaled = self.scalers['standard'].transform(X)
        except Exception as e:
            return {"error": f"Feature scaling failed: {e}"}
        
        predictions = {}
        
        # Get predictions from each model
        for model_name in ['isolation_forest', 'one_class_svm', 'local_outlier_factor']:
            try:
                model = self.models[model_name]
                preds = model.predict(X_scaled)
                
                if hasattr(model, 'score_samples'):
                    scores = model.score_samples(X_scaled)
                elif hasattr(model, 'negative_outlier_factor_'):
                    scores = model.negative_outlier_factor_
                else:
                    scores = preds
                
                # Identify anomalies
                anomaly_indices = np.where(preds == -1)[0]
                anomaly_contracts = features_df.iloc[anomaly_indices]['contract_id'].tolist()
                
                predictions[model_name] = {
                    'anomaly_contracts': anomaly_contracts,
                    'anomaly_count': len(anomaly_contracts),
                    'anomaly_scores': scores.tolist() if hasattr(scores, 'tolist') else scores,
                    'predictions': preds.tolist()
                }
                
            except Exception as e:
                predictions[model_name] = {'error': str(e)}
        
        # Clustering analysis
        try:
            clustering_model = self.models['clustering']
            cluster_labels = clustering_model.fit_predict(X_scaled)
            
            # Identify noise points (potential anomalies)
            noise_indices = np.where(cluster_labels == -1)[0]
            noise_contracts = features_df.iloc[noise_indices]['contract_id'].tolist()
            
            predictions['clustering'] = {
                'noise_contracts': noise_contracts,
                'noise_count': len(noise_contracts),
                'cluster_labels': cluster_labels.tolist(),
                'n_clusters': len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
            }
            
        except Exception as e:
            predictions['clustering'] = {'error': str(e)}
        
        # Consensus predictions (contracts flagged by multiple models)
        consensus_anomalies = self._get_consensus_anomalies(predictions, features_df)
        predictions['consensus'] = consensus_anomalies
        
        return predictions
    
    def _get_consensus_anomalies(self, predictions: Dict, features_df: pd.DataFrame) -> Dict:
        """Get consensus anomalies from multiple models"""
        
        all_anomalies = []
        
        # Collect anomalies from all models
        for model_name, result in predictions.items():
            if 'error' in result:
                continue
            
            if 'anomaly_contracts' in result:
                all_anomalies.extend(result['anomaly_contracts'])
            elif 'noise_contracts' in result:
                all_anomalies.extend(result['noise_contracts'])
        
        if not all_anomalies:
            return {'consensus_contracts': [], 'consensus_count': 0}
        
        # Count votes for each contract
        from collections import Counter
        anomaly_votes = Counter(all_anomalies)
        
        # Require at least 2 models to agree
        consensus_threshold = 2
        consensus_contracts = [
            contract_id for contract_id, votes in anomaly_votes.items() 
            if votes >= consensus_threshold
        ]
        
        return {
            'consensus_contracts': consensus_contracts,
            'consensus_count': len(consensus_contracts),
            'vote_counts': dict(anomaly_votes),
            'threshold': consensus_threshold
        }
    
    def feature_importance_analysis(self, features_df: pd.DataFrame) -> Dict:
        """Analyze feature importance for anomaly detection"""
        
        if features_df.empty or not self.feature_columns:
            return {"error": "No features available for analysis"}
        
        X = features_df[self.feature_columns].fillna(0)
        
        # Use Isolation Forest feature importance (approximation)
        try:
            # Train a Random Forest for feature importance approximation
            # Create synthetic labels based on isolation forest predictions
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            X_scaled = self.scalers['standard'].fit_transform(X)
            
            anomaly_labels = iso_forest.fit_predict(X_scaled)
            # Convert to binary (0: normal, 1: anomaly)
            binary_labels = (anomaly_labels == -1).astype(int)
            
            # Train Random Forest for feature importance
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            rf.fit(X_scaled, binary_labels)
            
            # Get feature importance
            importance_scores = rf.feature_importances_
            
            # Create feature importance ranking
            feature_importance = [
                {
                    'feature': feature,
                    'importance': float(score),
                    'rank': rank + 1
                }
                for rank, (feature, score) in enumerate(
                    sorted(zip(self.feature_columns, importance_scores), 
                          key=lambda x: x[1], reverse=True)
                )
            ]
            
            return {
                'feature_importance': feature_importance,
                'top_features': [item['feature'] for item in feature_importance[:10]],
                'model_accuracy': rf.score(X_scaled, binary_labels)
            }
            
        except Exception as e:
            return {"error": f"Feature importance analysis failed: {e}"}
    
    def generate_anomaly_report(self, contract_ids: Optional[List[int]] = None) -> Dict:
        """Generate comprehensive anomaly detection report"""
        
        # Extract features
        features_df = self.extract_features(contract_ids)
        
        if features_df.empty:
            return {"error": "No data available for analysis"}
        
        # Try to load existing models, if not available, train new ones
        if not self.load_models():
            print("Training new models...")
            training_results = self.train_models(features_df)
        else:
            training_results = {"message": "Loaded existing models"}
        
        # Get predictions
        predictions = self.predict_anomalies(features_df)
        
        # Feature importance analysis
        feature_analysis = self.feature_importance_analysis(features_df)
        
        # Generate summary
        summary = {
            'total_contracts_analyzed': len(features_df),
            'models_used': list(predictions.keys()),
            'consensus_anomalies': predictions.get('consensus', {}).get('consensus_count', 0),
            'training_results': training_results,
            'feature_analysis': feature_analysis
        }
        
        return {
            'summary': summary,
            'predictions': predictions,
            'feature_importance': feature_analysis,
            'contract_features': features_df.to_dict('records')
        }
    
    def __del__(self):
        """Close database connection"""
        if hasattr(self, 'db'):
            self.db.close()

# Utility functions for model evaluation
def evaluate_detection_performance(true_labels: np.ndarray, predictions: np.ndarray) -> Dict:
    """Evaluate detection performance metrics"""
    
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
    
    # Convert anomaly labels (-1, 1) to binary (1, 0)
    pred_binary = (predictions == -1).astype(int)
    
    metrics = {
        'accuracy': accuracy_score(true_labels, pred_binary),
        'precision': precision_score(true_labels, pred_binary, zero_division=0),
        'recall': recall_score(true_labels, pred_binary, zero_division=0),
        'f1_score': f1_score(true_labels, pred_binary, zero_division=0)
    }
    
    return metrics

def create_synthetic_training_data(features_df: pd.DataFrame, 
                                 contamination_rate: float = 0.1) -> Tuple[pd.DataFrame, np.ndarray]:
    """Create synthetic labeled data for training supervised models"""
    
    np.random.seed(42)
    n_samples = len(features_df)
    n_anomalies = int(n_samples * contamination_rate)
    
    # Create labels (0: normal, 1: anomaly)
    labels = np.zeros(n_samples)
    anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
    labels[anomaly_indices] = 1
    
    return features_df, labels
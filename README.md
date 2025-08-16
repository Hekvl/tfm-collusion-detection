# Bid Rigging Detection System

A comprehensive system for detecting bid rigging patterns using statistical analysis and machine learning techniques.

## 🔍 Overview

This system provides advanced capabilities for detecting suspicious bidding patterns that may indicate collusion or bid rigging in procurement processes. It combines multiple detection methodologies including statistical analysis, machine learning, and network analysis to identify potential anomalies.

## ✨ Features

### Detection Algorithms
- **Price Clustering Detection**: Identifies suspicious similarity in bid prices
- **Bid Rotation Analysis**: Detects patterns where firms take turns winning contracts
- **Statistical Outlier Detection**: Uses machine learning to identify anomalous bidding patterns
- **Bid Suppression Detection**: Identifies contracts with unusually few bidders
- **Geographic Pattern Analysis**: Detects market allocation by geographic zones
- **Temporal Pattern Analysis**: Identifies suspicious timing patterns
- **Network Analysis**: Analyzes relationships between bidding firms
- **Price Escalation Detection**: Identifies unusual price increases over time
- **Complementary Bidding Detection**: Identifies "cover bids" that are artificially high

### Machine Learning Models
- **Isolation Forest**: Unsupervised anomaly detection
- **One-Class SVM**: Boundary-based anomaly detection
- **Local Outlier Factor**: Density-based anomaly detection
- **DBSCAN Clustering**: Clustering-based pattern identification

### System Components
- **REST API**: Full REST API for system integration
- **Web Dashboard**: Interactive dashboard for visualization and analysis
- **Database Management**: SQLite database with comprehensive data models
- **Alert System**: Configurable alerting for suspicious patterns
- **Reporting Engine**: Comprehensive reporting and analytics

## 🚀 Quick Start

### Installation

1. **Install Dependencies**:
```bash
pip install -r requirements.txt
```

2. **Setup System**:
```bash
python main.py --setup
```

3. **Run Analysis**:
```bash
python main.py --analysis demo
```

### Usage Options

**Run Quick Analysis**:
```bash
python main.py --analysis quick
```

**Start Web Dashboard**:
```bash
python main.py --dashboard
# Access at: http://localhost:8050
```

**Start API Server**:
```bash
python main.py --api
# API docs at: http://localhost:8000/docs
```

**Reset Database**:
```bash
python main.py --reset
```

## 📊 Detection Methods

### 1. Price Clustering Detection
Identifies contracts where bid prices are suspiciously similar, indicating potential price-fixing.

**Detection Criteria**:
- Low coefficient of variation in bid prices
- High proportion of round number bids
- Regular price increments between bids

### 2. Bid Rotation Analysis
Detects patterns where firms alternate winning contracts in a systematic manner.

**Detection Criteria**:
- Regular intervals between wins for individual firms
- Systematic rotation patterns across multiple firms
- Consistent market share distribution over time

### 3. Statistical Outlier Detection
Uses advanced statistical methods and machine learning to identify anomalous bidding patterns.

**Methods Used**:
- Isolation Forest for contract-level anomaly detection
- Feature engineering based on bidding statistics
- Multi-dimensional outlier analysis

### 4. Geographic Pattern Analysis
Identifies market allocation schemes where firms dominate specific geographic areas.

**Detection Criteria**:
- Excessive market dominance in specific zones
- Lack of competitive bidding in certain areas
- Systematic geographic division of markets

### 5. Network Analysis
Analyzes relationships and co-bidding patterns between firms.

**Metrics Analyzed**:
- Network density and clustering coefficients
- Firm co-bidding frequency
- Community detection in firm networks

## 🔧 System Architecture

### Core Components

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web Dashboard │    │    REST API     │    │  Analysis Engine│
│    (Dash)       │    │   (FastAPI)     │    │                 │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 │
          ┌─────────────────────────────────────────────┐
          │              Database Layer                  │
          │            (SQLite/SQLAlchemy)              │
          └─────────────────────────────────────────────┘
                                 │
          ┌─────────────────────────────────────────────┐
          │           Detection Algorithms               │
          ├─────────────────┬───────────────────────────┤
          │  Statistical    │    Machine Learning       │
          │  Analysis       │      Models               │
          └─────────────────┴───────────────────────────┘
```

### Data Models

- **Contract**: Bidding opportunities with metadata
- **Firm**: Companies participating in bidding
- **Bid**: Individual bid submissions
- **Alert**: System-generated alerts for suspicious patterns
- **AnalysisResult**: Stored results from detection algorithms

## 📈 Dashboard Features

### Overview Dashboard
- System statistics and health metrics
- Real-time alert monitoring
- Risk assessment visualization
- Detection method effectiveness

### Analysis Controls
- Run different types of analysis
- Filter by zone, date range, or firm
- Real-time result visualization

### Alert Management
- View and manage system alerts
- Alert severity classification
- Resolution tracking and notes

### Reporting
- Historical analysis trends
- Risk score distributions
- Pattern correlation analysis

## 🔌 API Endpoints

### Core Data Management
- `GET /contracts/` - List contracts
- `POST /contracts/` - Create contract
- `GET /firms/` - List firms
- `GET /bids/` - List bids

### Detection and Analysis
- `POST /detection/run` - Run custom analysis
- `POST /detection/quick` - Quick analysis
- `POST /detection/full` - Full system analysis
- `GET /detection/methods` - Available methods

### Alerts and Monitoring
- `GET /alerts/` - List alerts
- `PATCH /alerts/{id}/resolve` - Resolve alert

### Statistics and Reporting
- `GET /stats/overview` - System overview
- `GET /stats/risk-scores` - Risk score analysis

## ⚙️ Configuration

### Detection Thresholds
```python
thresholds = {
    'risk_score_high': 0.7,
    'risk_score_medium': 0.4,
    'confidence_threshold': 0.6,
    'consensus_threshold': 2,
    'price_clustering_cv_threshold': 0.1,
    'bid_rotation_regularity_threshold': 0.7,
    'market_dominance_threshold': 0.6
}
```

### Machine Learning Models
- Models are automatically trained on available data
- Feature engineering includes statistical and behavioral metrics
- Consensus approach combines multiple model predictions

## 📝 Data Import

### CSV Format Support
The system supports importing data from CSV files with the following structure:

**Bid Data CSV**:
```csv
Contract,Date,Zone,Firm,Bid,Firm,Bid,Firm,Bid,...
1,23/01/2018,Zone 6,Firm8,103,Firm3,115,Firm4,93,...
```

**Firm Information CSV**:
```csv
Id,Firm,Zone,Type
1,Firm1,Zone 1,Big
2,Firm2,Zone 2,Small
```

### Loading Data
```bash
# Via API
POST /data/load

# Via Python
from data_loader import load_sample_data
load_sample_data()
```

## 🚨 Alert System

### Alert Types
- `price_clustering` - Suspicious price similarity
- `bid_rotation` - Systematic win rotation
- `statistical_outlier` - ML-detected anomalies
- `consensus_anomaly` - Multiple method detection
- `system_wide_risk` - High overall risk level

### Severity Levels
- `critical` - Immediate investigation required
- `high` - Urgent review needed
- `medium` - Monitor closely
- `low` - Informational

## 🧪 Testing

### Running Tests
```bash
# Unit tests
python -m pytest tests/

# Integration tests
python test_integration.py

# Load testing
python test_performance.py
```

### Example Usage
```python
from analysis_engine import BidRiggingAnalysisEngine

# Initialize engine
engine = BidRiggingAnalysisEngine()

# Run analysis
results = engine.run_comprehensive_analysis(
    analysis_types=['price_clustering', 'bid_rotation'],
    zone='Zone 1'
)

# Check results
print(f"Risk Level: {results['summary']['risk_assessment']}")
print(f"Alerts: {len(results['alerts'])}")
```

## 📊 Performance Metrics

### Detection Effectiveness
- **Precision**: Percentage of flagged cases that are actual violations
- **Recall**: Percentage of actual violations that are detected
- **F1 Score**: Harmonic mean of precision and recall

### System Performance
- Analysis time: < 30 seconds for 1000 contracts
- Memory usage: < 500MB for standard datasets
- API response time: < 2 seconds for most endpoints

## 🔒 Security Considerations

### Data Protection
- Database encryption for sensitive data
- API authentication and rate limiting
- Audit logging for all system actions

### Privacy
- Anonymization options for firm identifiers
- Configurable data retention policies
- GDPR compliance features

## 🤝 Contributing

### Development Setup
1. Clone the repository
2. Install development dependencies: `pip install -r requirements-dev.txt`
3. Run tests: `pytest`
4. Submit pull requests with test coverage

### Code Style
- Follow PEP 8 guidelines
- Use type hints where appropriate
- Document all public functions
- Write comprehensive tests

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions, issues, or feature requests:
- Create an issue on GitHub
- Check the documentation at `/docs`
- Review API documentation at `http://localhost:8000/docs`

## 🔄 Version History

### v1.0.0 (Current)
- Initial release with full detection capabilities
- Web dashboard and REST API
- Machine learning integration
- Comprehensive documentation

---

**Built with**: Python, FastAPI, Dash, SQLAlchemy, Scikit-learn, Plotly

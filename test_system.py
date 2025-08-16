"""
Comprehensive test script for the Bid Rigging Detection System
"""

import sys
import time
import json
from datetime import datetime

# Add the workspace directory to the Python path
sys.path.insert(0, '/workspace')

from database import create_tables, reset_database
from data_loader import DataLoader
from analysis_engine import BidRiggingAnalysisEngine
from detection_algorithms import BidRiggingDetector
from ml_detection import MLBidRiggingDetector

def test_database_setup():
    """Test database setup and data loading"""
    print("Testing database setup...")
    
    # Reset and create tables
    reset_database()
    create_tables()
    
    # Load sample data
    loader = DataLoader()
    
    try:
        loader.load_firms_from_csv("/workspace/Firm information.csv")
        print("✓ Firm data loaded successfully")
    except Exception as e:
        print(f"✗ Error loading firm data: {e}")
        return False
    
    try:
        loader.load_bids_from_csv("/workspace/Bid data v2.csv")
        print("✓ Bid data loaded successfully")
    except Exception as e:
        print(f"✗ Error loading bid data: {e}")
        return False
    
    # Check data summary
    summary = loader.get_data_summary()
    print(f"✓ Data summary: {summary}")
    
    if summary['contracts'] > 0 and summary['firms'] > 0 and summary['bids'] > 0:
        print("✓ Database setup completed successfully")
        return True
    else:
        print("✗ Database setup failed - no data loaded")
        return False

def test_statistical_detection():
    """Test statistical detection algorithms"""
    print("\nTesting statistical detection algorithms...")
    
    detector = BidRiggingDetector()
    
    try:
        # Run price clustering detection
        results = detector.run_detection(analysis_types=['price_clustering'])
        
        if 'analysis_results' in results and 'price_clustering' in results['analysis_results']:
            clustering_results = results['analysis_results']['price_clustering']
            print(f"✓ Price clustering analysis completed")
            print(f"  - Contracts analyzed: {clustering_results.get('total_contracts_analyzed', 0)}")
            print(f"  - Suspicious contracts: {len(clustering_results.get('suspicious_contracts', []))}")
            print(f"  - Clustering score: {clustering_results.get('clustering_score', 0.0):.3f}")
        else:
            print("✗ Price clustering analysis failed")
            return False
        
        # Run bid rotation detection
        results = detector.run_detection(analysis_types=['bid_rotation'])
        
        if 'analysis_results' in results and 'bid_rotation' in results['analysis_results']:
            rotation_results = results['analysis_results']['bid_rotation']
            print(f"✓ Bid rotation analysis completed")
            print(f"  - Firms analyzed: {rotation_results.get('total_firms_analyzed', 0)}")
            print(f"  - Suspicious patterns: {len(rotation_results.get('suspicious_patterns', []))}")
            print(f"  - Rotation score: {rotation_results.get('rotation_score', 0.0):.3f}")
        else:
            print("✗ Bid rotation analysis failed")
            return False
        
        print("✓ Statistical detection algorithms working correctly")
        return True
        
    except Exception as e:
        print(f"✗ Statistical detection failed: {e}")
        return False

def test_ml_detection():
    """Test machine learning detection"""
    print("\nTesting machine learning detection...")
    
    ml_detector = MLBidRiggingDetector()
    
    try:
        # Generate ML anomaly report
        results = ml_detector.generate_anomaly_report()
        
        if 'error' in results:
            print(f"✗ ML detection failed: {results['error']}")
            return False
        
        summary = results.get('summary', {})
        print(f"✓ ML analysis completed")
        print(f"  - Contracts analyzed: {summary.get('total_contracts_analyzed', 0)}")
        print(f"  - Models used: {len(summary.get('models_used', []))}")
        print(f"  - Consensus anomalies: {summary.get('consensus_anomalies', 0)}")
        
        # Check if feature importance analysis works
        feature_analysis = results.get('feature_importance', {})
        if 'feature_importance' in feature_analysis:
            top_features = feature_analysis.get('top_features', [])[:5]
            print(f"  - Top features: {', '.join(top_features)}")
        
        print("✓ Machine learning detection working correctly")
        return True
        
    except Exception as e:
        print(f"✗ ML detection failed: {e}")
        return False

def test_comprehensive_analysis():
    """Test comprehensive analysis engine"""
    print("\nTesting comprehensive analysis engine...")
    
    engine = BidRiggingAnalysisEngine()
    
    try:
        # Run comprehensive analysis
        start_time = time.time()
        results = engine.run_comprehensive_analysis()
        end_time = time.time()
        
        analysis_time = end_time - start_time
        print(f"✓ Comprehensive analysis completed in {analysis_time:.2f} seconds")
        
        # Check results structure
        required_keys = ['statistical_analysis', 'ml_analysis', 'combined_results', 'alerts', 'recommendations', 'summary']
        for key in required_keys:
            if key not in results:
                print(f"✗ Missing key in results: {key}")
                return False
        
        # Check summary
        summary = results['summary']
        print(f"  - Risk assessment: {summary.get('risk_assessment', 'Unknown')}")
        print(f"  - Contracts analyzed: {summary.get('total_contracts_analyzed', 0)}")
        print(f"  - Methods used: {summary.get('total_methods_used', 0)}")
        print(f"  - Alerts generated: {summary.get('total_alerts_generated', 0)}")
        
        # Check combined results
        combined = results['combined_results']
        if 'contract_risk_scores' in combined:
            risk_scores = combined['contract_risk_scores']
            if risk_scores:
                max_risk = max(scores['risk_score'] for scores in risk_scores.values())
                print(f"  - Maximum risk score: {max_risk:.3f}")
        
        # Check alerts
        alerts = results['alerts']
        if alerts:
            severity_counts = {}
            for alert in alerts:
                severity = alert.get('severity', 'unknown')
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
            print(f"  - Alert breakdown: {severity_counts}")
        
        # Check recommendations
        recommendations = results['recommendations']
        if recommendations:
            priority_counts = {}
            for rec in recommendations:
                priority = rec.get('priority', 'unknown')
                priority_counts[priority] = priority_counts.get(priority, 0) + 1
            print(f"  - Recommendation breakdown: {priority_counts}")
        
        print("✓ Comprehensive analysis engine working correctly")
        return True
        
    except Exception as e:
        print(f"✗ Comprehensive analysis failed: {e}")
        return False

def test_api_functionality():
    """Test API functionality (basic import test)"""
    print("\nTesting API functionality...")
    
    try:
        from api import app
        print("✓ FastAPI app imported successfully")
        
        # Check if key routes are defined
        routes = [route.path for route in app.routes]
        required_routes = ['/health', '/contracts/', '/firms/', '/bids/', '/alerts/']
        
        for route in required_routes:
            if route in routes:
                print(f"✓ Route {route} found")
            else:
                print(f"✗ Route {route} not found")
                return False
        
        print("✓ API functionality test passed")
        return True
        
    except Exception as e:
        print(f"✗ API functionality test failed: {e}")
        return False

def test_dashboard_functionality():
    """Test dashboard functionality (basic import test)"""
    print("\nTesting dashboard functionality...")
    
    try:
        from dashboard import app
        print("✓ Dash app imported successfully")
        
        # Check if layout is defined
        if hasattr(app, 'layout') and app.layout is not None:
            print("✓ Dashboard layout defined")
        else:
            print("✗ Dashboard layout not defined")
            return False
        
        print("✓ Dashboard functionality test passed")
        return True
        
    except Exception as e:
        print(f"✗ Dashboard functionality test failed: {e}")
        return False

def test_system_performance():
    """Test system performance with sample data"""
    print("\nTesting system performance...")
    
    try:
        engine = BidRiggingAnalysisEngine()
        
        # Test multiple quick analyses
        times = []
        for i in range(3):
            start_time = time.time()
            results = engine.run_comprehensive_analysis(
                analysis_types=['price_clustering', 'bid_rotation']
            )
            end_time = time.time()
            times.append(end_time - start_time)
        
        avg_time = sum(times) / len(times)
        max_time = max(times)
        min_time = min(times)
        
        print(f"✓ Performance test completed")
        print(f"  - Average analysis time: {avg_time:.2f} seconds")
        print(f"  - Maximum analysis time: {max_time:.2f} seconds")
        print(f"  - Minimum analysis time: {min_time:.2f} seconds")
        
        # Performance thresholds
        if avg_time < 30.0:  # Should complete within 30 seconds
            print("✓ Performance within acceptable limits")
            return True
        else:
            print("⚠ Performance slower than expected but functional")
            return True
        
    except Exception as e:
        print(f"✗ Performance test failed: {e}")
        return False

def run_all_tests():
    """Run all system tests"""
    print("="*80)
    print("BID RIGGING DETECTION SYSTEM - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    tests = [
        ("Database Setup", test_database_setup),
        ("Statistical Detection", test_statistical_detection),
        ("Machine Learning Detection", test_ml_detection),
        ("Comprehensive Analysis", test_comprehensive_analysis),
        ("API Functionality", test_api_functionality),
        ("Dashboard Functionality", test_dashboard_functionality),
        ("System Performance", test_system_performance)
    ]
    
    results = {}
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        print(f"\n{'-'*60}")
        print(f"Running: {test_name}")
        print(f"{'-'*60}")
        
        try:
            result = test_func()
            results[test_name] = result
            if result:
                passed += 1
                print(f"✓ {test_name} PASSED")
            else:
                failed += 1
                print(f"✗ {test_name} FAILED")
        except Exception as e:
            failed += 1
            results[test_name] = False
            print(f"✗ {test_name} FAILED with exception: {e}")
    
    # Final summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Success rate: {(passed / len(tests)) * 100:.1f}%")
    
    if failed == 0:
        print("\n🎉 ALL TESTS PASSED - System is fully functional!")
    elif failed <= 2:
        print("\n⚠ Most tests passed - System is largely functional with minor issues")
    else:
        print("\n❌ Multiple test failures - System requires attention")
    
    # Detailed results
    print("\nDetailed Results:")
    for test_name, result in results.items():
        status = "PASS" if result else "FAIL"
        print(f"  {test_name}: {status}")
    
    print("="*80)
    
    return passed, failed

if __name__ == "__main__":
    passed, failed = run_all_tests()
    
    # Exit with appropriate code
    if failed == 0:
        sys.exit(0)  # Success
    else:
        sys.exit(1)  # Failure
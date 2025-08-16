"""
Main application for the Bid Rigging Detection System
This script demonstrates the full capabilities of the system.
"""

import sys
import os
import argparse
import logging
from datetime import datetime
import json

# Add the workspace directory to the Python path
sys.path.insert(0, '/workspace')

from database import create_tables, reset_database
from data_loader import load_sample_data
from analysis_engine import BidRiggingAnalysisEngine, run_quick_analysis, run_full_system_analysis
from api import app as fastapi_app
from dashboard import app as dash_app

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_system():
    """Setup the system with database and sample data"""
    logger.info("Setting up Bid Rigging Detection System...")
    
    # Create database tables
    logger.info("Creating database tables...")
    create_tables()
    
    # Load sample data
    logger.info("Loading sample data...")
    try:
        load_sample_data()
        logger.info("Sample data loaded successfully")
    except Exception as e:
        logger.error(f"Error loading sample data: {e}")
        logger.info("Continuing without sample data...")

def run_demo_analysis():
    """Run a demonstration analysis"""
    logger.info("Running demonstration analysis...")
    
    try:
        # Initialize the analysis engine
        engine = BidRiggingAnalysisEngine()
        
        # Run comprehensive analysis
        logger.info("Running comprehensive analysis...")
        results = engine.run_comprehensive_analysis()
        
        # Display results summary
        print("\n" + "="*80)
        print("BID RIGGING DETECTION ANALYSIS RESULTS")
        print("="*80)
        
        summary = results.get('summary', {})
        print(f"Analysis Status: {summary.get('analysis_status', 'Unknown')}")
        print(f"Risk Assessment: {summary.get('risk_assessment', 'Unknown').upper()}")
        print(f"Total Contracts Analyzed: {summary.get('total_contracts_analyzed', 0)}")
        print(f"Total Methods Used: {summary.get('total_methods_used', 0)}")
        print(f"Total Alerts Generated: {summary.get('total_alerts_generated', 0)}")
        
        # Show key findings
        key_findings = summary.get('key_findings', [])
        if key_findings:
            print("\nKEY FINDINGS:")
            for i, finding in enumerate(key_findings, 1):
                print(f"{i}. {finding}")
        
        # Show recommendations
        recommendations = results.get('recommendations', [])
        if recommendations:
            print("\nRECOMMENDATIONS:")
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec.get('title', 'N/A')} ({rec.get('priority', 'unknown')} priority)")
                print(f"   {rec.get('description', 'N/A')}")
                print(f"   Timeline: {rec.get('timeline', 'N/A')}")
        
        # Show risk scores for top contracts
        combined_results = results.get('combined_results', {})
        contract_scores = combined_results.get('contract_risk_scores', {})
        
        if contract_scores:
            print("\nTOP HIGH-RISK CONTRACTS:")
            sorted_contracts = sorted(
                contract_scores.items(), 
                key=lambda x: x[1]['risk_score'], 
                reverse=True
            )[:10]
            
            for contract_id, scores in sorted_contracts:
                print(f"Contract {contract_id}: Risk Score = {scores['risk_score']:.3f}")
                print(f"  Evidence Count: {scores['evidence_count']}")
                print(f"  Statistical Detection: {scores['statistical_detection']}")
                print(f"  ML Detection: {scores['ml_detection']}")
                print(f"  Consensus: {scores['consensus']}")
                print()
        
        print("="*80)
        
        return results
        
    except Exception as e:
        logger.error(f"Error running demo analysis: {e}")
        return None

def run_quick_demo():
    """Run a quick demonstration"""
    logger.info("Running quick demonstration...")
    
    try:
        results = run_quick_analysis()
        
        print("\n" + "="*50)
        print("QUICK ANALYSIS RESULTS")
        print("="*50)
        
        summary = results.get('summary', {})
        print(f"Risk Level: {summary.get('risk_assessment', 'Unknown')}")
        print(f"Contracts Analyzed: {summary.get('total_contracts_analyzed', 0)}")
        print(f"Alerts Generated: {summary.get('total_alerts_generated', 0)}")
        
        key_findings = summary.get('key_findings', [])
        if key_findings:
            print("\nKey Findings:")
            for finding in key_findings:
                print(f"- {finding}")
        
        print("="*50)
        
        return results
        
    except Exception as e:
        logger.error(f"Error running quick demo: {e}")
        return None

def start_api_server():
    """Start the FastAPI server"""
    logger.info("Starting FastAPI server...")
    import uvicorn
    uvicorn.run(fastapi_app, host="0.0.0.0", port=8000, log_level="info")

def start_dashboard():
    """Start the Dash dashboard"""
    logger.info("Starting Dash dashboard...")
    dash_app.run_server(debug=False, host="0.0.0.0", port=8050)

def print_system_info():
    """Print system information and instructions"""
    print("\n" + "="*80)
    print("BID RIGGING DETECTION SYSTEM")
    print("="*80)
    print("A comprehensive system for detecting bid rigging patterns using")
    print("statistical analysis and machine learning techniques.")
    print()
    print("FEATURES:")
    print("• Price clustering detection")
    print("• Bid rotation pattern analysis")
    print("• Statistical outlier identification")
    print("• Geographic and temporal pattern analysis")
    print("• Machine learning anomaly detection")
    print("• Network analysis of firm relationships")
    print("• Comprehensive alerting system")
    print("• Web-based dashboard")
    print("• REST API for integration")
    print()
    print("USAGE:")
    print("• Analysis: python main.py --analysis [quick|full|demo]")
    print("• API Server: python main.py --api")
    print("• Dashboard: python main.py --dashboard")
    print("• Setup System: python main.py --setup")
    print("• Reset Database: python main.py --reset")
    print()
    print("ACCESS POINTS:")
    print("• API Documentation: http://localhost:8000/docs")
    print("• Web Dashboard: http://localhost:8050")
    print("• Health Check: http://localhost:8000/health")
    print("="*80)

def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(description="Bid Rigging Detection System")
    parser.add_argument('--setup', action='store_true', help='Setup system and load sample data')
    parser.add_argument('--reset', action='store_true', help='Reset database')
    parser.add_argument('--analysis', choices=['quick', 'full', 'demo'], help='Run analysis')
    parser.add_argument('--api', action='store_true', help='Start API server')
    parser.add_argument('--dashboard', action='store_true', help='Start dashboard')
    parser.add_argument('--info', action='store_true', help='Show system information')
    
    args = parser.parse_args()
    
    # If no arguments provided, show info
    if not any(vars(args).values()):
        print_system_info()
        return
    
    # Handle arguments
    if args.info:
        print_system_info()
    
    if args.reset:
        logger.info("Resetting database...")
        reset_database()
        logger.info("Database reset complete")
    
    if args.setup:
        setup_system()
    
    if args.analysis:
        if args.analysis == 'quick':
            run_quick_demo()
        elif args.analysis == 'full':
            run_full_system_analysis()
        elif args.analysis == 'demo':
            run_demo_analysis()
    
    if args.api:
        start_api_server()
    
    if args.dashboard:
        start_dashboard()

if __name__ == "__main__":
    main()
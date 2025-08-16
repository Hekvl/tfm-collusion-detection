"""
FastAPI backend for the Bid Rigging Detection System
"""

from fastapi import FastAPI, HTTPException, Depends, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import json
import logging

from database import get_db, create_tables
from models import (
    Contract, Firm, Bid, Alert, AnalysisResult,
    ContractCreate, ContractResponse,
    FirmCreate, FirmResponse,
    BidCreate, BidResponse,
    AlertResponse,
    DetectionRequest, DetectionResponse
)
from data_loader import DataLoader
from analysis_engine import BidRiggingAnalysisEngine, run_quick_analysis, run_full_system_analysis
from detection_algorithms import BidRiggingDetector
from ml_detection import MLBidRiggingDetector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Bid Rigging Detection System",
    description="Comprehensive system for detecting bid rigging patterns using statistical analysis and machine learning",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create tables on startup
@app.on_event("startup")
async def startup_event():
    create_tables()
    logger.info("Database tables created/verified")

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# =============================================================================
# Contract Management Endpoints
# =============================================================================

@app.post("/contracts/", response_model=ContractResponse)
async def create_contract(contract: ContractCreate, db: Session = Depends(get_db)):
    """Create a new contract"""
    try:
        db_contract = Contract(**contract.dict())
        db.add(db_contract)
        db.commit()
        db.refresh(db_contract)
        return db_contract
    except Exception as e:
        logger.error(f"Error creating contract: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/contracts/", response_model=List[ContractResponse])
async def list_contracts(
    skip: int = 0, 
    limit: int = 100, 
    zone: Optional[str] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    db: Session = Depends(get_db)
):
    """List contracts with optional filtering"""
    try:
        query = db.query(Contract)
        
        if zone:
            query = query.filter(Contract.zone == zone)
        if date_from:
            query = query.filter(Contract.date >= date_from)
        if date_to:
            query = query.filter(Contract.date <= date_to)
        
        contracts = query.offset(skip).limit(limit).all()
        return contracts
    except Exception as e:
        logger.error(f"Error listing contracts: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/contracts/{contract_id}", response_model=ContractResponse)
async def get_contract(contract_id: int, db: Session = Depends(get_db)):
    """Get a specific contract"""
    contract = db.query(Contract).filter(Contract.id == contract_id).first()
    if contract is None:
        raise HTTPException(status_code=404, detail="Contract not found")
    return contract

@app.get("/contracts/{contract_id}/bids", response_model=List[BidResponse])
async def get_contract_bids(contract_id: int, db: Session = Depends(get_db)):
    """Get all bids for a specific contract"""
    bids = db.query(Bid).filter(Bid.contract_id == contract_id).all()
    return bids

# =============================================================================
# Firm Management Endpoints
# =============================================================================

@app.post("/firms/", response_model=FirmResponse)
async def create_firm(firm: FirmCreate, db: Session = Depends(get_db)):
    """Create a new firm"""
    try:
        db_firm = Firm(**firm.dict())
        db.add(db_firm)
        db.commit()
        db.refresh(db_firm)
        return db_firm
    except Exception as e:
        logger.error(f"Error creating firm: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/firms/", response_model=List[FirmResponse])
async def list_firms(
    skip: int = 0, 
    limit: int = 100, 
    zone: Optional[str] = None,
    firm_type: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """List firms with optional filtering"""
    try:
        query = db.query(Firm)
        
        if zone:
            query = query.filter(Firm.zone == zone)
        if firm_type:
            query = query.filter(Firm.firm_type == firm_type)
        
        firms = query.offset(skip).limit(limit).all()
        return firms
    except Exception as e:
        logger.error(f"Error listing firms: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/firms/{firm_id}", response_model=FirmResponse)
async def get_firm(firm_id: int, db: Session = Depends(get_db)):
    """Get a specific firm"""
    firm = db.query(Firm).filter(Firm.id == firm_id).first()
    if firm is None:
        raise HTTPException(status_code=404, detail="Firm not found")
    return firm

@app.get("/firms/{firm_id}/bids", response_model=List[BidResponse])
async def get_firm_bids(firm_id: int, db: Session = Depends(get_db)):
    """Get all bids submitted by a specific firm"""
    bids = db.query(Bid).filter(Bid.firm_id == firm_id).all()
    return bids

# =============================================================================
# Bid Management Endpoints
# =============================================================================

@app.post("/bids/", response_model=BidResponse)
async def create_bid(bid: BidCreate, db: Session = Depends(get_db)):
    """Create a new bid"""
    try:
        db_bid = Bid(**bid.dict())
        db.add(db_bid)
        db.commit()
        db.refresh(db_bid)
        return db_bid
    except Exception as e:
        logger.error(f"Error creating bid: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/bids/", response_model=List[BidResponse])
async def list_bids(
    skip: int = 0, 
    limit: int = 100,
    contract_id: Optional[int] = None,
    firm_id: Optional[int] = None,
    winning_only: bool = False,
    db: Session = Depends(get_db)
):
    """List bids with optional filtering"""
    try:
        query = db.query(Bid)
        
        if contract_id:
            query = query.filter(Bid.contract_id == contract_id)
        if firm_id:
            query = query.filter(Bid.firm_id == firm_id)
        if winning_only:
            query = query.filter(Bid.is_winning_bid == True)
        
        bids = query.offset(skip).limit(limit).all()
        return bids
    except Exception as e:
        logger.error(f"Error listing bids: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# Alert Management Endpoints
# =============================================================================

@app.get("/alerts/", response_model=List[AlertResponse])
async def list_alerts(
    skip: int = 0, 
    limit: int = 100,
    severity: Optional[str] = None,
    alert_type: Optional[str] = None,
    resolved: Optional[bool] = None,
    db: Session = Depends(get_db)
):
    """List alerts with optional filtering"""
    try:
        query = db.query(Alert)
        
        if severity:
            query = query.filter(Alert.severity == severity)
        if alert_type:
            query = query.filter(Alert.alert_type == alert_type)
        if resolved is not None:
            query = query.filter(Alert.is_resolved == resolved)
        
        alerts = query.order_by(Alert.created_at.desc()).offset(skip).limit(limit).all()
        return alerts
    except Exception as e:
        logger.error(f"Error listing alerts: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.patch("/alerts/{alert_id}/resolve")
async def resolve_alert(
    alert_id: int, 
    resolution_notes: str = "",
    db: Session = Depends(get_db)
):
    """Mark an alert as resolved"""
    try:
        alert = db.query(Alert).filter(Alert.id == alert_id).first()
        if not alert:
            raise HTTPException(status_code=404, detail="Alert not found")
        
        alert.is_resolved = True
        alert.resolved_at = datetime.now()
        alert.resolution_notes = resolution_notes
        
        db.commit()
        return {"message": "Alert resolved successfully"}
    except Exception as e:
        logger.error(f"Error resolving alert: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# Detection and Analysis Endpoints
# =============================================================================

@app.post("/detection/run", response_model=Dict[str, Any])
async def run_detection(
    request: DetectionRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Run bid rigging detection analysis"""
    try:
        engine = BidRiggingAnalysisEngine()
        
        # Run analysis
        results = engine.run_comprehensive_analysis(
            contract_ids=request.contract_ids,
            firm_ids=request.firm_ids,
            date_from=request.date_from,
            date_to=request.date_to,
            zone=request.zone,
            analysis_types=request.analysis_types
        )
        
        return results
        
    except Exception as e:
        logger.error(f"Error running detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detection/quick")
async def run_quick_detection(zone: Optional[str] = None):
    """Run quick detection analysis on recent data"""
    try:
        results = run_quick_analysis(zone=zone)
        return results
    except Exception as e:
        logger.error(f"Error running quick detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detection/full")
async def run_full_detection():
    """Run comprehensive detection analysis on all data"""
    try:
        results = run_full_system_analysis()
        return results
    except Exception as e:
        logger.error(f"Error running full detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/detection/methods")
async def get_detection_methods():
    """Get available detection methods"""
    return {
        "statistical_methods": [
            "price_clustering",
            "bid_rotation",
            "statistical_outliers",
            "bid_suppression",
            "geographic_patterns",
            "temporal_patterns",
            "network_analysis",
            "price_escalation",
            "complementary_bidding"
        ],
        "ml_methods": [
            "isolation_forest",
            "one_class_svm",
            "local_outlier_factor",
            "clustering"
        ]
    }

@app.get("/analysis/history")
async def get_analysis_history(limit: int = 10, db: Session = Depends(get_db)):
    """Get history of previous analyses"""
    try:
        engine = BidRiggingAnalysisEngine()
        history = engine.get_analysis_history(limit=limit)
        return {"history": history}
    except Exception as e:
        logger.error(f"Error getting analysis history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# Data Management Endpoints
# =============================================================================

@app.post("/data/load")
async def load_sample_data(db: Session = Depends(get_db)):
    """Load sample data from CSV files"""
    try:
        loader = DataLoader()
        
        # Load firms
        try:
            loader.load_firms_from_csv("/workspace/Firm information.csv")
        except Exception as e:
            logger.warning(f"Could not load firm data: {e}")
        
        # Load bids
        try:
            loader.load_bids_from_csv("/workspace/Bid data v2.csv")
        except Exception as e:
            logger.warning(f"Could not load bid data: {e}")
        
        # Get summary
        summary = loader.get_data_summary()
        return {"message": "Data loaded successfully", "summary": summary}
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/data/summary")
async def get_data_summary(db: Session = Depends(get_db)):
    """Get summary of current data"""
    try:
        contracts_count = db.query(Contract).count()
        firms_count = db.query(Firm).count()
        bids_count = db.query(Bid).count()
        alerts_count = db.query(Alert).count()
        
        # Get recent activity
        recent_contracts = db.query(Contract).order_by(Contract.date.desc()).limit(5).all()
        recent_alerts = db.query(Alert).order_by(Alert.created_at.desc()).limit(5).all()
        
        return {
            "counts": {
                "contracts": contracts_count,
                "firms": firms_count,
                "bids": bids_count,
                "alerts": alerts_count
            },
            "recent_activity": {
                "recent_contracts": [
                    {
                        "id": c.id,
                        "contract_number": c.contract_number,
                        "date": c.date.isoformat() if c.date else None,
                        "zone": c.zone
                    } for c in recent_contracts
                ],
                "recent_alerts": [
                    {
                        "id": a.id,
                        "alert_type": a.alert_type,
                        "severity": a.severity,
                        "created_at": a.created_at.isoformat() if a.created_at else None
                    } for a in recent_alerts
                ]
            }
        }
    except Exception as e:
        logger.error(f"Error getting data summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# Statistics and Reporting Endpoints
# =============================================================================

@app.get("/stats/overview")
async def get_overview_stats(db: Session = Depends(get_db)):
    """Get overview statistics"""
    try:
        # Basic counts
        total_contracts = db.query(Contract).count()
        total_firms = db.query(Firm).count()
        total_bids = db.query(Bid).count()
        
        # Alert statistics
        total_alerts = db.query(Alert).count()
        unresolved_alerts = db.query(Alert).filter(Alert.is_resolved == False).count()
        high_severity_alerts = db.query(Alert).filter(Alert.severity == 'high').count()
        
        # Bidding statistics
        avg_bids_per_contract = total_bids / total_contracts if total_contracts > 0 else 0
        
        # Zone statistics
        zone_stats = db.query(Contract.zone, db.func.count(Contract.id)).group_by(Contract.zone).all()
        
        # Recent activity (last 30 days)
        thirty_days_ago = datetime.now() - timedelta(days=30)
        recent_contracts = db.query(Contract).filter(Contract.date >= thirty_days_ago).count()
        recent_alerts = db.query(Alert).filter(Alert.created_at >= thirty_days_ago).count()
        
        return {
            "totals": {
                "contracts": total_contracts,
                "firms": total_firms,
                "bids": total_bids,
                "alerts": total_alerts
            },
            "alerts": {
                "unresolved": unresolved_alerts,
                "high_severity": high_severity_alerts,
                "resolution_rate": (total_alerts - unresolved_alerts) / total_alerts if total_alerts > 0 else 0
            },
            "bidding": {
                "avg_bids_per_contract": round(avg_bids_per_contract, 2)
            },
            "zones": {
                zone: count for zone, count in zone_stats
            },
            "recent_activity": {
                "contracts_last_30_days": recent_contracts,
                "alerts_last_30_days": recent_alerts
            }
        }
    except Exception as e:
        logger.error(f"Error getting overview stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats/risk-scores")
async def get_risk_scores(limit: int = 20, db: Session = Depends(get_db)):
    """Get risk scores for contracts"""
    try:
        # Get recent analysis results
        recent_analysis = db.query(AnalysisResult).filter(
            AnalysisResult.analysis_type == 'comprehensive'
        ).order_by(AnalysisResult.created_at.desc()).first()
        
        if not recent_analysis:
            return {"message": "No analysis results available", "risk_scores": []}
        
        try:
            result_data = json.loads(recent_analysis.result_data)
            contract_risk_scores = result_data.get('combined_results', {}).get('contract_risk_scores', {})
            
            # Convert to list and sort by risk score
            risk_scores = [
                {
                    "contract_id": int(contract_id),
                    "risk_score": scores["risk_score"],
                    "evidence_count": scores["evidence_count"],
                    "statistical_detection": scores["statistical_detection"],
                    "ml_detection": scores["ml_detection"],
                    "consensus": scores["consensus"]
                }
                for contract_id, scores in contract_risk_scores.items()
            ]
            
            # Sort by risk score descending
            risk_scores.sort(key=lambda x: x["risk_score"], reverse=True)
            
            return {
                "analysis_date": recent_analysis.created_at.isoformat(),
                "risk_scores": risk_scores[:limit]
            }
            
        except json.JSONDecodeError:
            return {"error": "Could not parse analysis results", "risk_scores": []}
        
    except Exception as e:
        logger.error(f"Error getting risk scores: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# System Configuration Endpoints
# =============================================================================

@app.get("/config/thresholds")
async def get_detection_thresholds():
    """Get current detection thresholds"""
    return {
        "risk_score_high": 0.7,
        "risk_score_medium": 0.4,
        "confidence_threshold": 0.6,
        "consensus_threshold": 2,
        "price_clustering_cv_threshold": 0.1,
        "bid_rotation_regularity_threshold": 0.7,
        "market_dominance_threshold": 0.6
    }

@app.get("/config/zones")
async def get_available_zones(db: Session = Depends(get_db)):
    """Get list of available zones"""
    try:
        zones = db.query(Contract.zone).distinct().all()
        zone_list = [zone[0] for zone in zones if zone[0] is not None]
        return {"zones": sorted(zone_list)}
    except Exception as e:
        logger.error(f"Error getting zones: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/config/firm-types")
async def get_firm_types(db: Session = Depends(get_db)):
    """Get list of firm types"""
    try:
        types = db.query(Firm.firm_type).distinct().all()
        type_list = [t[0] for t in types if t[0] is not None]
        return {"firm_types": sorted(type_list)}
    except Exception as e:
        logger.error(f"Error getting firm types: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Error handlers
@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
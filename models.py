"""
Core data models for the Bid Rigging Detection System
"""

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship

Base = declarative_base()

class Contract(Base):
    """Contract entity representing a bidding opportunity"""
    __tablename__ = "contracts"
    
    id = Column(Integer, primary_key=True, index=True)
    contract_number = Column(String(100), unique=True, index=True)
    date = Column(DateTime, default=datetime.utcnow)
    zone = Column(String(50))
    description = Column(Text)
    estimated_value = Column(Float)
    contract_type = Column(String(50))
    location = Column(String(200))
    
    # Relationships
    bids = relationship("Bid", back_populates="contract")
    alerts = relationship("Alert", back_populates="contract")

class Firm(Base):
    """Firm entity representing bidding companies"""
    __tablename__ = "firms"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, index=True)
    zone = Column(String(50))
    firm_type = Column(String(20))  # Big, Medium, Small
    registration_number = Column(String(50))
    address = Column(Text)
    phone = Column(String(20))
    email = Column(String(100))
    is_active = Column(Boolean, default=True)
    
    # Relationships
    bids = relationship("Bid", back_populates="firm")

class Bid(Base):
    """Bid entity representing individual bid submissions"""
    __tablename__ = "bids"
    
    id = Column(Integer, primary_key=True, index=True)
    contract_id = Column(Integer, ForeignKey("contracts.id"))
    firm_id = Column(Integer, ForeignKey("firms.id"))
    bid_amount = Column(Float, nullable=False)
    submission_time = Column(DateTime, default=datetime.utcnow)
    is_winning_bid = Column(Boolean, default=False)
    bid_rank = Column(Integer)  # 1 = lowest bid, 2 = second lowest, etc.
    
    # Calculated fields for analysis
    price_ratio_to_min = Column(Float)  # Ratio to minimum bid in same contract
    price_ratio_to_estimate = Column(Float)  # Ratio to estimated value
    
    # Relationships
    contract = relationship("Contract", back_populates="bids")
    firm = relationship("Firm", back_populates="bids")

class Alert(Base):
    """Alert entity for suspicious bidding patterns"""
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, index=True)
    contract_id = Column(Integer, ForeignKey("contracts.id"))
    alert_type = Column(String(50))  # price_clustering, bid_rotation, etc.
    severity = Column(String(20))  # low, medium, high, critical
    description = Column(Text)
    confidence_score = Column(Float)  # 0.0 to 1.0
    created_at = Column(DateTime, default=datetime.utcnow)
    is_resolved = Column(Boolean, default=False)
    resolved_at = Column(DateTime)
    resolution_notes = Column(Text)
    
    # Relationships
    contract = relationship("Contract", back_populates="alerts")

class AnalysisResult(Base):
    """Analysis result entity for storing detection algorithm outputs"""
    __tablename__ = "analysis_results"
    
    id = Column(Integer, primary_key=True, index=True)
    analysis_type = Column(String(50))
    target_type = Column(String(20))  # contract, firm, zone
    target_id = Column(String(50))
    result_data = Column(Text)  # JSON data
    risk_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

# Pydantic models for API
class ContractBase(BaseModel):
    contract_number: str
    date: datetime
    zone: Optional[str] = None
    description: Optional[str] = None
    estimated_value: Optional[float] = None
    contract_type: Optional[str] = None
    location: Optional[str] = None

class ContractCreate(ContractBase):
    pass

class ContractResponse(ContractBase):
    id: int
    
    class Config:
        from_attributes = True

class FirmBase(BaseModel):
    name: str
    zone: Optional[str] = None
    firm_type: Optional[str] = None
    registration_number: Optional[str] = None
    address: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    is_active: bool = True

class FirmCreate(FirmBase):
    pass

class FirmResponse(FirmBase):
    id: int
    
    class Config:
        from_attributes = True

class BidBase(BaseModel):
    contract_id: int
    firm_id: int
    bid_amount: float
    submission_time: Optional[datetime] = None

class BidCreate(BidBase):
    pass

class BidResponse(BidBase):
    id: int
    is_winning_bid: bool
    bid_rank: Optional[int] = None
    price_ratio_to_min: Optional[float] = None
    price_ratio_to_estimate: Optional[float] = None
    
    class Config:
        from_attributes = True

class AlertBase(BaseModel):
    contract_id: int
    alert_type: str
    severity: str
    description: str
    confidence_score: float

class AlertCreate(AlertBase):
    pass

class AlertResponse(AlertBase):
    id: int
    created_at: datetime
    is_resolved: bool
    resolved_at: Optional[datetime] = None
    resolution_notes: Optional[str] = None
    
    class Config:
        from_attributes = True

class DetectionRequest(BaseModel):
    """Request model for running detection algorithms"""
    analysis_types: List[str] = Field(default=["all"])
    contract_ids: Optional[List[int]] = None
    firm_ids: Optional[List[int]] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    zone: Optional[str] = None

class DetectionResponse(BaseModel):
    """Response model for detection results"""
    total_contracts_analyzed: int
    total_bids_analyzed: int
    alerts_generated: int
    risk_scores: dict
    summary: dict
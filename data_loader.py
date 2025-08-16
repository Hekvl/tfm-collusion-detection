"""
Data loader for importing existing CSV data into the bid rigging detection system
"""

import pandas as pd
import numpy as np
from datetime import datetime
from sqlalchemy.orm import Session
from database import SessionLocal, create_tables
from models import Contract, Firm, Bid, Alert

class DataLoader:
    """Load and process bid data from CSV files"""
    
    def __init__(self):
        self.db = SessionLocal()
    
    def load_firms_from_csv(self, csv_path: str):
        """Load firm information from CSV file"""
        try:
            df = pd.read_csv(csv_path, sep=';')
            
            for _, row in df.iterrows():
                # Check if firm already exists
                existing_firm = self.db.query(Firm).filter(Firm.name == row['Firm']).first()
                if existing_firm:
                    continue
                
                firm = Firm(
                    name=row['Firm'],
                    zone=row['Zone'],
                    firm_type=row['Type']
                )
                self.db.add(firm)
            
            self.db.commit()
            print(f"Successfully loaded firms from {csv_path}")
            
        except Exception as e:
            print(f"Error loading firms: {e}")
            self.db.rollback()
    
    def load_bids_from_csv(self, csv_path: str):
        """Load bid data from CSV file"""
        try:
            df = pd.read_csv(csv_path, sep=';')
            
            for _, row in df.iterrows():
                # Create contract if it doesn't exist
                contract = self.db.query(Contract).filter(
                    Contract.contract_number == str(row['Contract'])
                ).first()
                
                if not contract:
                    # Parse date
                    try:
                        date_obj = datetime.strptime(row['Date'], '%d/%m/%Y')
                    except:
                        date_obj = datetime.now()
                    
                    contract = Contract(
                        contract_number=str(row['Contract']),
                        date=date_obj,
                        zone=row['Zone']
                    )
                    self.db.add(contract)
                    self.db.flush()  # Get the ID
                
                # Process bids for this contract
                bid_columns = [col for col in df.columns if col.startswith('Firm') or col.startswith('Bid')]
                
                # Group firm and bid columns
                firms = []
                bids = []
                
                for i, col in enumerate(bid_columns):
                    if col.startswith('Firm') and pd.notna(row[col]) and row[col] != '':
                        firm_name = row[col]
                        # Find corresponding bid column
                        if i + 1 < len(bid_columns) and bid_columns[i + 1].startswith('Bid'):
                            bid_amount = row[bid_columns[i + 1]]
                            if pd.notna(bid_amount) and bid_amount != '':
                                firms.append(firm_name)
                                bids.append(float(bid_amount))
                
                # Create bid records
                for firm_name, bid_amount in zip(firms, bids):
                    # Get or create firm
                    firm = self.db.query(Firm).filter(Firm.name == firm_name).first()
                    if not firm:
                        firm = Firm(name=firm_name)
                        self.db.add(firm)
                        self.db.flush()
                    
                    # Check if bid already exists
                    existing_bid = self.db.query(Bid).filter(
                        Bid.contract_id == contract.id,
                        Bid.firm_id == firm.id
                    ).first()
                    
                    if existing_bid:
                        continue
                    
                    bid = Bid(
                        contract_id=contract.id,
                        firm_id=firm.id,
                        bid_amount=bid_amount,
                        submission_time=contract.date
                    )
                    self.db.add(bid)
            
            self.db.commit()
            self._calculate_bid_metrics()
            print(f"Successfully loaded bids from {csv_path}")
            
        except Exception as e:
            print(f"Error loading bids: {e}")
            self.db.rollback()
    
    def _calculate_bid_metrics(self):
        """Calculate bid metrics like rankings and ratios"""
        try:
            contracts = self.db.query(Contract).all()
            
            for contract in contracts:
                bids = self.db.query(Bid).filter(Bid.contract_id == contract.id).all()
                
                if not bids:
                    continue
                
                # Sort bids by amount
                sorted_bids = sorted(bids, key=lambda x: x.bid_amount)
                min_bid = sorted_bids[0].bid_amount
                
                # Update bid rankings and ratios
                for i, bid in enumerate(sorted_bids):
                    bid.bid_rank = i + 1
                    bid.is_winning_bid = (i == 0)  # Lowest bid wins
                    bid.price_ratio_to_min = bid.bid_amount / min_bid
                    
                    if contract.estimated_value:
                        bid.price_ratio_to_estimate = bid.bid_amount / contract.estimated_value
            
            self.db.commit()
            print("Bid metrics calculated successfully")
            
        except Exception as e:
            print(f"Error calculating bid metrics: {e}")
            self.db.rollback()
    
    def get_data_summary(self):
        """Get summary of loaded data"""
        try:
            contract_count = self.db.query(Contract).count()
            firm_count = self.db.query(Firm).count()
            bid_count = self.db.query(Bid).count()
            
            return {
                "contracts": contract_count,
                "firms": firm_count,
                "bids": bid_count,
                "avg_bids_per_contract": bid_count / contract_count if contract_count > 0 else 0
            }
        except Exception as e:
            print(f"Error getting data summary: {e}")
            return {}
    
    def export_to_csv(self, output_path: str):
        """Export current data to CSV format"""
        try:
            # Query all bids with related data
            query = """
            SELECT 
                c.contract_number,
                c.date,
                c.zone,
                f.name as firm_name,
                b.bid_amount,
                b.bid_rank,
                b.is_winning_bid,
                b.price_ratio_to_min
            FROM bids b
            JOIN contracts c ON b.contract_id = c.id
            JOIN firms f ON b.firm_id = f.id
            ORDER BY c.contract_number, b.bid_rank
            """
            
            df = pd.read_sql(query, self.db.bind)
            df.to_csv(output_path, index=False)
            print(f"Data exported to {output_path}")
            
        except Exception as e:
            print(f"Error exporting data: {e}")
    
    def __del__(self):
        """Close database connection"""
        if hasattr(self, 'db'):
            self.db.close()

def load_sample_data():
    """Load the existing sample data files"""
    create_tables()
    
    loader = DataLoader()
    
    # Load firms first
    try:
        loader.load_firms_from_csv("/workspace/Firm information.csv")
    except Exception as e:
        print(f"Could not load firm information: {e}")
    
    # Load bid data
    try:
        loader.load_bids_from_csv("/workspace/Bid data v2.csv")
    except Exception as e:
        print(f"Could not load bid data: {e}")
    
    # Print summary
    summary = loader.get_data_summary()
    print("\nData Loading Summary:")
    print(f"Contracts: {summary.get('contracts', 0)}")
    print(f"Firms: {summary.get('firms', 0)}")
    print(f"Bids: {summary.get('bids', 0)}")
    print(f"Average bids per contract: {summary.get('avg_bids_per_contract', 0):.2f}")

if __name__ == "__main__":
    load_sample_data()
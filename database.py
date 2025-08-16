"""
Database configuration and management for the Bid Rigging Detection System
"""

import os
from sqlalchemy import create_engine, MetaData
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from models import Base, Contract, Firm, Bid, Alert, AnalysisResult

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./bid_rigging_detection.db")

# Create engine
engine = create_engine(
    DATABASE_URL, 
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)

# Create SessionLocal class
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_tables():
    """Create all database tables"""
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully!")

def drop_tables():
    """Drop all database tables"""
    Base.metadata.drop_all(bind=engine)
    print("Database tables dropped successfully!")

def reset_database():
    """Reset the database by dropping and recreating all tables"""
    drop_tables()
    create_tables()
    print("Database reset completed!")

class DatabaseManager:
    """Database management utilities"""
    
    def __init__(self):
        self.engine = engine
        self.SessionLocal = SessionLocal
    
    def get_session(self):
        """Get a database session"""
        return SessionLocal()
    
    def execute_query(self, query):
        """Execute a raw SQL query"""
        with self.engine.connect() as connection:
            result = connection.execute(query)
            return result.fetchall()
    
    def get_table_info(self):
        """Get information about database tables"""
        metadata = MetaData()
        metadata.reflect(bind=self.engine)
        
        table_info = {}
        for table_name in metadata.tables:
            table = metadata.tables[table_name]
            columns = [{"name": col.name, "type": str(col.type)} for col in table.columns]
            table_info[table_name] = {
                "columns": columns,
                "row_count": self._get_row_count(table_name)
            }
        
        return table_info
    
    def _get_row_count(self, table_name):
        """Get row count for a table"""
        try:
            with self.engine.connect() as connection:
                result = connection.execute(f"SELECT COUNT(*) FROM {table_name}")
                return result.fetchone()[0]
        except:
            return 0
    
    def backup_database(self, backup_path):
        """Create a backup of the database"""
        if "sqlite" in DATABASE_URL:
            import shutil
            db_path = DATABASE_URL.replace("sqlite:///", "")
            shutil.copy2(db_path, backup_path)
            print(f"Database backed up to {backup_path}")
        else:
            print("Backup functionality not implemented for non-SQLite databases")
    
    def restore_database(self, backup_path):
        """Restore database from backup"""
        if "sqlite" in DATABASE_URL:
            import shutil
            db_path = DATABASE_URL.replace("sqlite:///", "")
            shutil.copy2(backup_path, db_path)
            print(f"Database restored from {backup_path}")
        else:
            print("Restore functionality not implemented for non-SQLite databases")

# Initialize database manager
db_manager = DatabaseManager()

if __name__ == "__main__":
    # Create tables when script is run directly
    create_tables()
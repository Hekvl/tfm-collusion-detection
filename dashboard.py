"""
Comprehensive Web Dashboard for Bid Rigging Detection System
"""

import dash
from dash import dcc, html, Input, Output, State, dash_table, callback_context
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import requests
from typing import Dict, List
import logging

from database import SessionLocal
from models import Contract, Firm, Bid, Alert, AnalysisResult
from analysis_engine import BidRiggingAnalysisEngine, run_quick_analysis

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Bid Rigging Detection System"

# Color scheme
COLORS = {
    'primary': '#007bff',
    'secondary': '#6c757d',
    'success': '#28a745',
    'danger': '#dc3545',
    'warning': '#ffc107',
    'info': '#17a2b8',
    'light': '#f8f9fa',
    'dark': '#343a40'
}

# Database session
db = SessionLocal()

def get_data_summary():
    """Get summary statistics from database"""
    try:
        contracts_count = db.query(Contract).count()
        firms_count = db.query(Firm).count()
        bids_count = db.query(Bid).count()
        alerts_count = db.query(Alert).count()
        unresolved_alerts = db.query(Alert).filter(Alert.is_resolved == False).count()
        
        return {
            'contracts': contracts_count,
            'firms': firms_count,
            'bids': bids_count,
            'alerts': alerts_count,
            'unresolved_alerts': unresolved_alerts
        }
    except Exception as e:
        logger.error(f"Error getting data summary: {e}")
        return {
            'contracts': 0,
            'firms': 0,
            'bids': 0,
            'alerts': 0,
            'unresolved_alerts': 0
        }

def create_navbar():
    """Create navigation bar"""
    return dbc.NavbarSimple(
        children=[
            dbc.NavItem(dbc.NavLink("Dashboard", href="#", id="nav-dashboard")),
            dbc.NavItem(dbc.NavLink("Analysis", href="#", id="nav-analysis")),
            dbc.NavItem(dbc.NavLink("Alerts", href="#", id="nav-alerts")),
            dbc.NavItem(dbc.NavLink("Reports", href="#", id="nav-reports"))
        ],
        brand="🔍 Bid Rigging Detection System",
        brand_href="#",
        color="primary",
        dark=True,
        fluid=True,
    )

def create_summary_cards():
    """Create summary statistics cards"""
    data = get_data_summary()
    
    cards = [
        dbc.Card([
            dbc.CardBody([
                html.H4(data['contracts'], className="card-title text-center"),
                html.P("Contracts", className="card-text text-center")
            ])
        ], color="primary", outline=True, className="mb-3"),
        
        dbc.Card([
            dbc.CardBody([
                html.H4(data['firms'], className="card-title text-center"),
                html.P("Firms", className="card-text text-center")
            ])
        ], color="info", outline=True, className="mb-3"),
        
        dbc.Card([
            dbc.CardBody([
                html.H4(data['bids'], className="card-title text-center"),
                html.P("Bids", className="card-text text-center")
            ])
        ], color="success", outline=True, className="mb-3"),
        
        dbc.Card([
            dbc.CardBody([
                html.H4(data['unresolved_alerts'], className="card-title text-center"),
                html.P("Unresolved Alerts", className="card-text text-center")
            ])
        ], color="warning" if data['unresolved_alerts'] > 0 else "secondary", outline=True, className="mb-3")
    ]
    
    return dbc.Row([
        dbc.Col(card, width=3) for card in cards
    ])

def create_risk_assessment_chart():
    """Create risk assessment visualization"""
    try:
        # Get recent analysis results
        recent_analysis = db.query(AnalysisResult).filter(
            AnalysisResult.analysis_type == 'comprehensive'
        ).order_by(AnalysisResult.created_at.desc()).first()
        
        if not recent_analysis:
            return dcc.Graph(
                figure=go.Figure().add_annotation(
                    text="No analysis data available",
                    x=0.5, y=0.5, showarrow=False
                ),
                id="risk-assessment-chart"
            )
        
        result_data = json.loads(recent_analysis.result_data)
        contract_scores = result_data.get('combined_results', {}).get('contract_risk_scores', {})
        
        if not contract_scores:
            return dcc.Graph(
                figure=go.Figure().add_annotation(
                    text="No risk score data available",
                    x=0.5, y=0.5, showarrow=False
                ),
                id="risk-assessment-chart"
            )
        
        # Prepare data for visualization
        risk_data = []
        for contract_id, scores in contract_scores.items():
            risk_data.append({
                'contract_id': int(contract_id),
                'risk_score': scores['risk_score'],
                'evidence_count': scores['evidence_count'],
                'consensus': scores['consensus']
            })
        
        df = pd.DataFrame(risk_data)
        df = df.sort_values('risk_score', ascending=False).head(20)
        
        # Create bar chart
        fig = px.bar(
            df, 
            x='contract_id', 
            y='risk_score',
            color='evidence_count',
            title="Top 20 High-Risk Contracts",
            labels={'risk_score': 'Risk Score', 'contract_id': 'Contract ID'},
            color_continuous_scale='Reds'
        )
        
        fig.update_layout(
            height=400,
            showlegend=True,
            xaxis_title="Contract ID",
            yaxis_title="Risk Score"
        )
        
        return dcc.Graph(figure=fig, id="risk-assessment-chart")
        
    except Exception as e:
        logger.error(f"Error creating risk assessment chart: {e}")
        return dcc.Graph(
            figure=go.Figure().add_annotation(
                text=f"Error loading risk data: {str(e)}",
                x=0.5, y=0.5, showarrow=False
            ),
            id="risk-assessment-chart"
        )

def create_alerts_timeline():
    """Create alerts timeline visualization"""
    try:
        alerts = db.query(Alert).order_by(Alert.created_at.desc()).limit(50).all()
        
        if not alerts:
            return dcc.Graph(
                figure=go.Figure().add_annotation(
                    text="No alerts data available",
                    x=0.5, y=0.5, showarrow=False
                ),
                id="alerts-timeline"
            )
        
        # Prepare data
        alert_data = []
        for alert in alerts:
            alert_data.append({
                'date': alert.created_at.date() if alert.created_at else datetime.now().date(),
                'severity': alert.severity,
                'alert_type': alert.alert_type,
                'confidence': alert.confidence_score
            })
        
        df = pd.DataFrame(alert_data)
        
        # Group by date and severity
        timeline_data = df.groupby(['date', 'severity']).size().reset_index(name='count')
        
        # Create timeline chart
        fig = px.bar(
            timeline_data,
            x='date',
            y='count',
            color='severity',
            title="Alerts Timeline (Last 50 Alerts)",
            color_discrete_map={
                'critical': COLORS['danger'],
                'high': COLORS['warning'],
                'medium': COLORS['info'],
                'low': COLORS['secondary']
            }
        )
        
        fig.update_layout(
            height=400,
            xaxis_title="Date",
            yaxis_title="Number of Alerts"
        )
        
        return dcc.Graph(figure=fig, id="alerts-timeline")
        
    except Exception as e:
        logger.error(f"Error creating alerts timeline: {e}")
        return dcc.Graph(
            figure=go.Figure().add_annotation(
                text=f"Error loading alerts data: {str(e)}",
                x=0.5, y=0.5, showarrow=False
            ),
            id="alerts-timeline"
        )

def create_detection_methods_chart():
    """Create detection methods effectiveness chart"""
    try:
        # Get recent analysis results
        recent_analysis = db.query(AnalysisResult).filter(
            AnalysisResult.analysis_type == 'comprehensive'
        ).order_by(AnalysisResult.created_at.desc()).first()
        
        if not recent_analysis:
            return dcc.Graph(
                figure=go.Figure().add_annotation(
                    text="No analysis data available",
                    x=0.5, y=0.5, showarrow=False
                ),
                id="detection-methods-chart"
            )
        
        result_data = json.loads(recent_analysis.result_data)
        statistical_results = result_data.get('statistical_analysis', {}).get('analysis_results', {})
        
        # Extract scores from different methods
        methods_data = []
        for method, results in statistical_results.items():
            if 'error' not in results:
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
                else:
                    score = 0.0
                
                methods_data.append({
                    'method': method.replace('_', ' ').title(),
                    'score': score,
                    'detection_count': len(results.get('suspicious_contracts', results.get('suspicious_patterns', [])))
                })
        
        if not methods_data:
            return dcc.Graph(
                figure=go.Figure().add_annotation(
                    text="No detection methods data available",
                    x=0.5, y=0.5, showarrow=False
                ),
                id="detection-methods-chart"
            )
        
        df = pd.DataFrame(methods_data)
        
        # Create horizontal bar chart
        fig = px.bar(
            df,
            x='score',
            y='method',
            orientation='h',
            title="Detection Methods Effectiveness",
            labels={'score': 'Detection Score', 'method': 'Detection Method'},
            color='score',
            color_continuous_scale='RdYlGn'
        )
        
        fig.update_layout(
            height=400,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return dcc.Graph(figure=fig, id="detection-methods-chart")
        
    except Exception as e:
        logger.error(f"Error creating detection methods chart: {e}")
        return dcc.Graph(
            figure=go.Figure().add_annotation(
                text=f"Error loading detection data: {str(e)}",
                x=0.5, y=0.5, showarrow=False
            ),
            id="detection-methods-chart"
        )

def create_zone_analysis_chart():
    """Create zone-based analysis chart"""
    try:
        # Get contract distribution by zone
        zone_data = db.query(Contract.zone, db.func.count(Contract.id)).group_by(Contract.zone).all()
        
        if not zone_data:
            return dcc.Graph(
                figure=go.Figure().add_annotation(
                    text="No zone data available",
                    x=0.5, y=0.5, showarrow=False
                ),
                id="zone-analysis-chart"
            )
        
        # Prepare data
        zones = [item[0] for item in zone_data if item[0] is not None]
        counts = [item[1] for item in zone_data if item[0] is not None]
        
        # Create pie chart
        fig = px.pie(
            values=counts,
            names=zones,
            title="Contract Distribution by Zone"
        )
        
        fig.update_layout(height=400)
        
        return dcc.Graph(figure=fig, id="zone-analysis-chart")
        
    except Exception as e:
        logger.error(f"Error creating zone analysis chart: {e}")
        return dcc.Graph(
            figure=go.Figure().add_annotation(
                text=f"Error loading zone data: {str(e)}",
                x=0.5, y=0.5, showarrow=False
            ),
            id="zone-analysis-chart"
        )

def create_analysis_controls():
    """Create analysis control panel"""
    return dbc.Card([
        dbc.CardHeader("Run Analysis"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Label("Analysis Type:"),
                    dcc.Dropdown(
                        id="analysis-type-dropdown",
                        options=[
                            {"label": "Quick Analysis", "value": "quick"},
                            {"label": "Full System Analysis", "value": "full"},
                            {"label": "Custom Analysis", "value": "custom"}
                        ],
                        value="quick"
                    )
                ], width=6),
                dbc.Col([
                    dbc.Label("Zone Filter:"),
                    dcc.Dropdown(
                        id="zone-filter-dropdown",
                        options=[],  # Will be populated dynamically
                        placeholder="Select zone (optional)"
                    )
                ], width=6)
            ], className="mb-3"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Button(
                        "Run Analysis",
                        id="run-analysis-btn",
                        color="primary",
                        className="w-100"
                    )
                ], width=12)
            ]),
            
            html.Div(id="analysis-status", className="mt-3"),
            
            dcc.Store(id="analysis-results-store")
        ])
    ], className="mb-4")

def create_alerts_table():
    """Create alerts table"""
    try:
        alerts = db.query(Alert).order_by(Alert.created_at.desc()).limit(20).all()
        
        alert_data = []
        for alert in alerts:
            alert_data.append({
                'ID': alert.id,
                'Type': alert.alert_type,
                'Severity': alert.severity,
                'Contract': alert.contract_id,
                'Confidence': f"{alert.confidence_score:.3f}" if alert.confidence_score else "N/A",
                'Created': alert.created_at.strftime('%Y-%m-%d %H:%M') if alert.created_at else "N/A",
                'Status': "Resolved" if alert.is_resolved else "Open"
            })
        
        return dash_table.DataTable(
            id="alerts-table",
            data=alert_data,
            columns=[
                {"name": col, "id": col} for col in alert_data[0].keys() if alert_data
            ],
            style_cell={'textAlign': 'left'},
            style_data_conditional=[
                {
                    'if': {'filter_query': '{Severity} = critical'},
                    'backgroundColor': '#f8d7da',
                    'color': 'black',
                },
                {
                    'if': {'filter_query': '{Severity} = high'},
                    'backgroundColor': '#fff3cd',
                    'color': 'black',
                },
                {
                    'if': {'filter_query': '{Status} = Open'},
                    'fontWeight': 'bold'
                }
            ],
            sort_action="native",
            page_size=20
        )
    except Exception as e:
        logger.error(f"Error creating alerts table: {e}")
        return html.Div(f"Error loading alerts: {str(e)}")

# Layout
app.layout = dbc.Container([
    dcc.Location(id='url', refresh=False),
    
    create_navbar(),
    
    html.Br(),
    
    # Summary Cards
    create_summary_cards(),
    
    html.Br(),
    
    # Analysis Controls
    create_analysis_controls(),
    
    # Main Content
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Risk Assessment"),
                dbc.CardBody([
                    create_risk_assessment_chart()
                ])
            ])
        ], width=8),
        
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Zone Distribution"),
                dbc.CardBody([
                    create_zone_analysis_chart()
                ])
            ])
        ], width=4)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Alerts Timeline"),
                dbc.CardBody([
                    create_alerts_timeline()
                ])
            ])
        ], width=6),
        
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Detection Methods Effectiveness"),
                dbc.CardBody([
                    create_detection_methods_chart()
                ])
            ])
        ], width=6)
    ], className="mb-4"),
    
    # Alerts Table
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Recent Alerts"),
                dbc.CardBody([
                    create_alerts_table()
                ])
            ])
        ], width=12)
    ]),
    
    # Refresh interval
    dcc.Interval(
        id='interval-component',
        interval=30*1000,  # Update every 30 seconds
        n_intervals=0
    )
    
], fluid=True)

# Callbacks
@app.callback(
    Output('zone-filter-dropdown', 'options'),
    Input('interval-component', 'n_intervals')
)
def update_zone_options(n):
    """Update zone filter options"""
    try:
        zones = db.query(Contract.zone).distinct().all()
        zone_list = [zone[0] for zone in zones if zone[0] is not None]
        return [{"label": zone, "value": zone} for zone in sorted(zone_list)]
    except:
        return []

@app.callback(
    [Output('analysis-status', 'children'),
     Output('analysis-results-store', 'data')],
    Input('run-analysis-btn', 'n_clicks'),
    [State('analysis-type-dropdown', 'value'),
     State('zone-filter-dropdown', 'value')]
)
def run_analysis(n_clicks, analysis_type, zone_filter):
    """Run analysis based on user selection"""
    if n_clicks is None:
        return "", {}
    
    try:
        # Show loading message
        loading_alert = dbc.Alert(
            "Running analysis... Please wait.",
            color="info",
            className="d-flex align-items-center"
        )
        
        if analysis_type == "quick":
            results = run_quick_analysis(zone=zone_filter)
        elif analysis_type == "full":
            engine = BidRiggingAnalysisEngine()
            results = engine.run_comprehensive_analysis()
        else:  # custom
            engine = BidRiggingAnalysisEngine()
            results = engine.run_comprehensive_analysis(zone=zone_filter)
        
        # Show success message
        success_alert = dbc.Alert([
            html.H5("Analysis Complete!", className="alert-heading"),
            html.P(f"Risk Level: {results.get('summary', {}).get('risk_assessment', 'Unknown')}"),
            html.P(f"Contracts Analyzed: {results.get('summary', {}).get('total_contracts_analyzed', 0)}"),
            html.P(f"Alerts Generated: {results.get('summary', {}).get('total_alerts_generated', 0)}")
        ], color="success")
        
        return success_alert, results
        
    except Exception as e:
        error_alert = dbc.Alert(
            f"Error running analysis: {str(e)}",
            color="danger"
        )
        return error_alert, {}

@app.callback(
    [Output('risk-assessment-chart', 'figure'),
     Output('alerts-timeline', 'figure'),
     Output('detection-methods-chart', 'figure'),
     Output('zone-analysis-chart', 'figure'),
     Output('alerts-table', 'data')],
    [Input('interval-component', 'n_intervals'),
     Input('analysis-results-store', 'data')]
)
def update_dashboard(n, analysis_results):
    """Update dashboard components"""
    # Update charts (they will fetch fresh data)
    risk_chart = create_risk_assessment_chart().figure
    alerts_timeline = create_alerts_timeline().figure
    methods_chart = create_detection_methods_chart().figure
    zone_chart = create_zone_analysis_chart().figure
    
    # Update alerts table
    try:
        alerts = db.query(Alert).order_by(Alert.created_at.desc()).limit(20).all()
        alert_data = []
        for alert in alerts:
            alert_data.append({
                'ID': alert.id,
                'Type': alert.alert_type,
                'Severity': alert.severity,
                'Contract': alert.contract_id,
                'Confidence': f"{alert.confidence_score:.3f}" if alert.confidence_score else "N/A",
                'Created': alert.created_at.strftime('%Y-%m-%d %H:%M') if alert.created_at else "N/A",
                'Status': "Resolved" if alert.is_resolved else "Open"
            })
    except:
        alert_data = []
    
    return risk_chart, alerts_timeline, methods_chart, zone_chart, alert_data

if __name__ == "__main__":
    app.run_server(debug=True, host="0.0.0.0", port=8050)
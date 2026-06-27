"""
Stellar Classification Dashboard
Machine Learning Classification of Stellar Types Using SDSS Data
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import dash
from dash import dcc, html, Input, Output, State, callback
import warnings
warnings.filterwarnings('ignore')
import os
from datetime import datetime

# ────────────────────────────────────────────────────────────────
# STEP 1: LOAD & CLEAN DATA
# ────────────────────────────────────────────────────────────────

def load_data():
    """Load and clean the stellar data"""
    try:
        df = pd.read_csv('stellar_data.csv', skiprows=1)
        df.columns = df.columns.str.strip()
        df = df.dropna()
        
        # Create color indices
        df['u_g'] = df['u'] - df['g']
        df['g_r'] = df['g'] - df['r']
        df['r_i'] = df['r'] - df['i']
        df['i_z'] = df['i'] - df['z']
        
        return df
    except FileNotFoundError:
        print("❌ stellar_data.csv not found!")
        return None

df = load_data()
if df is None:
    # Create sample data if file not found
    print("Creating sample data...")
    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        'ra': np.random.uniform(0, 360, n),
        'dec': np.random.uniform(-90, 90, n),
        'u': np.random.normal(18, 3, n),
        'g': np.random.normal(17, 3, n),
        'r': np.random.normal(16, 3, n),
        'i': np.random.normal(15.5, 3, n),
        'z': np.random.normal(15, 3, n),
        'class': np.random.choice(['QSO', 'GALAXY'], n, p=[0.7, 0.3])
    })
    df['u_g'] = df['u'] - df['g']
    df['g_r'] = df['g'] - df['r']
    df['r_i'] = df['r'] - df['i']
    df['i_z'] = df['i'] - df['z']

# ────────────────────────────────────────────────────────────────
# STEP 2: TRAIN ML MODEL
# ────────────────────────────────────────────────────────────────

def train_model(df):
    """Train Random Forest classifier"""
    features = ['u', 'g', 'r', 'i', 'z', 'u_g', 'g_r', 'r_i', 'i_z']
    X = df[features]
    y = df['class']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    
    importances = pd.DataFrame({
        'Feature': features,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    return model, scaler, accuracy, report, cm, importances, X_test_s, y_test, y_pred

model, scaler, accuracy, report, cm, importances, X_test_s, y_test, y_pred = train_model(df)

# ────────────────────────────────────────────────────────────────
# STEP 3: DASHBOARD STYLES
# ────────────────────────────────────────────────────────────────

COLORS = {
    'primary': '#1a237e',
    'secondary': '#0d47a1',
    'accent': '#1976d2',
    'success': '#1d9e75',
    'warning': '#f57c00',
    'danger': '#d32f2f',
    'qso': '#378ADD',
    'galaxy': '#1D9E75',
    'background': '#f5f7fa',
    'card': '#ffffff',
    'text': '#2c3e50'
}

CLASS_COLORS = {'QSO': COLORS['qso'], 'GALAXY': COLORS['galaxy']}

# ────────────────────────────────────────────────────────────────
# STEP 4: DASHBOARD APP
# ────────────────────────────────────────────────────────────────

app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.title = "Stellar Classification Dashboard"

# ─── NAVIGATION BAR ───
def create_navbar(active_page):
    return html.Div(
        style={
            'backgroundColor': COLORS['primary'],
            'padding': '12px 24px',
            'borderRadius': '0px',
            'marginBottom': '24px',
            'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'
        },
        children=[
            html.Div(
                style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center'},
                children=[
                    html.Div([
                        html.Span("⭐", style={'fontSize': '22px', 'marginRight': '10px'}),
                        html.Span("Stellar Analytics", 
                                 style={'color': 'white', 'fontSize': '18px', 'fontWeight': '600'})
                    ]),
                    html.Div(
                        style={'display': 'flex', 'gap': '24px'},
                        children=[
                            html.A("🏠 Home", href="/",
                                  style={'color': 'white' if active_page == 'home' else '#90caf9', 
                                         'textDecoration': 'none', 'fontSize': '14px',
                                         'fontWeight': '600' if active_page == 'home' else '400',
                                         'padding': '8px 16px',
                                         'borderRadius': '6px',
                                         'backgroundColor': '#ffffff20' if active_page == 'home' else 'transparent'}),
                            html.A("📊 Analytics Dashboard", href="/dashboard",
                                  style={'color': 'white' if active_page == 'dashboard' else '#90caf9',
                                         'textDecoration': 'none', 'fontSize': '14px',
                                         'fontWeight': '600' if active_page == 'dashboard' else '400',
                                         'padding': '8px 16px',
                                         'borderRadius': '6px',
                                         'backgroundColor': '#ffffff20' if active_page == 'dashboard' else 'transparent'}),
                            html.A("ℹ️ About", href="/about",
                                  style={'color': 'white' if active_page == 'about' else '#90caf9',
                                         'textDecoration': 'none', 'fontSize': '14px',
                                         'fontWeight': '600' if active_page == 'about' else '400',
                                         'padding': '8px 16px',
                                         'borderRadius': '6px',
                                         'backgroundColor': '#ffffff20' if active_page == 'about' else 'transparent'})
                        ]
                    )
                ]
            )
        ]
    )

# ─── KPI CARDS ───
def create_kpi_cards(df_filtered):
    total = len(df_filtered)
    qso_count = (df_filtered['class'] == 'QSO').sum()
    galaxy_count = (df_filtered['class'] == 'GALAXY').sum()
    avg_mag = df_filtered['r'].mean()
    
    return html.Div(
        style={'display': 'grid', 'gridTemplateColumns': 'repeat(5, 1fr)', 'gap': '16px', 'marginBottom': '24px'},
        children=[
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px', 
                           'border': '0.5px solid #e0e0e0', 'textAlign': 'center'},
                    children=[
                        html.P("Total Objects", style={'margin': 0, 'fontSize': '12px', 'color': '#888'}),
                        html.H2(f"{total:,}", style={'margin': '4px 0 0', 'fontSize': '28px', 'fontWeight': '500'})
                    ]),
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px', 
                           'border': '0.5px solid #e0e0e0', 'textAlign': 'center'},
                    children=[
                        html.P("Galaxy Count", style={'margin': 0, 'fontSize': '12px', 'color': '#888'}),
                        html.H2(f"{galaxy_count:,}", style={'margin': '4px 0 0', 'fontSize': '28px', 
                               'fontWeight': '500', 'color': COLORS['galaxy']})
                    ]),
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px', 
                           'border': '0.5px solid #e0e0e0', 'textAlign': 'center'},
                    children=[
                        html.P("QSO Count", style={'margin': 0, 'fontSize': '12px', 'color': '#888'}),
                        html.H2(f"{qso_count:,}", style={'margin': '4px 0 0', 'fontSize': '28px', 
                               'fontWeight': '500', 'color': COLORS['qso']})
                    ]),
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px', 
                           'border': '0.5px solid #e0e0e0', 'textAlign': 'center'},
                    children=[
                        html.P("Avg Magnitude (r)", style={'margin': 0, 'fontSize': '12px', 'color': '#888'}),
                        html.H2(f"{avg_mag:.2f}", style={'margin': '4px 0 0', 'fontSize': '28px', 'fontWeight': '500'})
                    ]),
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px', 
                           'border': '0.5px solid #e0e0e0', 'textAlign': 'center'},
                    children=[
                        html.P("Model Accuracy", style={'margin': 0, 'fontSize': '12px', 'color': '#888'}),
                        html.H2(f"{accuracy*100:.1f}%", style={'margin': '4px 0 0', 'fontSize': '28px', 
                               'fontWeight': '500', 'color': COLORS['success']})
                    ])
        ]
    )

# ─── FILTERS ───
def create_filters():
    return html.Div(
        style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px', 
               'border': '0.5px solid #e0e0e0', 'marginBottom': '24px'},
        children=[
            html.P("🔍 Filters", style={'margin': '0 0 12px', 'fontSize': '13px', 'fontWeight': '500', 'color': '#444'}),
            html.Div(style={'display': 'grid', 'gridTemplateColumns': 'repeat(4, 1fr)', 'gap': '20px'}, children=[
                html.Div([
                    html.Label("Class", style={'fontSize': '12px', 'color': '#888'}),
                    dcc.Checklist(
                        id='class-filter',
                        options=[{'label': ' QSO', 'value': 'QSO'}, {'label': ' GALAXY', 'value': 'GALAXY'}],
                        value=['QSO', 'GALAXY'],
                        inline=True,
                        style={'fontSize': '13px', 'marginTop': '6px'}
                    )
                ]),
                html.Div([
                    html.Label(id='ug-label', style={'fontSize': '12px', 'color': '#888'}),
                    dcc.RangeSlider(id='ug-range', min=-5, max=10, step=0.5, value=[-5, 10],
                                   marks={-5: '-5', 0: '0', 5: '5', 10: '10'})
                ]),
                html.Div([
                    html.Label(id='gr-label', style={'fontSize': '12px', 'color': '#888'}),
                    dcc.RangeSlider(id='gr-range', min=-5, max=14, step=0.5, value=[-5, 14],
                                   marks={-5: '-5', 0: '0', 5: '5', 10: '10', 14: '14'})
                ]),
                html.Div([
                    html.Label("Magnitude Band", style={'fontSize': '12px', 'color': '#888'}),
                    dcc.RadioItems(id='band-selector',
                        options=[{'label': f' {b}', 'value': b} for b in ['u','g','r','i','z']],
                        value='r', inline=True, style={'fontSize': '13px', 'marginTop': '6px'})
                ])
            ])
        ]
    )

# ─── APP LAYOUT ───
app.layout = html.Div(style={'fontFamily': 'sans-serif', 'backgroundColor': COLORS['background'], 
                            'minHeight': '100vh', 'padding': '0'}, children=[

    dcc.Location(id='url', refresh=False),
    html.Div(id='page-content')
])

# ────────────────────────────────────────────────────────────────
# STEP 5: WELCOME / HOME PAGE
# ────────────────────────────────────────────────────────────────

def welcome_page():
    return html.Div(style={'padding': '24px'}, children=[
        create_navbar('home'),
        
        html.Div(style={
            'maxWidth': '1200px', 
            'margin': '0 auto',
            'display': 'flex',
            'flexDirection': 'column',
            'alignItems': 'center',
            'justifyContent': 'center',
            'minHeight': '70vh'
        }, children=[
            
            # WELCOME TEXT - BIG AND PROMINENT
            html.Div(style={
                'textAlign': 'center',
                'marginBottom': '48px'
            }, children=[
                html.H1(
                    "🌟 Welcome to the Stellar Analytics Dashboard", 
                    style={
                        'fontSize': '48px',
                        'fontWeight': '300',
                        'color': COLORS['primary'],
                        'margin': '0',
                        'padding': '0',
                        'letterSpacing': '1px',
                        'lineHeight': '1.2'
                    }
                ),
                html.Hr(style={
                    'width': '200px',
                    'margin': '24px auto',
                    'border': '2px solid',
                    'borderColor': COLORS['accent'],
                    'opacity': 0.3
                }),
                html.P(
                    "Explore, Analyze, and Classify Celestial Objects with Machine Learning",
                    style={
                        'fontSize': '20px',
                        'color': '#666',
                        'margin': '0'
                    }
                )
            ]),
            
            # Quick Navigation Cards
            html.Div(style={
                'display': 'grid',
                'gridTemplateColumns': 'repeat(3, 1fr)',
                'gap': '24px',
                'width': '100%',
                'maxWidth': '900px'
            }, children=[
                
                # Card 1: Dashboard
                html.A(
                    href="/dashboard",
                    style={'textDecoration': 'none'},
                    children=[
                        html.Div(style={
                            'background': 'white',
                            'borderRadius': '12px',
                            'padding': '32px 24px',
                            'textAlign': 'center',
                            'border': '1px solid #e0e0e0',
                            'transition': 'all 0.3s ease',
                            'boxShadow': '0 2px 8px rgba(0,0,0,0.05)',
                            'cursor': 'pointer'
                        }, children=[
                            html.Div("📊", style={'fontSize': '48px', 'marginBottom': '12px'}),
                            html.H3("Analytics Dashboard", style={'margin': '0', 'color': COLORS['primary']}),
                            html.P("Interactive visualizations and machine learning results", 
                                  style={'margin': '8px 0 0', 'color': '#888', 'fontSize': '14px'})
                        ])
                    ]
                ),
                
                # Card 2: About
                html.A(
                    href="/about",
                    style={'textDecoration': 'none'},
                    children=[
                        html.Div(style={
                            'background': 'white',
                            'borderRadius': '12px',
                            'padding': '32px 24px',
                            'textAlign': 'center',
                            'border': '1px solid #e0e0e0',
                            'transition': 'all 0.3s ease',
                            'boxShadow': '0 2px 8px rgba(0,0,0,0.05)',
                            'cursor': 'pointer'
                        }, children=[
                            html.Div("ℹ️", style={'fontSize': '48px', 'marginBottom': '12px'}),
                            html.H3("About", style={'margin': '0', 'color': COLORS['primary']}),
                            html.P("Project information, help, and contact details", 
                                  style={'margin': '8px 0 0', 'color': '#888', 'fontSize': '14px'})
                        ])
                    ]
                ),
                
                # Card 3: Data Summary
                html.Div(style={
                    'background': 'white',
                    'borderRadius': '12px',
                    'padding': '32px 24px',
                    'textAlign': 'center',
                    'border': '1px solid #e0e0e0',
                    'boxShadow': '0 2px 8px rgba(0,0,0,0.05)'
                }, children=[
                    html.Div("📋", style={'fontSize': '48px', 'marginBottom': '12px'}),
                    html.H3("Data Summary", style={'margin': '0', 'color': COLORS['primary']}),
                    html.P(f"{len(df):,} Objects | {df['class'].nunique()} Classes", 
                          style={'margin': '8px 0 0', 'color': '#888', 'fontSize': '14px'})
                ])
            ])
        ])
    ])

# ────────────────────────────────────────────────────────────────
# STEP 6: DASHBOARD PAGE
# ────────────────────────────────────────────────────────────────

def dashboard_page():
    return html.Div(style={'padding': '24px'}, children=[
        create_navbar('dashboard'),
        
        html.Div(style={'maxWidth': '1400px', 'margin': '0 auto'}, children=[
            
            html.H2("📊 Stellar Analytics Dashboard", style={'margin': '0 0 24px', 'fontWeight': '300'}),
            
            # KPI Cards
            html.Div(id='kpi-cards'),
            
            # Filters
            create_filters(),
            
            # Row 1: Scatter + Bar
            html.Div(style={'display': 'grid', 'gridTemplateColumns': '2fr 1fr', 'gap': '16px', 'marginBottom': '16px'},
                    children=[
                        html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px',
                                       'border': '0.5px solid #e0e0e0'},
                                children=[
                                    html.P("Color-Color Diagram (u-g vs g-r)", style={'margin': '0 0 8px', 
                                           'fontSize': '13px', 'fontWeight': '500'}),
                                    dcc.Graph(id='scatter-plot', style={'height': '380px'})
                                ]),
                        html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px',
                                       'border': '0.5px solid #e0e0e0'},
                                children=[
                                    html.P("Class Distribution", style={'margin': '0 0 8px', 
                                           'fontSize': '13px', 'fontWeight': '500'}),
                                    dcc.Graph(id='bar-chart', style={'height': '380px'})
                                ])
                    ]),
            
            # Row 2: Confusion Matrix + Feature Importance
            html.Div(style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '16px', 'marginBottom': '16px'},
                    children=[
                        html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px',
                                       'border': '0.5px solid #e0e0e0'},
                                children=[
                                    html.P("Confusion Matrix", style={'margin': '0 0 8px', 
                                           'fontSize': '13px', 'fontWeight': '500'}),
                                    dcc.Graph(id='confusion-matrix', style={'height': '320px'})
                                ]),
                        html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px',
                                       'border': '0.5px solid #e0e0e0'},
                                children=[
                                    html.P("Feature Importance", style={'margin': '0 0 8px', 
                                           'fontSize': '13px', 'fontWeight': '500'}),
                                    dcc.Graph(id='feature-importance', style={'height': '320px'})
                                ])
                    ]),
            
            # Row 3: Magnitude Histogram
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px',
                           'border': '0.5px solid #e0e0e0', 'marginBottom': '16px'},
                    children=[
                        html.P("Magnitude Distribution by Band", style={'margin': '0 0 8px', 
                               'fontSize': '13px', 'fontWeight': '500'}),
                        dcc.Graph(id='hist-chart', style={'height': '300px'})
                    ]),
            
            # Machine Learning Results Table
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px',
                           'border': '0.5px solid #e0e0e0', 'marginBottom': '16px'},
                    children=[
                        html.P("📈 Machine Learning Results", style={'margin': '0 0 12px', 
                               'fontSize': '13px', 'fontWeight': '500'}),
                        html.Div(id='ml-results-table', style={'overflowX': 'auto'})
                    ]),
            
            # Download Section
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '16px',
                           'border': '0.5px solid #e0e0e0'},
                    children=[
                        html.P("📥 Download Filtered Dataset", style={'margin': '0 0 12px', 
                               'fontSize': '13px', 'fontWeight': '500'}),
                        html.Button("Download CSV", id='download-btn', n_clicks=0,
                                   style={'background': COLORS['primary'], 'color': 'white', 
                                          'border': 'none', 'padding': '8px 24px', 
                                          'borderRadius': '6px', 'cursor': 'pointer'}),
                        dcc.Download(id='download-data')
                    ])
        ])
    ])

# ────────────────────────────────────────────────────────────────
# STEP 7: ABOUT PAGE
# ────────────────────────────────────────────────────────────────

def about_page():
    return html.Div(style={'padding': '24px'}, children=[
        create_navbar('about'),
        
        html.Div(style={'maxWidth': '1000px', 'margin': '0 auto'}, children=[
            
            html.Div(style={'background': 'linear-gradient(135deg, #1a237e, #0d47a1)', 
                           'borderRadius': '12px', 'padding': '40px', 'marginBottom': '24px',
                           'color': 'white', 'textAlign': 'center'},
                    children=[
                        html.H1("ℹ️ About This Project", style={'fontSize': '32px', 'fontWeight': '300'}),
                        html.P("Stellar Classification Dashboard - Space Science Project",
                              style={'fontSize': '16px', 'opacity': 0.9})
                    ]),
            
            # Project Info
            html.Div(style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '24px', 'marginBottom': '24px'},
                    children=[
                        html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '24px',
                                       'border': '0.5px solid #e0e0e0'},
                                children=[
                                    html.H4("📋 Project Information", style={'color': COLORS['primary']}),
                                    html.P("Project Name:", style={'fontWeight': 'bold', 'margin': '12px 0 4px'}),
                                    html.P("Stellar Classification Dashboard", style={'margin': '0 0 12px'}),
                                    html.P("Field:", style={'fontWeight': 'bold', 'margin': '12px 0 4px'}),
                                    html.P("Space Science / Astrophysics", style={'margin': '0 0 12px'}),
                                    html.P("Dataset:", style={'fontWeight': 'bold', 'margin': '12px 0 4px'}),
                                    html.P("SDSS Stellar Data (Sloan Digital Sky Survey)", style={'margin': '0 0 12px'}),
                                    html.P("Model:", style={'fontWeight': 'bold', 'margin': '12px 0 4px'}),
                                    html.P("Random Forest Classifier", style={'margin': '0 0 12px'}),
                                    html.P("Accuracy:", style={'fontWeight': 'bold', 'margin': '12px 0 4px'}),
                                    html.P(f"{accuracy*100:.2f}%", style={'margin': '0 0 12px'})
                                ]),
                        html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '24px',
                                       'border': '0.5px solid #e0e0e0'},
                                children=[
                                    html.H4("⚠️ Troubleshooting Guide", style={'color': COLORS['primary']}),
                                    html.P("Common Issues:", style={'fontWeight': 'bold', 'margin': '12px 0 4px'}),
                                    html.Ul(style={'padding': '0 0 0 20px'}, children=[
                                        html.Li("Missing stellar_data.csv - Ensure file is in the same folder", style={'padding': '4px 0'}),
                                        html.Li("Missing Python libraries - Run: pip install -r requirements.txt", style={'padding': '4px 0'}),
                                        html.Li("Empty graphs - Adjust filters to include data", style={'padding': '4px 0'}),
                                        html.Li("Dashboard not loading - Check port 8050 is available", style={'padding': '4px 0'}),
                                        html.Li("Model training errors - Check data format", style={'padding': '4px 0'})
                                    ]),
                                    html.P("Need help? Contact us:", style={'fontWeight': 'bold', 'margin': '12px 0 4px'}),
                                    html.P("📧 redietgoshu06@gmail.com", style={'margin': '4px 0', 'color': COLORS['primary']}),
                                    html.P("📧 rekikyosef44@gmail.com", style={'margin': '4px 0', 'color': COLORS['primary']})
                                ])
                    ]),
            
            # ─── FEEDBACK FORM ───
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '24px',
                           'border': '0.5px solid #e0e0e0', 'marginBottom': '24px'},
                    children=[
                        html.H4("💬 Feedback & Suggestions", style={'color': COLORS['primary'], 'margin': '0 0 16px'}),
                        html.P("We value your feedback! Please share your thoughts or report any issues.",
                              style={'color': '#666', 'fontSize': '14px', 'marginBottom': '16px'}),
                        html.Div(style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '16px'},
                                children=[
                                    html.Div([
                                        html.Label("Name *", style={'fontSize': '12px', 'color': '#888'}),
                                        dcc.Input(id='feedback-name', type='text', placeholder='Your name',
                                                 style={'width': '100%', 'padding': '8px', 'borderRadius': '4px',
                                                        'border': '0.5px solid #e0e0e0'})
                                    ]),
                                    html.Div([
                                        html.Label("Email *", style={'fontSize': '12px', 'color': '#888'}),
                                        dcc.Input(id='feedback-email', type='email', placeholder='Your email',
                                                 style={'width': '100%', 'padding': '8px', 'borderRadius': '4px',
                                                        'border': '0.5px solid #e0e0e0'})
                                    ])
                                ]),
                        html.Div(style={'marginTop': '12px'}, children=[
                            html.Label("Message *", style={'fontSize': '12px', 'color': '#888'}),
                            dcc.Textarea(id='feedback-message', placeholder='Your feedback or issue description...',
                                        style={'width': '100%', 'padding': '8px', 'borderRadius': '4px',
                                               'border': '0.5px solid #e0e0e0', 'minHeight': '80px'})
                        ]),
                        html.Button("Submit Feedback", id='feedback-btn', n_clicks=0,
                                   style={'background': COLORS['primary'], 'color': 'white', 
                                          'border': 'none', 'padding': '10px 32px', 
                                          'borderRadius': '6px', 'cursor': 'pointer', 'marginTop': '12px',
                                          'fontSize': '14px'}),
                        html.Div(id='feedback-status', style={'marginTop': '12px', 'fontSize': '14px'})
                    ]),
            
            # Contact Info
            html.Div(style={'background': COLORS['card'], 'borderRadius': '10px', 'padding': '24px',
                           'border': '0.5px solid #e0e0e0'},
                    children=[
                        html.H4("📬 Contact Information", style={'color': COLORS['primary'], 'margin': '0 0 16px'}),
                        html.P("For questions, suggestions, or support, please contact:", 
                              style={'color': '#666', 'marginBottom': '12px'}),
                        html.Div(style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '16px'},
                                children=[
                                    html.Div(style={'background': '#f8f9fa', 'borderRadius': '8px', 'padding': '16px'},
                                            children=[
                                                html.P("📧", style={'fontSize': '24px', 'margin': 0}),
                                                html.P("redietgoshu06@gmail.com", 
                                                      style={'fontWeight': '500', 'margin': '4px 0 0', 'color': COLORS['primary']})
                                            ]),
                                    html.Div(style={'background': '#f8f9fa', 'borderRadius': '8px', 'padding': '16px'},
                                            children=[
                                                html.P("📧", style={'fontSize': '24px', 'margin': 0}),
                                                html.P("rekikyosef44@gmail.com", 
                                                      style={'fontWeight': '500', 'margin': '4px 0 0', 'color': COLORS['primary']})
                                            ])
                                ])
                    ])
        ])
    ])

# ────────────────────────────────────────────────────────────────
# STEP 8: PAGE ROUTING
# ────────────────────────────────────────────────────────────────

@callback(
    Output('page-content', 'children'),
    Input('url', 'pathname')
)
def display_page(pathname):
    if pathname == '/dashboard':
        return dashboard_page()
    elif pathname == '/about':
        return about_page()
    else:
        return welcome_page()  # Home page with WELCOME text

# ────────────────────────────────────────────────────────────────
# STEP 9: DASHBOARD CALLBACKS
# ────────────────────────────────────────────────────────────────

@callback(
    Output('kpi-cards', 'children'),
    Output('ug-label', 'children'),
    Output('gr-label', 'children'),
    Output('scatter-plot', 'figure'),
    Output('bar-chart', 'figure'),
    Output('hist-chart', 'figure'),
    Output('confusion-matrix', 'figure'),
    Output('feature-importance', 'figure'),
    Output('ml-results-table', 'children'),
    Input('class-filter', 'value'),
    Input('ug-range', 'value'),
    Input('gr-range', 'value'),
    Input('band-selector', 'value'),
)
def update_all(classes, ug_range, gr_range, band):
    filtered = df[
        (df['class'].isin(classes)) &
        (df['u_g'] >= ug_range[0]) & (df['u_g'] <= ug_range[1]) &
        (df['g_r'] >= gr_range[0]) & (df['g_r'] <= gr_range[1])
    ]
    
    # KPI Cards
    kpi_cards = create_kpi_cards(filtered)
    
    ug_label = f"u-g range: {ug_range[0]} to {ug_range[1]}"
    gr_label = f"g-r range: {gr_range[0]} to {gr_range[1]}"
    
    # Scatter Plot
    fig_scatter = go.Figure()
    for cls in classes:
        sub = filtered[filtered['class'] == cls]
        fig_scatter.add_trace(go.Scatter(
            x=sub['u_g'], y=sub['g_r'], mode='markers',
            name=cls, marker=dict(color=CLASS_COLORS.get(cls, '#aaa'), size=5, opacity=0.6)
        ))
    fig_scatter.update_layout(margin=dict(l=30,r=10,t=10,b=30), 
                              xaxis_title='u - g', yaxis_title='g - r',
                              legend=dict(orientation='h', y=1.1), 
                              plot_bgcolor='white', paper_bgcolor='white',
                              xaxis=dict(showgrid=True, gridcolor='#f0f0f0'), 
                              yaxis=dict(showgrid=True, gridcolor='#f0f0f0'))
    
    # Bar Chart
    counts = filtered['class'].value_counts().reindex(['QSO','GALAXY'], fill_value=0)
    fig_bar = go.Figure(go.Bar(
        x=counts.index, y=counts.values,
        marker_color=[CLASS_COLORS.get(c,'#aaa') for c in counts.index],
        text=counts.values, textposition='outside'
    ))
    fig_bar.update_layout(margin=dict(l=30,r=10,t=10,b=30), 
                          plot_bgcolor='white', paper_bgcolor='white',
                          yaxis=dict(showgrid=True, gridcolor='#f0f0f0'), showlegend=False)
    
    # Histogram
    fig_hist = go.Figure()
    for cls in classes:
        sub = filtered[filtered['class'] == cls]
        fig_hist.add_trace(go.Histogram(
            x=sub[band], name=cls, opacity=0.7,
            marker_color=CLASS_COLORS.get(cls, '#aaa'), nbinsx=30
        ))
    fig_hist.update_layout(barmode='overlay', margin=dict(l=30,r=10,t=10,b=30),
                           xaxis_title=f'{band} magnitude', 
                           plot_bgcolor='white', paper_bgcolor='white',
                           legend=dict(orientation='h', y=1.1),
                           yaxis=dict(showgrid=True, gridcolor='#f0f0f0'))
    
    # Confusion Matrix
    fig_cm = go.Figure(go.Heatmap(
        z=cm, x=model.classes_, y=model.classes_,
        colorscale='Blues', text=cm, texttemplate='%{text}',
        showscale=False
    ))
    fig_cm.update_layout(margin=dict(l=60,r=10,t=10,b=60),
                         xaxis_title='Predicted', yaxis_title='Actual',
                         plot_bgcolor='white', paper_bgcolor='white')
    
    # Feature Importance
    fig_fi = go.Figure(go.Bar(
        x=importances['Importance'], y=importances['Feature'],
        orientation='h', marker_color=COLORS['primary']
    ))
    fig_fi.update_layout(margin=dict(l=80,r=10,t=10,b=30),
                         plot_bgcolor='white', paper_bgcolor='white',
                         xaxis=dict(showgrid=True, gridcolor='#f0f0f0'))
    
    # ML Results Table
    results_table = html.Table(
        style={'width': '100%', 'borderCollapse': 'collapse'},
        children=[
            html.Thead(html.Tr([
                html.Th("Metric", style={'textAlign': 'left', 'padding': '8px 12px', 
                                        'backgroundColor': COLORS['primary'], 'color': 'white'}),
                html.Th("Score", style={'textAlign': 'left', 'padding': '8px 12px', 
                                       'backgroundColor': COLORS['primary'], 'color': 'white'})
            ])),
            html.Tbody([
                html.Tr([html.Td("Accuracy", style={'padding': '8px 12px', 'borderBottom': '0.5px solid #e0e0e0'}),
                        html.Td(f"{accuracy*100:.2f}%", style={'padding': '8px 12px', 'borderBottom': '0.5px solid #e0e0e0'})]),
                html.Tr([html.Td("Precision (avg)", style={'padding': '8px 12px', 'borderBottom': '0.5px solid #e0e0e0'}),
                        html.Td(f"{report['weighted avg']['precision']*100:.2f}%", 
                               style={'padding': '8px 12px', 'borderBottom': '0.5px solid #e0e0e0'})]),
                html.Tr([html.Td("Recall (avg)", style={'padding': '8px 12px', 'borderBottom': '0.5px solid #e0e0e0'}),
                        html.Td(f"{report['weighted avg']['recall']*100:.2f}%", 
                               style={'padding': '8px 12px', 'borderBottom': '0.5px solid #e0e0e0'})]),
                html.Tr([html.Td("F1 Score (avg)", style={'padding': '8px 12px', 'borderBottom': '0.5px solid #e0e0e0'}),
                        html.Td(f"{report['weighted avg']['f1-score']*100:.2f}%", 
                               style={'padding': '8px 12px', 'borderBottom': '0.5px solid #e0e0e0'})])
            ])
        ]
    )
    
    return kpi_cards, ug_label, gr_label, fig_scatter, fig_bar, fig_hist, fig_cm, fig_fi, results_table

# ────────────────────────────────────────────────────────────────
# STEP 10: DOWNLOAD CALLBACK
# ────────────────────────────────────────────────────────────────

@callback(
    Output('download-data', 'data'),
    Input('download-btn', 'n_clicks'),
    State('class-filter', 'value'),
    State('ug-range', 'value'),
    State('gr-range', 'value'),
    prevent_initial_call=True
)
def download_filtered(n_clicks, classes, ug_range, gr_range):
    filtered = df[
        (df['class'].isin(classes)) &
        (df['u_g'] >= ug_range[0]) & (df['u_g'] <= ug_range[1]) &
        (df['g_r'] >= gr_range[0]) & (df['g_r'] <= gr_range[1])
    ]
    return dcc.send_data_frame(filtered.to_csv, 'filtered_stellar_data.csv')

# ────────────────────────────────────────────────────────────────
# STEP 11: FEEDBACK CALLBACK - SAVE TO CSV
# ────────────────────────────────────────────────────────────────

@callback(
    Output('feedback-status', 'children'),
    Input('feedback-btn', 'n_clicks'),
    State('feedback-name', 'value'),
    State('feedback-email', 'value'),
    State('feedback-message', 'value'),
    prevent_initial_call=True
)
def submit_feedback(n_clicks, name, email, message):
    if n_clicks > 0:
        if not name or not email or not message:
            return html.Div("⚠️ Please fill all required fields (*)", 
                           style={'color': '#d32f2f', 'fontWeight': '500'})
        
        try:
            # Save to CSV
            feedback_data = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'name': name,
                'email': email,
                'message': message
            }
            
            df_feedback = pd.DataFrame([feedback_data])
            feedback_file = 'feedback.csv'
            
            if os.path.exists(feedback_file):
                existing = pd.read_csv(feedback_file)
                df_feedback = pd.concat([existing, df_feedback], ignore_index=True)
            
            df_feedback.to_csv(feedback_file, index=False)
            
            # Print to console
            print(f"\n{'='*60}")
            print("📧 NEW FEEDBACK RECEIVED")
            print(f"   Time: {feedback_data['timestamp']}")
            print(f"   Name: {feedback_data['name']}")
            print(f"   Email: {feedback_data['email']}")
            print(f"   Message: {feedback_data['message']}")
            print(f"   Saved to: {feedback_file}")
            print(f"{'='*60}\n")
            
            return html.Div("✅ Thank you! Your feedback has been submitted successfully.", 
                           style={'color': '#1d9e75', 'fontWeight': '500'})
            
        except Exception as e:
            print(f"❌ Error saving feedback: {e}")
            return html.Div(f"❌ Error: {str(e)}", 
                           style={'color': '#d32f2f', 'fontWeight': '500'})
    
    return ""

# ────────────────────────────────────────────────────────────────
# STEP 12: RUN APP
# ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🌟 Stellar Classification Dashboard")
    print("📊 Machine Learning Classification of Stellar Types")
    print("="*60)
    print(f"\n📊 Data loaded: {len(df)} objects")
    print(f"🎯 Model Accuracy: {accuracy*100:.2f}%")
    print("\n📧 Contact: redietgoshu06@gmail.com | rekikyosef44@gmail.com")
    print(f"\n🚀 Dashboard running at: http://127.0.0.1:8050")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=8050)
#!/usr/bin/env python3
"""
Streamlit Financial Markets Portal v2.0
Enhanced with multiple strategies, regime detection, and backtesting
"""
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Import from analyzer v2
from financial_market_analyzer_v2 import (
    MarketData, SignalGenerator, BeamSearchOptimizer,
    MarketLogger, analyze_market, backtest,
    MARKET_CONFIGS, SIGNAL_THRESHOLDS, INDICATORS_CONFIG, REGIME_MULTIPLIERS
)

# Page configuration
st.set_page_config(
    page_title="Financial Markets Portal v2.0",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS
st.markdown("""
<style>
    /* Fix metric display */
    [data-testid="metric-container"] {
        background-color: #262730;
        border: 1px solid #4a4a5e;
        padding: 10px;
        border-radius: 5px;
        margin: 5px;
    }
    
    [data-testid="metric-container"] label {
        color: #fafafa !important;
        font-size: 14px;
    }
    
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #fafafa !important;
        font-size: 24px;
        font-weight: bold;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
    }
    
    /* Strategy badges */
    .strategy-trend { background: #4a9eff; color: white; padding: 2px 8px; border-radius: 4px; }
    .strategy-meanrev { background: #ff9f4a; color: white; padding: 2px 8px; border-radius: 4px; }
    .strategy-breakout { background: #4aff9f; color: white; padding: 2px 8px; border-radius: 4px; }
    .strategy-hybrid { background: #ff4a9f; color: white; padding: 2px 8px; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'current_data' not in st.session_state:
    st.session_state.current_data = None
if 'logger' not in st.session_state:
    st.session_state.logger = MarketLogger(f"market_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")

# Presets configuration
PRESETS = {
    "Default": {
        "strategies": ["trend", "meanrev", "breakout", "hybrid"],
        "rsi_weight": 1.0,
        "macd_weight": 1.2,
        "bollinger_weight": 0.9,
        "volume_weight": 0.7,
        "momentum_weight": 1.0,
        "buy_threshold": 0.3,
        "sell_threshold": -0.3
    },
    "Trend Following": {
        "strategies": ["trend"],
        "rsi_weight": 0.7,
        "macd_weight": 1.5,
        "bollinger_weight": 0.8,
        "volume_weight": 0.9,
        "momentum_weight": 1.3,
        "buy_threshold": 0.25,
        "sell_threshold": -0.25
    },
    "Mean Reversion": {
        "strategies": ["meanrev"],
        "rsi_weight": 1.5,
        "macd_weight": 0.7,
        "bollinger_weight": 1.3,
        "volume_weight": 1.0,
        "momentum_weight": 0.6,
        "buy_threshold": 0.35,
        "sell_threshold": -0.35
    },
    "Breakout": {
        "strategies": ["breakout"],
        "rsi_weight": 0.7,
        "macd_weight": 1.0,
        "bollinger_weight": 0.9,
        "volume_weight": 1.5,
        "momentum_weight": 1.3,
        "buy_threshold": 0.4,
        "sell_threshold": -0.4
    },
    "Exploratory": {
        "strategies": ["trend", "meanrev", "breakout", "hybrid"],
        "rsi_weight": 1.0,
        "macd_weight": 1.0,
        "bollinger_weight": 1.0,
        "volume_weight": 1.0,
        "momentum_weight": 1.0,
        "buy_threshold": 0.2,
        "sell_threshold": -0.2
    }
}

# Title
st.title("📈 Financial Markets Analysis Portal v2.0")
st.markdown("Multi-strategy analysis with regime detection and backtesting")

# Sidebar controls
with st.sidebar:
    st.header("🎛️ Controls")
    
    # Market selector
    market_type = st.selectbox(
        "Select Market",
        options=list(MARKET_CONFIGS.keys()),
        format_func=lambda x: x.upper().replace("_", " ")
    )
    
    # Symbol selection
    available_symbols = MARKET_CONFIGS[market_type]["symbols"]
    symbols = st.multiselect(
        "Select Symbols",
        options=available_symbols,
        default=[available_symbols[0]] if available_symbols else [],
        help="Choose symbols to analyze"
    )
    
    # Preset selector
    st.subheader("📋 Strategy Preset")
    preset = st.selectbox(
        "Select Preset",
        options=list(PRESETS.keys()),
        help="Pre-configured strategy settings"
    )
    
    # Apply preset
    preset_config = PRESETS[preset]
    
    # Analysis parameters
    st.subheader("📊 Analysis Parameters")
    
    lookback_days = st.slider(
        "Lookback Period (days)",
        min_value=14,
        max_value=365,
        value=60,
        step=1
    )
    
    max_signals = st.slider(
        "Max Signals",
        min_value=5,
        max_value=50,
        value=15,
        step=5
    )
    
    # Strategy selection
    st.subheader("🎯 Trading Strategies")
    
    strategies = st.multiselect(
        "Active Strategies",
        options=["trend", "meanrev", "breakout", "hybrid"],
        default=preset_config["strategies"],
        help="Select which strategies to use"
    )
    
    # Indicator weights
    with st.expander("⚖️ Indicator Weights", expanded=False):
        rsi_weight = st.slider("RSI Weight", 0.0, 2.0, preset_config["rsi_weight"], 0.1)
        macd_weight = st.slider("MACD Weight", 0.0, 2.0, preset_config["macd_weight"], 0.1)
        bollinger_weight = st.slider("Bollinger Weight", 0.0, 2.0, preset_config["bollinger_weight"], 0.1)
        volume_weight = st.slider("Volume Weight", 0.0, 2.0, preset_config["volume_weight"], 0.1)
        momentum_weight = st.slider("Momentum Weight", 0.0, 2.0, preset_config["momentum_weight"], 0.1)
    
    # Regime multipliers
    with st.expander("🌡️ Regime Multipliers", expanded=False):
        uptrend_mult = st.slider("Uptrend", 0.5, 2.0, REGIME_MULTIPLIERS["uptrend"], 0.1)
        downtrend_mult = st.slider("Downtrend", 0.5, 2.0, REGIME_MULTIPLIERS["downtrend"], 0.1)
        chop_mult = st.slider("Choppy", 0.5, 2.0, REGIME_MULTIPLIERS["chop"], 0.1)
        highvol_mult = st.slider("High Volatility", 0.5, 2.0, REGIME_MULTIPLIERS["high_vol"], 0.1)
    
    # Decision thresholds
    st.subheader("🎚️ Decision Thresholds")
    
    buy_threshold = st.slider(
        "Buy Threshold",
        min_value=0.1,
        max_value=1.0,
        value=preset_config["buy_threshold"],
        step=0.05
    )
    
    sell_threshold = st.slider(
        "Sell Threshold",
        min_value=-1.0,
        max_value=-0.1,
        value=preset_config["sell_threshold"],
        step=0.05
    )
    
    # Backtesting
    st.subheader("📊 Backtesting")
    
    enable_backtest = st.checkbox("Enable Backtest", value=True)
    
    if enable_backtest:
        hold_days = st.slider("Hold Days", 1, 30, 5)
        take_profit = st.slider("Take Profit %", 1.0, 20.0, 5.0, 0.5)
        stop_loss = st.slider("Stop Loss %", 1.0, 10.0, 2.0, 0.5)
    
    # Advanced settings
    with st.expander("🔧 Advanced Settings", expanded=False):
        prior_strength = st.slider("Prior Strength", 0.0, 50.0, 10.0, 1.0)
        half_life_days = st.slider("Half-Life Days", 5.0, 60.0, 15.0, 1.0)
        beam_width = st.slider("Beam Width", 16, 64, 32, 8)

# Main content tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Analysis", "📈 Charts", "🎯 Signals", "📜 Log"])

def run_analysis(symbol: str):
    """Run comprehensive analysis for a symbol"""
    try:
        # Update configurations with user settings
        INDICATORS_CONFIG['rsi']['weight'] = rsi_weight
        INDICATORS_CONFIG['macd']['weight'] = macd_weight
        INDICATORS_CONFIG['bollinger']['weight'] = bollinger_weight
        INDICATORS_CONFIG['volume_ratio']['weight'] = volume_weight
        INDICATORS_CONFIG['momentum']['weight'] = momentum_weight
        
        REGIME_MULTIPLIERS['uptrend'] = uptrend_mult
        REGIME_MULTIPLIERS['downtrend'] = downtrend_mult
        REGIME_MULTIPLIERS['chop'] = chop_mult
        REGIME_MULTIPLIERS['high_vol'] = highvol_mult
        
        SIGNAL_THRESHOLDS['buy'] = buy_threshold
        SIGNAL_THRESHOLDS['sell'] = sell_threshold
        
        # Run analysis
        result = analyze_market(
            symbol=symbol,
            market_type=market_type,
            lookback_days=lookback_days,
            top_signals=max_signals,
            strategies=strategies,
            prior_strength=prior_strength,
            half_life_days=half_life_days
        )
        
        # Additional backtest if needed
        if enable_backtest and 'signals' in result:
            from financial_market_analyzer_v2 import Signal
            signals = []
            for s_dict in result['signals']:
                # Convert dict back to Signal objects for backtest
                signal = Signal(
                    timestamp=pd.Timestamp(s_dict['timestamp']),
                    symbol=s_dict['symbol'],
                    action=s_dict['action'],
                    strength=s_dict['strength'],
                    confidence=s_dict['confidence'],
                    strategy=s_dict['strategy'],
                    indicators={},
                    price=s_dict['price'],
                    atr=s_dict.get('atr', 0),
                    volume=s_dict['volume']
                )
                signals.append(signal)
            
            result['backtest'] = backtest(
                signals,
                hold_days=hold_days,
                take_profit=take_profit/100,
                stop_loss=stop_loss/100
            )
        
        return result
        
    except Exception as e:
        st.error(f"Error analyzing {symbol}: {str(e)}")
        return None

# Tab 1: Analysis Dashboard
with tab1:
    st.header("Market Analysis Dashboard")
    
    if st.button("🚀 Run Analysis", type="primary", use_container_width=True):
        if symbols:
            progress = st.progress(0)
            results = []
            
            for i, symbol in enumerate(symbols):
                progress.progress((i + 1) / len(symbols))
                result = run_analysis(symbol)
                if result:
                    results.append(result)
                    st.session_state.current_data = result
            
            progress.empty()
            
            if results:
                st.success(f"✅ Analysis complete for {len(results)} symbol(s)")
                
                # Display metrics
                st.subheader("Summary Metrics")
                
                cols = st.columns(min(4, len(results)))
                for i, result in enumerate(results[:4]):
                    with cols[i]:
                        st.metric(
                            label=result['symbol'],
                            value=f"${result['current_price']:.2f}",
                            delta=f"{result.get('volatility_pct', 0):.1f}% vol"
                        )
                        
                        # Regime indicator
                        regime = result.get('regime', {}).get('regime', 'unknown')
                        regime_color = {
                            'uptrend': '🟢',
                            'downtrend': '🔴',
                            'chop': '🟡',
                            'high_vol': '⚡'
                        }.get(regime, '⚪')
                        
                        st.write(f"{regime_color} {regime.title()}")
                        
                        # Tailwind
                        tailwind = result.get('tailwind', 0)
                        if tailwind > 0:
                            st.write(f"🔥 Tailwind: {tailwind:.1%}")
                        elif tailwind < 0:
                            st.write(f"❄️ Headwind: {abs(tailwind):.1%}")
                        
                        # Signal counts by strategy
                        signals = result.get('signals', [])
                        strategy_counts = {}
                        for sig in signals:
                            strat = sig.get('strategy', 'unknown')
                            strategy_counts[strat] = strategy_counts.get(strat, 0) + 1
                        
                        if strategy_counts:
                            st.caption("Signals by Strategy:")
                            for strat, count in strategy_counts.items():
                                st.caption(f"  {strat}: {count}")
                
                # Backtest results
                if enable_backtest and results[0].get('backtest'):
                    st.divider()
                    st.subheader("📊 Backtest Results")
                    
                    bt_cols = st.columns(len(results))
                    for i, result in enumerate(results):
                        with bt_cols[i]:
                            bt = result.get('backtest', {})
                            st.write(f"**{result['symbol']}**")
                            st.write(f"Trades: {bt.get('trades', 0)}")
                            st.write(f"Hit Rate: {bt.get('hit_rate', 0):.1%}")
                            st.write(f"Avg Return: {bt.get('avg_return', 0):.2%}")
                            st.write(f"Sharpe: {bt.get('sharpe', 0):.2f}")
                            st.write(f"Max DD: {bt.get('max_dd', 0):.1%}")
        else:
            st.warning("Please select at least one symbol")

# Tab 2: Charts
with tab2:
    st.header("Technical Analysis Charts")
    
    if st.session_state.current_data:
        result = st.session_state.current_data
        
        # Fetch fresh data for charting
        symbol = result['symbol']
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="6mo")
        
        if not df.empty:
            # Calculate indicators
            from financial_market_analyzer_v2 import calculate_rsi, calculate_macd, calculate_bollinger_bands
            
            rsi = calculate_rsi(df['Close'])
            macd, signal, histogram = calculate_macd(df['Close'])
            bb_upper, bb_middle, bb_lower = calculate_bollinger_bands(df['Close'])
            
            # Create subplots
            fig = make_subplots(
                rows=4, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                row_heights=[0.5, 0.15, 0.15, 0.2],
                subplot_titles=(
                    f'{symbol} - {result.get("regime", {}).get("regime", "").title()}',
                    'RSI',
                    'MACD',
                    'Volume'
                )
            )
            
            # Candlestick chart
            fig.add_trace(
                go.Candlestick(
                    x=df.index,
                    open=df['Open'],
                    high=df['High'],
                    low=df['Low'],
                    close=df['Close'],
                    name='Price'
                ),
                row=1, col=1
            )
            
            # Bollinger Bands
            fig.add_trace(
                go.Scatter(x=df.index, y=bb_upper, name='BB Upper',
                          line=dict(color='gray', width=1, dash='dash')),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=bb_lower, name='BB Lower',
                          line=dict(color='gray', width=1, dash='dash')),
                row=1, col=1
            )
            
            # Add signals
            signals = result.get('signals', [])
            for sig in signals:
                color = 'green' if sig['action'] == 'buy' else 'red'
                symbol_marker = 'triangle-up' if sig['action'] == 'buy' else 'triangle-down'
                
                fig.add_trace(
                    go.Scatter(
                        x=[pd.Timestamp(sig['timestamp'])],
                        y=[sig['price']],
                        mode='markers+text',
                        name=f"{sig['strategy']}-{sig['action']}",
                        marker=dict(color=color, size=10, symbol=symbol_marker),
                        text=sig['strategy'][:1].upper(),
                        textposition="top center",
                        showlegend=False
                    ),
                    row=1, col=1
                )
            
            # RSI
            fig.add_trace(
                go.Scatter(x=df.index, y=rsi, name='RSI', line=dict(color='purple')),
                row=2, col=1
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
            
            # MACD
            fig.add_trace(
                go.Scatter(x=df.index, y=macd, name='MACD', line=dict(color='blue')),
                row=3, col=1
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=signal, name='Signal', line=dict(color='red')),
                row=3, col=1
            )
            fig.add_trace(
                go.Bar(x=df.index, y=histogram, name='Histogram', marker_color='gray'),
                row=3, col=1
            )
            
            # Volume
            colors = ['green' if df['Close'].iloc[i] >= df['Open'].iloc[i] else 'red'
                     for i in range(len(df))]
            fig.add_trace(
                go.Bar(x=df.index, y=df['Volume'], name='Volume', marker_color=colors),
                row=4, col=1
            )
            
            fig.update_layout(height=900, showlegend=True, xaxis_rangeslider_visible=False)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run analysis to see charts")

# Tab 3: Signals
with tab3:
    st.header("Trading Signals & Strategy Analysis")
    
    if st.session_state.current_data and st.session_state.current_data.get('signals'):
        signals = st.session_state.current_data['signals']
        
        # Create signals dataframe
        signals_df = pd.DataFrame(signals)
        
        # Format columns
        if not signals_df.empty:
            signals_df['timestamp'] = pd.to_datetime(signals_df['timestamp'])
            signals_df['date'] = signals_df['timestamp'].dt.strftime('%Y-%m-%d')
            signals_df['time'] = signals_df['timestamp'].dt.strftime('%H:%M')
            
            # Display formatted table
            display_df = signals_df[[
                'date', 'time', 'symbol', 'strategy', 'action',
                'strength', 'confidence', 'price', 'atr'
            ]].copy()
            
            # Style the dataframe
            def style_action(val):
                if val == 'buy':
                    return 'background-color: #d4edda; color: #155724'
                elif val == 'sell':
                    return 'background-color: #f8d7da; color: #721c24'
                return ''
            
            def style_strategy(val):
                colors = {
                    'trend': 'background-color: #4a9eff; color: white',
                    'meanrev': 'background-color: #ff9f4a; color: white',
                    'breakout': 'background-color: #4aff9f; color: black',
                    'hybrid': 'background-color: #ff4a9f; color: white'
                }
                return colors.get(val, '')
            
            styled_df = display_df.style.applymap(
                style_action, subset=['action']
            ).applymap(
                style_strategy, subset=['strategy']
            ).format({
                'strength': '{:.3f}',
                'confidence': '{:.1%}',
                'price': '${:.2f}',
                'atr': '{:.2f}'
            })
            
            st.dataframe(styled_df, use_container_width=True, hide_index=True)
            
            # Signal statistics by strategy
            st.subheader("📊 Strategy Performance")
            
            strategy_stats = signals_df.groupby('strategy').agg({
                'action': 'count',
                'strength': 'mean',
                'confidence': 'mean'
            }).round(3)
            strategy_stats.columns = ['Count', 'Avg Strength', 'Avg Confidence']
            
            st.dataframe(strategy_stats)
            
            # Optimal pairs if available
            if st.session_state.current_data.get('optimal_pairs'):
                st.subheader("🎯 Optimal Entry/Exit Pairs")
                pairs = st.session_state.current_data['optimal_pairs']
                
                for i, (entry, exit) in enumerate(pairs[:5]):
                    with st.expander(f"Pair {i+1}: {entry['symbol']}", expanded=i==0):
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Entry Signal**")
                            st.write(f"Date: {entry['timestamp']}")
                            st.write(f"Strategy: {entry['strategy']}")
                            st.write(f"Price: ${entry['price']}")
                            st.write(f"Strength: {entry['strength']:.3f}")
                        
                        with col2:
                            st.write("**Exit Signal**")
                            st.write(f"Date: {exit['timestamp']}")
                            st.write(f"Strategy: {exit['strategy']}")
                            st.write(f"Price: ${exit['price']}")
                            profit = (exit['price'] - entry['price']) / entry['price'] * 100
                            st.write(f"**Profit: {profit:.2f}%**")
    else:
        st.info("No signals generated. Try adjusting parameters or selecting different symbols.")

# Tab 4: Log
with tab4:
    st.header("📜 Analysis Log")
    
    if st.session_state.logger.entries:
        # Filter controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            level_filter = st.selectbox(
                "Filter Level",
                options=["All", "INFO", "DEBUG", "ERROR"],
                index=0
            )
        
        with col2:
            category_filter = st.selectbox(
                "Filter Category",
                options=["All"] + list(set(e['category'] for e in st.session_state.logger.entries)),
                index=0
            )
        
        with col3:
            if st.button("📥 Download Log"):
                with open(st.session_state.logger.filename, 'r') as f:
                    log_content = f.read()
                st.download_button(
                    "Download Markdown",
                    log_content,
                    st.session_state.logger.filename,
                    "text/markdown"
                )
        
        # Display filtered log entries
        for entry in reversed(st.session_state.logger.entries[-50:]):
            if (level_filter == "All" or entry['level'].upper() == level_filter) and \
               (category_filter == "All" or entry['category'] == category_filter):
                
                level_emoji = {
                    'info': 'ℹ️',
                    'debug': '🔍',
                    'error': '❌'
                }.get(entry['level'], '📝')
                
                st.write(f"{level_emoji} **[{entry['timestamp']}] {entry['category']}** - {entry['message']}")
                
                if entry.get('data'):
                    with st.expander("Details"):
                        st.json(entry['data'])
    else:
        st.info("No log entries yet. Run an analysis to generate logs.")

# Footer
st.divider()
st.caption(f"Financial Markets Portal v2.0 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
st.caption("⚠️ Educational purposes only. Not financial advice.")

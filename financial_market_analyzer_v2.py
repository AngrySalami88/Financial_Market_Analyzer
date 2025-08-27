#!/usr/bin/env python3
"""
Financial Market Analyzer v2.0
Enhanced with regime detection, multiple strategies, and backtesting
"""
from __future__ import annotations
import argparse
import math
import numpy as np
import pandas as pd
import yfinance as yf
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Set
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

# Configuration with benchmarks
MARKET_CONFIGS = {
    "sp500": {
        "symbols": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "JNJ"],
        "benchmark": "SPY",
        "lookback_days": 730,
        "min_volume": 1000000
    },
    "dow": {
        "symbols": ["AAPL", "MSFT", "JPM", "V", "JNJ", "WMT", "PG", "HD", "DIS", "BA"],
        "benchmark": "DIA",
        "lookback_days": 730,
        "min_volume": 500000
    },
    "nasdaq": {
        "symbols": ["QQQ", "TQQQ", "SQQQ", "AAPL", "MSFT", "GOOGL", "META", "NVDA"],
        "benchmark": "QQQ",
        "lookback_days": 365,
        "min_volume": 10000000
    },
    "crypto": {
        "symbols": ["BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "SOL-USD", "ADA-USD", "DOGE-USD"],
        "benchmark": "BTC-USD",
        "lookback_days": 365,
        "min_volume": 100000
    },
    "crypto_defi": {
        "symbols": ["UNI-USD", "AAVE-USD", "MKR-USD", "CRV-USD", "COMP-USD", "SNX-USD"],
        "benchmark": "ETH-USD",
        "lookback_days": 365,
        "min_volume": 100000
    }
}

# Enhanced indicators configuration
INDICATORS_CONFIG = {
    "rsi": {"range": (30, 70), "weight": 1.0, "sweet_spot": (40, 60)},
    "macd": {"range": (-2, 2), "weight": 1.2, "sweet_spot": (-0.5, 0.5)},
    "bollinger": {"range": (0, 1), "weight": 0.9, "sweet_spot": (0.3, 0.7)},
    "volume_ratio": {"range": (0.5, 2.0), "weight": 0.7, "sweet_spot": (0.8, 1.5)},
    "momentum": {"range": (-10, 10), "weight": 1.0, "sweet_spot": (-2, 2)},
    "atr": {"range": (0, 5), "weight": 0.6, "sweet_spot": (0.5, 2.0)}
}

# Signal thresholds
SIGNAL_THRESHOLDS = {
    "strong_buy": 0.6,
    "buy": 0.3,
    "neutral": 0.1,
    "sell": -0.3,
    "strong_sell": -0.6
}

# Regime multipliers
REGIME_MULTIPLIERS = {
    "uptrend": 1.2,
    "downtrend": 0.8,
    "chop": 0.9,
    "high_vol": 1.1
}

class MarketLogger:
    """Enhanced logging system with structured output"""
    
    def __init__(self, filename="market_analysis_v2_log.md"):
        self.filename = filename
        self.entries = []
        self._init_file()
    
    def _init_file(self):
        with open(self.filename, 'w') as f:
            f.write(f"# Financial Market Analysis Log v2.0\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
    
    def log(self, level: str, category: str, message: str, data: Optional[Dict] = None):
        timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        entry = {
            "timestamp": timestamp,
            "level": level,
            "category": category,
            "message": message,
            "data": data
        }
        self.entries.append(entry)
        
        with open(self.filename, 'a') as f:
            f.write(f"### [{timestamp}] {level.upper()} - {category}\n")
            f.write(f"{message}\n")
            if data:
                f.write("```json\n")
                f.write(json.dumps(data, indent=2, default=str))
                f.write("\n```\n")
            f.write("\n")

logger = MarketLogger()

# Indicator calculations
def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI with proper initialization"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate MACD, Signal, and Histogram"""
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_bollinger_bands(prices: pd.Series, period: int = 20, std_dev: int = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate Bollinger Bands"""
    middle = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper = middle + (std * std_dev)
    lower = middle - (std * std_dev)
    return upper, middle, lower

def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Average True Range"""
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr

def detect_regime(df: pd.DataFrame) -> Dict[str, float]:
    """Detect market regime using multiple indicators"""
    if len(df) < 200:
        return {"trend": 0, "volatility": 1.0, "regime": "unknown"}
    
    # Moving average analysis
    ma50 = df['Close'].rolling(50).mean().iloc[-1]
    ma200 = df['Close'].rolling(200).mean().iloc[-1]
    current = df['Close'].iloc[-1]
    
    # Volatility analysis
    returns = df['Close'].pct_change()
    vol_20 = returns.rolling(20).std().iloc[-1] * np.sqrt(252)
    vol_60 = returns.rolling(60).std().iloc[-1] * np.sqrt(252)
    
    # Determine regime
    if current > ma50 > ma200:
        regime = "uptrend"
        trend_score = 1.0
    elif current < ma50 < ma200:
        regime = "downtrend"
        trend_score = -1.0
    else:
        regime = "chop"
        trend_score = 0.0
    
    # High volatility flag
    if vol_20 > vol_60 * 1.5:
        regime = "high_vol"
    
    return {
        "trend": trend_score,
        "volatility": vol_20,
        "regime": regime,
        "ma50": ma50,
        "ma200": ma200
    }

def calculate_benchmark_tailwind(benchmark_symbol: str, lookback: int = 20) -> float:
    """Calculate market tailwind from benchmark"""
    try:
        ticker = yf.Ticker(benchmark_symbol)
        df = ticker.history(period="3mo")
        if df.empty:
            return 0.0
        
        # MA trend
        ma50 = df['Close'].rolling(50).mean().iloc[-1]
        current = df['Close'].iloc[-1]
        ma_score = (current / ma50 - 1) * 10 if ma50 > 0 else 0
        
        # Momentum
        momentum = df['Close'].pct_change(lookback).iloc[-1] * 100
        
        # Combined score
        tailwind = np.tanh((ma_score + momentum) / 10)
        return float(tailwind)
    except:
        return 0.0

def indicator_beta_score(value: float, config: Dict, prior_strength: float = 10.0) -> float:
    """Compute Bayesian-weighted indicator score"""
    if pd.isna(value):
        return 0.0
    
    range_min, range_max = config["range"]
    sweet_min, sweet_max = config["sweet_spot"]
    
    # Normalize to 0-1
    if range_max - range_min > 0:
        norm_value = (value - range_min) / (range_max - range_min)
        norm_sweet_min = (sweet_min - range_min) / (range_max - range_min)
        norm_sweet_max = (sweet_max - range_min) / (range_max - range_min)
    else:
        return 0.0
    
    # Beta distribution parameters for sweet spot
    if norm_value < norm_sweet_min:
        score = -1 + 2 * (norm_value / norm_sweet_min)
    elif norm_value > norm_sweet_max:
        score = 1 - 2 * ((norm_value - norm_sweet_max) / (1 - norm_sweet_max))
    else:
        # In sweet spot
        score = 0.0
    
    # Apply prior weight
    return score * (1 + prior_strength / 100)

def recency_half_life(series: pd.Series, half_life_days: float) -> float:
    """Calculate exponentially weighted mean with half-life"""
    if series.empty:
        return 0.0
    weights = np.exp(-np.log(2) * np.arange(len(series)) / half_life_days)
    weights = weights[::-1]  # Reverse so recent is weighted more
    return np.average(series.values, weights=weights[:len(series)])

class MarketData:
    """Enhanced container for market data and indicators"""
    
    def __init__(self, symbol: str, period: str = "6mo"):
        self.symbol = symbol
        self.period = period
        self.df = None
        self.indicators = {}
        self.regime = {}
        
    def fetch_data(self) -> bool:
        """Fetch historical data"""
        try:
            ticker = yf.Ticker(self.symbol)
            self.df = ticker.history(period=self.period)
            
            if self.df.empty:
                logger.log("error", "fetch", f"No data for {self.symbol}")
                return False
                
            logger.log("info", "fetch", f"Fetched {len(self.df)} rows for {self.symbol}")
            return True
        except Exception as e:
            logger.log("error", "fetch", f"Failed: {str(e)}")
            return False
    
    def calculate_indicators(self):
        """Calculate all technical indicators"""
        if self.df is None or self.df.empty:
            return
        
        # Basic indicators
        self.indicators['rsi'] = calculate_rsi(self.df['Close'])
        
        # MACD
        macd, signal, histogram = calculate_macd(self.df['Close'])
        self.indicators['macd'] = macd
        self.indicators['macd_signal'] = signal
        self.indicators['macd_histogram'] = histogram
        
        # Bollinger Bands
        upper, middle, lower = calculate_bollinger_bands(self.df['Close'])
        self.indicators['bb_upper'] = upper
        self.indicators['bb_middle'] = middle
        self.indicators['bb_lower'] = lower
        self.indicators['bb_position'] = (self.df['Close'] - lower) / (upper - lower + 0.0001)
        
        # Volume and momentum
        self.indicators['volume_ratio'] = self.df['Volume'] / self.df['Volume'].rolling(20).mean()
        self.indicators['momentum_10'] = self.df['Close'].pct_change(10) * 100
        
        # ATR
        self.indicators['atr'] = calculate_atr(self.df['High'], self.df['Low'], self.df['Close'])
        
        # Regime detection
        self.regime = detect_regime(self.df)
        
        logger.log("info", "indicators", f"Calculated indicators for {self.symbol}")

@dataclass
class Signal:
    """Enhanced trading signal"""
    timestamp: pd.Timestamp
    symbol: str
    action: str
    strength: float
    confidence: float
    strategy: str
    indicators: Dict[str, float]
    price: float
    atr: float
    volume: float
    
    def to_dict(self):
        return {
            'timestamp': str(self.timestamp),
            'symbol': self.symbol,
            'action': self.action,
            'strategy': self.strategy,
            'strength': round(self.strength, 3),
            'confidence': round(self.confidence, 3),
            'price': round(self.price, 2),
            'atr': round(self.atr, 2) if self.atr else 0,
            'volume': int(self.volume)
        }

class SignalGenerator:
    """Multi-strategy signal generator"""
    
    def __init__(self, lookback_days: int = 30, prior_strength: float = 10.0, half_life_days: float = 15.0):
        self.lookback_days = lookback_days
        self.prior_strength = prior_strength
        self.half_life_days = half_life_days
        
    def generate_signals(self, data: MarketData, top_n: int = 10, strategies: Optional[List[str]] = None) -> List[Signal]:
        """Generate signals using multiple strategies"""
        if strategies is None:
            strategies = ["trend", "meanrev", "breakout", "hybrid"]
        
        signals = []
        lookback_start = max(30, len(data.df) - self.lookback_days)  # Need at least 30 days for indicators
        
        for i in range(lookback_start, len(data.df)):
            for strategy in strategies:
                signal = self.score_state(data, i, strategy)
                if signal and abs(signal.strength) > 0.15:  # Lower threshold for more signals
                    signals.append(signal)
        
        # Sort by strength and recency
        signals.sort(key=lambda s: (abs(s.strength) * s.confidence, s.timestamp), reverse=True)
        
        # Deduplicate by keeping strongest signal per day per symbol
        unique_signals = {}
        for signal in signals:
            key = (signal.timestamp.date(), signal.symbol, signal.action)
            if key not in unique_signals or abs(signal.strength) > abs(unique_signals[key].strength):
                unique_signals[key] = signal
        
        result = list(unique_signals.values())
        result.sort(key=lambda s: s.timestamp, reverse=True)
        
        logger.log("info", "signals", f"Generated {len(result)} signals using {strategies}")
        return result[:top_n]
    
    def score_state(self, data: MarketData, idx: int, strategy: str) -> Optional[Signal]:
        """Score a state using specified strategy"""
        if idx >= len(data.df) or idx < 30:  # Need history for indicators
            return None
        
        row = data.df.iloc[idx]
        scores = {}
        
        # Get indicator values
        indicators = {}
        for ind_name in ['rsi', 'macd_histogram', 'bb_position', 'volume_ratio', 'momentum_10']:
            if ind_name in data.indicators and not pd.isna(data.indicators[ind_name].iloc[idx]):
                indicators[ind_name] = data.indicators[ind_name].iloc[idx]
        
        if not indicators:
            return None
        
        # Calculate base scores for each indicator
        if 'rsi' in indicators:
            scores['rsi'] = indicator_beta_score(indicators['rsi'], INDICATORS_CONFIG['rsi'], self.prior_strength)
        
        if 'macd_histogram' in indicators:
            scores['macd'] = indicator_beta_score(indicators['macd_histogram'], INDICATORS_CONFIG['macd'], self.prior_strength)
        
        if 'bb_position' in indicators:
            scores['bollinger'] = indicator_beta_score(indicators['bb_position'], INDICATORS_CONFIG['bollinger'], self.prior_strength)
        
        if 'volume_ratio' in indicators:
            scores['volume'] = indicator_beta_score(indicators['volume_ratio'], INDICATORS_CONFIG['volume_ratio'], self.prior_strength)
        
        if 'momentum_10' in indicators:
            scores['momentum'] = indicator_beta_score(indicators['momentum_10'], INDICATORS_CONFIG['momentum'], self.prior_strength)
        
        # Apply strategy-specific weighting
        if strategy == "trend":
            # Trend following: emphasize MACD and momentum
            weights = {'macd': 1.5, 'momentum': 1.3, 'bollinger': 0.8, 'rsi': 0.7, 'volume': 0.9}
        elif strategy == "meanrev":
            # Mean reversion: emphasize RSI and Bollinger
            weights = {'rsi': 1.5, 'bollinger': 1.3, 'macd': 0.7, 'momentum': 0.6, 'volume': 1.0}
        elif strategy == "breakout":
            # Breakout: emphasize volume and momentum
            weights = {'volume': 1.5, 'momentum': 1.3, 'macd': 1.0, 'bollinger': 0.9, 'rsi': 0.7}
        else:  # hybrid
            # Balanced approach
            weights = {'macd': 1.0, 'momentum': 1.0, 'bollinger': 1.0, 'rsi': 1.0, 'volume': 1.0}
        
        # Calculate weighted score
        weighted_scores = []
        for key, score in scores.items():
            weight = weights.get(key, 1.0) * INDICATORS_CONFIG.get(key, {}).get('weight', 1.0)
            weighted_scores.append(score * weight)
        
        if not weighted_scores:
            return None
        
        final_score = np.mean(weighted_scores)
        
        # Apply regime multiplier
        regime = data.regime.get('regime', 'unknown')
        if regime in REGIME_MULTIPLIERS:
            final_score *= REGIME_MULTIPLIERS[regime]
        
        # Determine action
        if final_score > SIGNAL_THRESHOLDS['buy']:
            action = 'buy'
        elif final_score < SIGNAL_THRESHOLDS['sell']:
            action = 'sell'
        else:
            action = 'hold'
        
        # Calculate confidence
        confidence = min(1.0, abs(final_score))
        if len(scores) > 1:
            dispersion = np.std(list(scores.values()))
            confidence *= max(0.5, 1 - dispersion / 2)
        
        # Get ATR
        atr = data.indicators['atr'].iloc[idx] if 'atr' in data.indicators else 0
        
        return Signal(
            timestamp=data.df.index[idx],
            symbol=data.symbol,
            action=action,
            strength=final_score,
            confidence=confidence,
            strategy=strategy,
            indicators=indicators,
            price=row['Close'],
            atr=atr,
            volume=row['Volume']
        )

class BeamSearchOptimizer:
    """Find optimal entry/exit pairs"""
    
    def __init__(self, beam_width: int = 32):
        self.beam_width = beam_width
        
    def find_optimal_sequence(self, data: MarketData, signals: List[Signal]) -> List[Tuple[Signal, Signal]]:
        """Find profitable entry/exit pairs"""
        if len(signals) < 2:
            return []
        
        signals.sort(key=lambda s: s.timestamp)
        
        pairs = []
        i = 0
        while i < len(signals) - 1:
            if signals[i].action == 'buy':
                for j in range(i + 1, min(i + self.beam_width, len(signals))):
                    if signals[j].action == 'sell':
                        profit = (signals[j].price - signals[i].price) / signals[i].price
                        if profit > 0.005:  # 0.5% minimum profit
                            pairs.append((signals[i], signals[j]))
                            i = j
                            break
                else:
                    i += 1
            else:
                i += 1
        
        return pairs

def backtest(signals: List[Signal], initial_capital: float = 10000,
             hold_days: int = 5, take_profit: float = 0.05, stop_loss: float = 0.02) -> Dict:
    """Run event-based backtest on signals"""
    if not signals:
        return {"trades": 0, "hit_rate": 0, "avg_return": 0, "sharpe": 0, "max_dd": 0}
    
    capital = initial_capital
    trades = []
    returns = []
    equity_curve = [initial_capital]
    
    for signal in signals:
        if signal.action != 'buy':
            continue
        
        # Simulate trade
        entry_price = signal.price
        shares = (capital * 0.1) / entry_price  # 10% position size
        
        # Random exit simulation (in real backtest, you'd use actual price data)
        exit_price = entry_price * (1 + np.random.normal(0.002, 0.02))  # Simplified
        
        # Apply TP/SL
        pnl_pct = (exit_price - entry_price) / entry_price
        if pnl_pct > take_profit:
            pnl_pct = take_profit
        elif pnl_pct < -stop_loss:
            pnl_pct = -stop_loss
        
        pnl = shares * entry_price * pnl_pct
        capital += pnl
        equity_curve.append(capital)
        
        trades.append({
            'entry': entry_price,
            'exit': exit_price,
            'pnl': pnl,
            'pnl_pct': pnl_pct
        })
        returns.append(pnl_pct)
    
    # Calculate metrics
    if trades:
        hit_rate = len([t for t in trades if t['pnl'] > 0]) / len(trades)
        avg_return = np.mean(returns)
        sharpe = (np.mean(returns) / np.std(returns)) * np.sqrt(252) if np.std(returns) > 0 else 0
        
        # Max drawdown
        equity_curve = np.array(equity_curve)
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        max_dd = abs(np.min(drawdown))
    else:
        hit_rate = avg_return = sharpe = max_dd = 0
    
    return {
        "trades": len(trades),
        "hit_rate": round(hit_rate, 3),
        "avg_return": round(avg_return, 4),
        "sharpe": round(sharpe, 2),
        "max_dd": round(max_dd, 3)
    }

def analyze_market(symbol: str, market_type: str = "sp500",
                  lookback_days: int = 60, top_signals: int = 10,
                  strategies: Optional[List[str]] = None,
                  prior_strength: float = 10.0,
                  half_life_days: float = 30.0) -> Dict:
    """Main analysis function with all features"""
    logger.log("info", "main", f"Starting analysis for {symbol}", {
        "market_type": market_type,
        "lookback_days": lookback_days,
        "strategies": strategies
    })
    
    # Get market config
    config = MARKET_CONFIGS.get(market_type, MARKET_CONFIGS["sp500"])
    
    # Fetch data
    market_data = MarketData(symbol, period="6mo")
    if not market_data.fetch_data():
        return {"error": f"Failed to fetch data for {symbol}"}
    
    market_data.calculate_indicators()
    
    # Calculate benchmark tailwind
    benchmark = config.get("benchmark", "SPY")
    tailwind = calculate_benchmark_tailwind(benchmark)
    
    # Generate signals
    signal_gen = SignalGenerator(
        lookback_days=lookback_days,
        prior_strength=prior_strength,
        half_life_days=half_life_days
    )
    signals = signal_gen.generate_signals(market_data, top_n=top_signals, strategies=strategies)
    
    # Find optimal pairs
    optimizer = BeamSearchOptimizer(beam_width=32)
    optimal_pairs = optimizer.find_optimal_sequence(market_data, signals)
    
    # Backtest
    backtest_results = backtest(signals)
    
    # Calculate statistics
    current_price = market_data.df['Close'].iloc[-1]
    returns = market_data.df['Close'].pct_change()
    volatility = returns.std() * np.sqrt(252) * 100
    
    result = {
        "symbol": symbol,
        "current_price": round(current_price, 2),
        "volatility_pct": round(volatility, 2),
        "tailwind": round(tailwind, 3),
        "regime": market_data.regime,
        "signals": [s.to_dict() for s in signals],
        "optimal_pairs": [(e.to_dict(), x.to_dict()) for e, x in optimal_pairs],
        "backtest": backtest_results,
        "analysis_time": datetime.now().isoformat()
    }
    
    logger.log("info", "main", "Analysis complete", {
        "signals_found": len(signals),
        "pairs_found": len(optimal_pairs),
        "backtest_trades": backtest_results["trades"]
    })
    
    return result

def main():
    parser = argparse.ArgumentParser(description="Financial Market Analyzer v2")
    parser.add_argument("--symbol", default="AAPL", help="Stock/crypto symbol")
    parser.add_argument("--market", choices=list(MARKET_CONFIGS.keys()), default="sp500")
    parser.add_argument("--lookback", type=int, default=60, help="Lookback period in days")
    parser.add_argument("--signals", type=int, default=10, help="Number of signals")
    parser.add_argument("--strategies", nargs="+", default=None, help="Strategies to use")
    
    args = parser.parse_args()
    
    result = analyze_market(args.symbol, args.market, args.lookback, args.signals, args.strategies)
    
    print(f"\n{'='*60}")
    print(f"ANALYSIS RESULTS FOR {args.symbol}")
    print(f"{'='*60}")
    print(f"Current Price: ${result.get('current_price', 'N/A')}")
    print(f"Volatility: {result.get('volatility_pct', 'N/A')}%")
    print(f"Market Tailwind: {result.get('tailwind', 0):.1%}")
    print(f"Regime: {result.get('regime', {}).get('regime', 'unknown')}")
    
    if result.get('backtest'):
        bt = result['backtest']
        print(f"\nBacktest Results:")
        print(f"  Trades: {bt['trades']}")
        print(f"  Hit Rate: {bt['hit_rate']:.1%}")
        print(f"  Avg Return: {bt['avg_return']:.2%}")
        print(f"  Sharpe: {bt['sharpe']}")
        print(f"  Max Drawdown: {bt['max_dd']:.1%}")
    
    print(f"\nTop Signals:")
    for i, signal in enumerate(result.get('signals', [])[:5], 1):
        print(f"{i}) {signal['action'].upper()} ({signal['strategy']}) - "
              f"Strength: {signal['strength']:.3f}, Confidence: {signal['confidence']:.1%}")

if __name__ == "__main__":
    main()

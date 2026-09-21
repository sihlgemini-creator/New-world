import pandas as pd
import numpy as np
import full_history_replica.fh_config as fh_config

def calculate_metrics(trades_df):
    if trades_df.empty:
        return None
        
    total_trades = len(trades_df)
    winners = trades_df[trades_df['Points'] > 0]
    losers = trades_df[trades_df['Points'] <= 0]
    
    num_winners = len(winners)
    num_losers = len(losers)
    win_rate = (num_winners / total_trades) * 100 if total_trades > 0 else 0
    
    total_points = trades_df['Points'].sum()
    gross_pnl = trades_df['Points'].sum() * fh_config.LOT_SIZE * fh_config.NIFTY_LOT_MULTIPLIER
    net_pnl = trades_df['P&L'].sum()
    
    avg_pnl = net_pnl / total_trades if total_trades > 0 else 0
    avg_winner = winners['P&L'].mean() if not winners.empty else 0
    avg_loser = losers['P&L'].mean() if not losers.empty else 0
    
    risk_reward = abs(avg_winner / avg_loser) if avg_loser != 0 else float('inf')
    
    gross_profit = winners['P&L'].sum()
    gross_loss = abs(losers['P&L'].sum())
    profit_factor = (gross_profit / gross_loss) if gross_loss != 0 else float('inf')
    
    # Calculate Drawdown
    cumulative_pnl = trades_df['P&L'].cumsum()
    peak = cumulative_pnl.expanding(min_periods=1).max()
    drawdown = peak - cumulative_pnl
    max_drawdown = drawdown.max()
    
    # Risk Metrics
    returns = trades_df['P&L'] / fh_config.INITIAL_CAPITAL
    mean_return = returns.mean()
    std_return = returns.std()
    
    if total_trades > 0:
        days_span = max((pd.to_datetime(trades_df['Date'].iloc[-1]) - pd.to_datetime(trades_df['Date'].iloc[0])).days, 1)
        years = days_span / 365.25
        annual_return = returns.sum() / years if years > 0 else 0
        annual_vol = std_return * np.sqrt(total_trades / years) if years > 0 else 0
    else:
        annual_return = 0
        annual_vol = 0
        
    sharpe = (annual_return - fh_config.RISK_FREE_RATE) / annual_vol if annual_vol != 0 else 0
    
    downside_returns = returns[returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(total_trades / years) if years > 0 and not downside_returns.empty else 0
    sortino = (annual_return - fh_config.RISK_FREE_RATE) / downside_vol if downside_vol != 0 else 0
    
    calmar = annual_return / (max_drawdown / fh_config.INITIAL_CAPITAL) if max_drawdown > 0 else 0
    
    expectancy = (win_rate / 100 * avg_winner) - ((1 - win_rate / 100) * abs(avg_loser))
    recovery_factor = net_pnl / max_drawdown if max_drawdown > 0 else float('inf')
    
    avg_holding_time = trades_df['Days Held'].mean() if 'Days Held' in trades_df.columns else 0
    avg_holding_mins = trades_df['Holding Minutes'].mean() if 'Holding Minutes' in trades_df.columns else 0
    med_holding_mins = trades_df['Holding Minutes'].median() if 'Holding Minutes' in trades_df.columns else 0
    min_holding_mins = trades_df['Holding Minutes'].min() if 'Holding Minutes' in trades_df.columns else 0
    max_holding_mins = trades_df['Holding Minutes'].max() if 'Holding Minutes' in trades_df.columns else 0
    
    # Max losing streak
    is_loser = trades_df['P&L'] <= 0
    losing_streak = (is_loser.groupby((~is_loser).cumsum()).sum()).max()
    
    long_trades = len(trades_df[trades_df['Direction'] == 'LONG'])
    short_trades = len(trades_df[trades_df['Direction'] == 'SHORT'])
    
    # Hard Acceptance Criteria Check
    fails_hard_criteria = False
    if total_trades < 20 or net_pnl <= 0 or profit_factor < 1.15 or sharpe < 0.5 or expectancy <= 0:
        fails_hard_criteria = True
        
    return {
        'Total Trades': total_trades,
        'Winning Trades': num_winners,
        'Losing Trades': num_losers,
        'Win Rate %': round(win_rate, 2),
        'Total Points': round(total_points, 2),
        'Gross P&L': round(gross_pnl, 2),
        'Net P&L': round(net_pnl, 2),
        'Avg P&L/Trade': round(avg_pnl, 2),
        'Avg Winner': round(avg_winner, 2),
        'Avg Loser': round(avg_loser, 2),
        'Risk:Reward': round(risk_reward, 2),
        'Profit Factor': round(profit_factor, 2),
        'Expectancy': round(expectancy, 2),
        'Sharpe': round(sharpe, 2),
        'Sortino': round(sortino, 2),
        'Calmar': round(calmar, 2),
        'Max Drawdown': round(max_drawdown, 2),
        'Recovery Factor': round(recovery_factor, 2),
        'Max Losing Streak': losing_streak,
        'Avg Hold (Days)': round(avg_holding_time, 2),
        'Avg Hold (Mins)': round(avg_holding_mins, 1),
        'Med Hold (Mins)': round(med_holding_mins, 1),
        'Min Hold (Mins)': round(min_holding_mins, 1),
        'Max Hold (Mins)': round(max_holding_mins, 1),
        'Long Trades': long_trades,
        'Short Trades': short_trades,
        'Fails Hard Criteria': fails_hard_criteria,
        'Score': -999999.0 if fails_hard_criteria else 0.0
    }

def rank_results(results_list):
    if not results_list:
        return pd.DataFrame()
        
    df = pd.DataFrame(results_list)
    
    if 'Fails Hard Criteria' in df.columns:
        fails_mask = df['Fails Hard Criteria'].fillna(False).astype(bool)
    else:
        fails_mask = pd.Series(False, index=df.index)
        
    valid_mask = (df['Score'] > -999999) & (~fails_mask)
    
    if valid_mask.any():
        valid_df = df[valid_mask].copy()
        
        p_sharpe = valid_df['Sharpe'].rank(pct=True) * 100
        p_sortino = valid_df['Sortino'].rank(pct=True) * 100
        p_pf = valid_df['Profit Factor'].rank(pct=True) * 100
        p_calmar = valid_df['Calmar'].rank(pct=True) * 100
        p_exp = valid_df['Expectancy'].rank(pct=True) * 100
        p_mdd = (1 - valid_df['Max Drawdown'].rank(pct=True)) * 100
        
        composite_rank_score = (
            (p_sharpe * 0.20) +
            (p_sortino * 0.20) +
            (p_pf * 0.20) +
            (p_calmar * 0.15) +
            (p_exp * 0.15) +
            (p_mdd * 0.10)
        )
        
        df.loc[valid_mask, 'Score'] = composite_rank_score
        
    df = df.sort_values(by='Score', ascending=False).reset_index(drop=True)
    return df

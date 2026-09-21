import pandas as pd
import numpy as np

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
    gross_pnl = trades_df['Points'].sum() * config.LOT_SIZE * config.NIFTY_LOT_MULTIPLIER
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
    
    # Advanced Metrics
    returns = trades_df['P&L'] / config.INITIAL_CAPITAL
    mean_return = returns.mean()
    std_return = returns.std()
    
    # Approx annualized return (assuming 252 trading days per year, scaling by trades per year)
    if total_trades > 0:
        days_span = max((pd.to_datetime(trades_df['Date'].iloc[-1]) - pd.to_datetime(trades_df['Date'].iloc[0])).days, 1)
        years = days_span / 365.25
        annual_return = returns.sum() / years if years > 0 else 0
        annual_vol = std_return * np.sqrt(total_trades / years) if years > 0 else 0
    else:
        annual_return = 0
        annual_vol = 0
        
    sharpe = (annual_return - config.RISK_FREE_RATE) / annual_vol if annual_vol != 0 else 0
    
    downside_returns = returns[returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(total_trades / years) if years > 0 and not downside_returns.empty else 0
    sortino = (annual_return - config.RISK_FREE_RATE) / downside_vol if downside_vol != 0 else 0
    
    calmar = annual_return / (max_drawdown / config.INITIAL_CAPITAL) if max_drawdown > 0 else 0
    
    expectancy = (win_rate / 100 * avg_winner) - ((1 - win_rate / 100) * abs(avg_loser))
    recovery_factor = net_pnl / max_drawdown if max_drawdown > 0 else float('inf')
    
    avg_holding_time = trades_df['Days Held'].mean() if 'Days Held' in trades_df.columns else 0
    
    # Max losing streak
    is_loser = trades_df['P&L'] <= 0
    losing_streak = (is_loser.groupby((~is_loser).cumsum()).sum()).max()
    
    long_trades = len(trades_df[trades_df['Direction'] == 'LONG'])
    short_trades = len(trades_df[trades_df['Direction'] == 'SHORT'])
    
    # Hard Acceptance Criteria Check
    # A strategy is penalized to -999999 if it fails basic viability thresholds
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
        'Long Trades': long_trades,
        'Short Trades': short_trades,
        'Fails Hard Criteria': fails_hard_criteria,
        'Score': -999999.0 if fails_hard_criteria else 0.0 # Will be populated by rank_results percentile scoring
    }

def apply_neighborhood_stability(df):
    """
    Evaluates stability by examining the performance of parameter neighbors.
    Adjusts the final score to heavily penalize isolated spikes and edge-of-grid optimums.
    """
    if 'Raw Parameters' not in df.columns or 'Score' not in df.columns:
        return df
        
    req_cols = ['Indicator', 'Exit Model', 'Holding Period']
    if not all(c in df.columns for c in req_cols):
        return df
        
    grouped = df.groupby(req_cols)
    final_dfs = []
    
    for (ind, em, hp), group in grouped:
        if len(group) < 3:
            final_dfs.append(group)
            continue
            
        scores = group['Score'].values
        raw_params_list = group['Raw Parameters'].tolist()
        
        # Calculate grid min/max for edge detection
        grid_bounds = {}
        if raw_params_list:
            keys = raw_params_list[0].keys()
            for k in keys:
                vals = [p[k] for p in raw_params_list if isinstance(p[k], (int, float))]
                if vals:
                    grid_bounds[k] = (min(vals), max(vals))
                    
        neighbor_adjusted_scores = []
        for i, params in enumerate(raw_params_list):
            neighbor_scores = []
            is_edge = False
            
            for k, v in params.items():
                if k in grid_bounds and isinstance(v, (int, float)):
                    if grid_bounds[k][0] < grid_bounds[k][1]: # Only if grid has range
                        if v == grid_bounds[k][0] or v == grid_bounds[k][1]:
                            is_edge = True
                            
            for j, other_params in enumerate(raw_params_list):
                if i == j: continue
                
                is_neighbor = True
                for k, v in params.items():
                    if k not in other_params:
                        is_neighbor = False
                        break
                        
                    ov = other_params[k]
                    if isinstance(v, (int, float)):
                        if isinstance(v, int):
                            if v < 10: bound = 2
                            elif v <= 30: bound = 4
                            else: bound = 8
                            if abs(v - ov) > bound:
                                is_neighbor = False; break
                        else:
                            if v != 0 and abs(v - ov) / abs(v) > 0.25:
                                is_neighbor = False; break
                    else:
                        if v != ov:
                            is_neighbor = False; break
                            
                if is_neighbor:
                    neighbor_scores.append(scores[j])
                    
            original_score = scores[i]
            if not neighbor_scores:
                adj_score = original_score * 0.9 if is_edge and original_score > 0 else original_score
            else:
                median_neighbor = np.median(neighbor_scores)
                percent_profitable = sum(1 for s in neighbor_scores if s > 0) / len(neighbor_scores)
                
                if median_neighbor < 0 or percent_profitable < 0.4:
                    # Isolated spike penalty
                    adj_score = original_score * 0.1 if original_score > 0 else original_score
                else:
                    # Blend original score with neighborhood median
                    adj_score = (original_score * 0.6) + (median_neighbor * 0.4)
                    
                if is_edge and adj_score > 0:
                    adj_score *= 0.85 # Penalty for edge-of-grid parameters
                    
            neighbor_adjusted_scores.append(adj_score)
            
        group = group.copy()
        group['Score'] = neighbor_adjusted_scores
        final_dfs.append(group)
        
    if final_dfs:
        return pd.concat(final_dfs, ignore_index=True)
    return df

def rank_results(results_list):
    """
    Converts list of result dictionaries into a ranked DataFrame.
    Applies percentile-rank based composite scoring and neighborhood stability filtering.
    """
    if not results_list:
        return pd.DataFrame()
        
    df = pd.DataFrame(results_list)
    
    # Calculate Percentile Ranks for valid (non-failing) candidates
    if 'Fails Hard Criteria' in df.columns:
        fails_mask = df['Fails Hard Criteria'].fillna(False).astype(bool)
    else:
        fails_mask = pd.Series(False, index=df.index)
        
    valid_mask = (df['Score'] > -999999) & (~fails_mask)
    
    if valid_mask.any():
        valid_df = df[valid_mask].copy()
        
        # Percentile ranks (0 to 100)
        p_sharpe = valid_df['Sharpe'].rank(pct=True) * 100
        p_sortino = valid_df['Sortino'].rank(pct=True) * 100
        p_pf = valid_df['Profit Factor'].rank(pct=True) * 100
        p_calmar = valid_df['Calmar'].rank(pct=True) * 100
        p_exp = valid_df['Expectancy'].rank(pct=True) * 100
        p_mdd = (1 - valid_df['Max Drawdown'].rank(pct=True)) * 100 # Lower DD = higher rank
        
        # Normalized Composite Rank Score (No PnL scale dominance)
        composite_rank_score = (
            (p_sharpe * 0.20) +
            (p_sortino * 0.20) +
            (p_pf * 0.20) +
            (p_calmar * 0.15) +
            (p_exp * 0.15) +
            (p_mdd * 0.10)
        )
        
        df.loc[valid_mask, 'Score'] = composite_rank_score
        
    df = apply_neighborhood_stability(df)
    # Sort by Score descending
    df = df.sort_values(by='Score', ascending=False).reset_index(drop=True)
    return df
    
import config # Ensure config is imported for LOT_SIZE etc.

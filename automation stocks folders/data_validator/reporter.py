import os
import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List

def generate_excel_report(aggregated: Dict[str, Any], config_obj) -> Path:
    """
    Generates a beautifully styled and formatted Excel report containing a Summary page
    and separate tabs for each error category and statistics.
    """
    output_dir = Path(config_obj.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "data_integrity_validation_report.xlsx"
    
    metrics = aggregated["metrics"]
    data = aggregated["data"]
    
    # Cap error tables at 50,000 rows to ensure Excel stability and memory efficiency
    MAX_ROWS = 50000
    
    def get_capped_df(records: List[Dict[str, Any]], columns: List[str], sheet_name: str) -> pd.DataFrame:
        if not records:
            # Return empty DataFrame with headers and a clean message row
            df_empty = pd.DataFrame(columns=columns)
            df_empty.loc[0] = ["No errors detected in this category" if c == columns[0] else "" for c in columns]
            return df_empty
            
        if len(records) > MAX_ROWS:
            capped_records = records[:MAX_ROWS].copy()
            # Add a final notice row
            notice_row = {c: "" for c in columns}
            notice_row[columns[0]] = f"TRUNCATED - Showing first {MAX_ROWS} of {len(records)} entries."
            notice_row[columns[-1] if len(columns) > 1 else columns[0]] = "Truncated for file size limits."
            capped_records.append(notice_row)
            return pd.DataFrame(capped_records)[columns]
            
        return pd.DataFrame(records)[columns]

    # Write sheets using pandas ExcelWriter
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        # 1. Summary Sheet - Write manual metadata rows first
        workbook = writer.book
        summary_sheet = workbook.create_sheet(title="Summary")
        writer.sheets["Summary"] = summary_sheet
        
        # Write Title block
        summary_sheet["A1"] = "DATA INTEGRITY VALIDATION ENGINE SUMMARY REPORT"
        summary_sheet["A1"].font = summary_sheet["A1"].font.copy(bold=True, size=14)
        
        # Write KPIs
        summary_sheet["A3"] = "Dataset Metric"
        summary_sheet["B3"] = "Value"
        summary_sheet["A3"].font = summary_sheet["A3"].font.copy(bold=True)
        summary_sheet["B3"].font = summary_sheet["B3"].font.copy(bold=True)
        
        kpis = [
            ("Total Stocks Checked", metrics["Total Stocks"]),
            ("Total Timeframes Checked", metrics["Total Timeframes Checked"]),
            ("Total Rows Checked", metrics["Rows Checked"]),
            ("Total Rows Passed", metrics["Rows Passed"]),
            ("Total Rows Failed", metrics["Rows Failed"]),
            ("Global Data Quality Percentage", f"{metrics['Quality Percentage']:.4f}%"),
            ("Overall Dataset Score", f"{metrics['Overall Score']:.2f}%"),
            ("Dataset Quality Status", metrics["Dataset Status"])
        ]
        for row_idx, (k, v) in enumerate(kpis, start=4):
            summary_sheet[f"A{row_idx}"] = k
            summary_sheet[f"B{row_idx}"] = v
            # Highlight Dataset Status
            if k == "Dataset Quality Status":
                summary_sheet[f"B{row_idx}"].font = summary_sheet[f"B{row_idx}"].font.copy(bold=True)
                
        # Write Stock-level details table starting at row 14
        summary_sheet["A13"] = "PER-STOCK TIME FRAME DETAILS"
        summary_sheet["A13"].font = summary_sheet["A13"].font.copy(bold=True, size=11)
        
        df_summary = pd.DataFrame(data["summary"])
        if df_summary.empty:
            df_summary = pd.DataFrame(columns=["Stock", "Timeframe", "Source", "Status"])
            df_summary.loc[0] = ["No stocks validated", "", "", "N/A"]
            
        df_summary.to_excel(writer, sheet_name="Summary", startrow=13, index=False)
        
        # Formatting column widths for Summary
        for col in summary_sheet.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = col[0].column_letter
            summary_sheet.column_dimensions[col_letter].width = max(max_len + 3, 12)

        # 2. Missing Candles Sheet
        df_missing = get_capped_df(
            data["missing"], 
            ["Stock", "Timeframe", "Previous candle", "Missing timestamp", "Next candle"],
            "Missing Candles"
        )
        df_missing.to_excel(writer, sheet_name="Missing Candles", index=False)
        
        # 3. Duplicate Candles Sheet
        df_dups = get_capped_df(
            data["duplicates"],
            ["Stock", "Timeframe", "Duplicate timestamp", "Number of duplicates"],
            "Duplicate Candles"
        )
        df_dups.to_excel(writer, sheet_name="Duplicate Candles", index=False)
        
        # 4. Timestamp Errors Sheet (combined order and grid alignment errors)
        order_records = []
        for o in data["order"]:
            order_records.append({
                "Stock": o["Stock"],
                "Timeframe": o["Timeframe"],
                "Timestamp": o["Timestamp"],
                "Details": f"Reversed sequence. Prev: {o['Previous timestamp']}",
                "Error Type": o["Error Type"]
            })
        for g in data["grid"]:
            order_records.append({
                "Stock": g["Stock"],
                "Timeframe": g["Timeframe"],
                "Timestamp": g["Invalid timestamp"],
                "Details": "Does not align with open-anchored timeframe grid",
                "Error Type": g["Error Type"]
            })
        df_ts_errs = get_capped_df(
            order_records,
            ["Stock", "Timeframe", "Timestamp", "Details", "Error Type"],
            "Timestamp Errors"
        )
        df_ts_errs.to_excel(writer, sheet_name="Timestamp Errors", index=False)
        
        # 5. OHLC Errors Sheet
        df_ohlc = get_capped_df(
            data["ohlc"],
            ["Stock", "Timeframe", "Timestamp", "Open", "High", "Low", "Close", "Error Details"],
            "OHLC Errors"
        )
        df_ohlc.to_excel(writer, sheet_name="OHLC Errors", index=False)
        
        # 6. Volume Errors Sheet
        df_vol = get_capped_df(
            data["volume"],
            ["Stock", "Timeframe", "Timestamp", "Volume", "Error Type"],
            "Volume Errors"
        )
        df_vol.to_excel(writer, sheet_name="Volume Errors", index=False)
        
        # 7. NaN Errors Sheet
        df_nan = get_capped_df(
            data["nans"],
            ["Stock", "Timeframe", "Timestamp", "Column", "Value", "Error Type"],
            "NaN Errors"
        )
        df_nan.to_excel(writer, sheet_name="NaN Errors", index=False)
        
        # 8. DuckDB vs Parquet Sheet
        df_comp = get_capped_df(
            data["comparison"],
            ["Stock", "Timeframe", "Mismatch Type", "Details"],
            "DuckDB vs Parquet Comparison"
        )
        df_comp.to_excel(writer, sheet_name="DuckDB vs Parquet Comparison", index=False)
        
        # 9. Hash Validation Sheet
        df_hash = get_capped_df(
            data["hash"],
            ["Stock", "Timeframe", "Source", "SHA256 Hash"],
            "Hash Validation"
        )
        df_hash.to_excel(writer, sheet_name="Hash Validation", index=False)
        
        # 10. Statistics Sheet
        df_stats = get_capped_df(
            data["statistics"],
            ["Stock", "Timeframe", "Source", "Total Rows", "First Timestamp", "Last Timestamp", "Trading Days", "Missing Candles", "Duplicate Candles", "Invalid Candles", "Largest Gap", "Average Volume"],
            "Statistics"
        )
        df_stats.to_excel(writer, sheet_name="Statistics", index=False)
        
        # Auto-adjust column widths for all sheets
        for sheet_title in writer.sheets:
            if sheet_title == "Summary":
                continue
            sheet = writer.sheets[sheet_title]
            for col in sheet.columns:
                max_len = max(len(str(cell.value or '')) for cell in col)
                col_letter = col[0].column_letter
                sheet.column_dimensions[col_letter].width = max(max_len + 3, 10)
                
    return report_path

def generate_html_dashboard(aggregated: Dict[str, Any], config_obj) -> Path:
    """
    Generates a premium, responsive, interactive dark-mode HTML dashboard report
    complete with KPI metric cards, Chart.js integrations, search filters, and toggle views.
    """
    output_dir = Path(config_obj.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard_path = output_dir / "validation_dashboard.html"
    
    metrics = aggregated["metrics"]
    data = aggregated["data"]
    
    # Calculate distributions for Chart.js
    summary_list = data["summary"]
    status_counts = {"Excellent": 0, "Good": 0, "Needs Repair": 0, "Corrupted": 0}
    for item in summary_list:
        status_counts[item["Status"]] = status_counts.get(item["Status"], 0) + 1
        
    # Get top 8 stocks by rows failed
    sorted_failures = sorted(summary_list, key=lambda x: x["Rows Failed"], reverse=True)
    top_failures = [x for x in sorted_failures if x["Rows Failed"] > 0][:8]
    top_fail_labels = [f"{x['Stock']} ({x['Timeframe']})" for x in top_failures]
    top_fail_counts = [x["Rows Failed"] for x in top_failures]
    
    # Prepare JSON serializable structures for Javascript
    summary_json = json.dumps(summary_list[:2000])  # Cap at 2000 rows in DOM list for browser performance
    status_counts_json = json.dumps(status_counts)
    top_fail_labels_json = json.dumps(top_fail_labels)
    top_fail_counts_json = json.dumps(top_fail_counts)
    
    # Check counts of various categories to show on dashboard summary
    dup_total = len(data["duplicates"])
    missing_total = len(data["missing"])
    ohlc_total = len(data["ohlc"])
    vol_total = len(data["volume"])
    nan_total = len(data["nans"])
    ts_total = len(data["order"]) + len(data["grid"])
    comp_total = len(data["comparison"])
    
    # Build HTML text
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Market Data Integrity Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {{
            --bg-color: #0b0f19;
            --card-bg: rgba(20, 28, 47, 0.7);
            --card-border: rgba(43, 56, 88, 0.4);
            --border-hover: rgba(99, 102, 241, 0.5);
            --text-main: #f1f5f9;
            --text-muted: #94a3b8;
            --accent-gradient: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
            --accent-color: #6366f1;
            
            --excellent: #10b981;
            --good: #3b82f6;
            --needs-repair: #f59e0b;
            --corrupted: #ef4444;
        }}

        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Outfit', sans-serif;
        }}

        body {{
            background-color: var(--bg-color);
            color: var(--text-main);
            min-height: 100vh;
            padding: 2.5rem;
            overflow-x: hidden;
            background-image: 
                radial-gradient(at 10% 20%, rgba(99, 102, 241, 0.08) 0px, transparent 50%),
                radial-gradient(at 90% 80%, rgba(168, 85, 247, 0.08) 0px, transparent 50%);
        }}

        header {{
            margin-bottom: 2.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}

        .title-block h1 {{
            font-size: 2.2rem;
            font-weight: 700;
            background: var(--accent-gradient);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.3rem;
        }}

        .title-block p {{
            color: var(--text-muted);
            font-size: 1.05rem;
        }}

        .timestamp {{
            background: rgba(99, 102, 241, 0.1);
            border: 1px solid var(--accent-color);
            padding: 0.5rem 1rem;
            border-radius: 9999px;
            font-size: 0.9rem;
            color: #c7d2fe;
            font-weight: 500;
        }}

        /* Metrics grid */
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2.5rem;
        }}

        .kpi-card {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 1.5rem;
            backdrop-filter: blur(12px);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            position: relative;
            overflow: hidden;
        }}

        .kpi-card:hover {{
            transform: translateY(-4px);
            border-color: var(--border-hover);
            box-shadow: 0 12px 30px rgba(99, 102, 241, 0.15);
        }}

        .kpi-title {{
            color: var(--text-muted);
            font-size: 0.9rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.6rem;
        }}

        .kpi-value {{
            font-size: 2rem;
            font-weight: 700;
            color: #ffffff;
        }}

        /* Color classes */
        .status-excellent {{ color: var(--excellent) !important; }}
        .status-good {{ color: var(--good) !important; }}
        .status-needs_repair {{ color: var(--needs-repair) !important; }}
        .status-corrupted {{ color: var(--corrupted) !important; }}

        .status-badge {{
            padding: 0.25rem 0.6rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
        }}
        .badge-excellent {{ background: rgba(16, 185, 129, 0.15); color: var(--excellent); }}
        .badge-good {{ background: rgba(59, 130, 246, 0.15); color: var(--good); }}
        .badge-needs_repair {{ background: rgba(245, 222, 11, 0.15); color: var(--needs-repair); }}
        .badge-corrupted {{ background: rgba(239, 68, 68, 0.15); color: var(--corrupted); }}

        /* Charts block */
        .charts-container {{
            display: grid;
            grid-template-columns: 1fr 1.5fr;
            gap: 1.5rem;
            margin-bottom: 2.5rem;
        }}

        .chart-box {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 1.5rem;
            backdrop-filter: blur(12px);
            height: 380px;
            display: flex;
            flex-direction: column;
        }}

        .chart-box h3 {{
            margin-bottom: 1.2rem;
            font-size: 1.1rem;
            font-weight: 600;
            color: #ffffff;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            padding-bottom: 0.5rem;
        }}

        .chart-wrapper {{
            flex-grow: 1;
            position: relative;
            height: calc(100% - 40px);
        }}

        /* Tabs and Tables */
        .data-section {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 1.8rem;
            backdrop-filter: blur(12px);
        }}

        .section-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1.5rem;
        }}

        .section-header h2 {{
            font-size: 1.4rem;
            font-weight: 600;
        }}

        .controls {{
            display: flex;
            gap: 1rem;
            align-items: center;
        }}

        .search-bar {{
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--card-border);
            border-radius: 8px;
            padding: 0.5rem 1rem;
            color: var(--text-main);
            width: 280px;
            font-size: 0.95rem;
            outline: none;
            transition: border-color 0.2s;
        }}

        .search-bar:focus {{
            border-color: var(--accent-color);
        }}

        .table-wrapper {{
            max-height: 480px;
            overflow-y: auto;
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 8px;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
            text-align: left;
        }}

        thead {{
            position: sticky;
            top: 0;
            background: #141c2f;
            z-index: 10;
        }}

        th {{
            padding: 0.8rem 1rem;
            font-weight: 600;
            color: var(--text-muted);
            border-bottom: 2px solid rgba(255, 255, 255, 0.08);
            text-transform: uppercase;
            font-size: 0.75rem;
            letter-spacing: 0.05em;
        }}

        td {{
            padding: 0.85rem 1rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
            color: #e2e8f0;
        }}

        tr:hover td {{
            background: rgba(255, 255, 255, 0.02);
        }}

        /* Custom Scrollbar */
        ::-webkit-scrollbar {{
            width: 6px;
            height: 6px;
        }}
        ::-webkit-scrollbar-track {{
            background: rgba(0, 0, 0, 0.05);
        }}
        ::-webkit-scrollbar-thumb {{
            background: rgba(99, 102, 241, 0.3);
            border-radius: 999px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: rgba(99, 102, 241, 0.5);
        }}

        /* Summary Stats Cards Grid */
        .err-summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 1rem;
            margin-bottom: 2.5rem;
        }}

        .err-stat-card {{
            background: rgba(15, 23, 42, 0.4);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 1rem;
            text-align: center;
        }}

        .err-stat-val {{
            font-size: 1.4rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.2rem;
        }}

        .err-stat-lbl {{
            font-size: 0.75rem;
            color: var(--text-muted);
            text-transform: uppercase;
        }}
    </style>
</head>
<body>

    <header>
        <div class="title-block">
            <h1>Data Integrity Validation Engine</h1>
            <p>OHLCV Historical Market Data Audit Results</p>
        </div>
        <div class="timestamp">
            Scanned At: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </header>

    <!-- KPI Metrics -->
    <div class="metrics-grid">
        <div class="kpi-card">
            <div class="kpi-title">Overall Score</div>
            <div class="kpi-value status-{metrics["Dataset Status"].lower().replace(' ', '_')}">{metrics["Overall Score"]:.2f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Data Status</div>
            <div class="kpi-value status-{metrics["Dataset Status"].lower().replace(' ', '_')}">{metrics["Dataset Status"]}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Total Stocks</div>
            <div class="kpi-value">{metrics["Total Stocks"]}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Rows Checked</div>
            <div class="kpi-value">{metrics["Rows Checked"]:,}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Passed Rows</div>
            <div class="kpi-value status-excellent">{metrics["Rows Passed"]:,}</div>
        </div>
    </div>

    <!-- Error Stats Cards -->
    <div class="err-summary-grid">
        <div class="err-stat-card">
            <div class="err-stat-val { 'status-corrupted' if missing_total > 0 else 'status-excellent' }">{missing_total}</div>
            <div class="err-stat-lbl">Missing</div>
        </div>
        <div class="err-stat-card">
            <div class="err-stat-val { 'status-needs_repair' if dup_total > 0 else 'status-excellent' }">{dup_total}</div>
            <div class="err-stat-lbl">Duplicates</div>
        </div>
        <div class="err-stat-card">
            <div class="err-stat-val { 'status-corrupted' if ohlc_total > 0 else 'status-excellent' }">{ohlc_total}</div>
            <div class="err-stat-lbl">OHLC Errors</div>
        </div>
        <div class="err-stat-card">
            <div class="err-stat-val { 'status-corrupted' if vol_total > 0 else 'status-excellent' }">{vol_total}</div>
            <div class="err-stat-lbl">Volume Errors</div>
        </div>
        <div class="err-stat-card">
            <div class="err-stat-val { 'status-corrupted' if nan_total > 0 else 'status-excellent' }">{nan_total}</div>
            <div class="err-stat-lbl">NaN/Nulls</div>
        </div>
        <div class="err-stat-card">
            <div class="err-stat-val { 'status-needs_repair' if ts_total > 0 else 'status-excellent' }">{ts_total}</div>
            <div class="err-stat-lbl">TS Grid/Order</div>
        </div>
        <div class="err-stat-card">
            <div class="err-stat-val { 'status-corrupted' if comp_total > 0 else 'status-excellent' }">{comp_total}</div>
            <div class="err-stat-lbl">Comparison Mismatch</div>
        </div>
    </div>

    <!-- Charts -->
    <div class="charts-container">
        <div class="chart-box">
            <h3>Overall Stock Classification</h3>
            <div class="chart-wrapper">
                <canvas id="classificationChart"></canvas>
            </div>
        </div>
        <div class="chart-box">
            <h3>Top Failing Stocks (By Error Count)</h3>
            <div class="chart-wrapper">
                <canvas id="failuresChart"></canvas>
            </div>
        </div>
    </div>

    <!-- Table Section -->
    <div class="data-section">
        <div class="section-header">
            <h2>Detailed Stock Summary</h2>
            <div class="controls">
                <input type="text" id="searchInput" class="search-bar" placeholder="Search by Stock or Timeframe..." oninput="filterTable()">
            </div>
        </div>
        
        <div class="table-wrapper">
            <table id="summaryTable">
                <thead>
                    <tr>
                        <th>Stock</th>
                        <th>Timeframe</th>
                        <th>Source</th>
                        <th>Rows Checked</th>
                        <th>Passed</th>
                        <th>Failed</th>
                        <th>Missing</th>
                        <th>Duplicates</th>
                        <th>Gaps</th>
                        <th>Score</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody id="tableBody">
                    <!-- Javascript will populate rows -->
                </tbody>
            </table>
        </div>
        <div style="font-size: 0.8rem; color: var(--text-muted); margin-top: 1rem; text-align: right;">
            *Table displays first 2000 validated datasets for browser rendering efficiency. Refer to the Excel workbook for full logs.
        </div>
    </div>

    <script>
        const tableData = {summary_json};
        
        // Render Table
        function renderTable(dataList) {{
            const tbody = document.getElementById("tableBody");
            tbody.innerHTML = "";
            
            dataList.forEach(row => {{
                const tr = document.createElement("tr");
                const cleanStatus = row.Status.toLowerCase().replace(" ", "_");
                
                tr.innerHTML = `
                    <td><strong>${{row.Stock}}</strong></td>
                    <td>${{row.Timeframe}}</td>
                    <td>${{row.Source}}</td>
                    <td>${{row["Rows Checked"].toLocaleString()}}</td>
                    <td>${{row["Rows Passed"].toLocaleString()}}</td>
                    <td><span class="${{row["Rows Failed"] > 0 ? 'status-corrupted' : ''}}">${{row["Rows Failed"].toLocaleString()}}</span></td>
                    <td>${{row["Missing Candles"]}}</td>
                    <td>${{row["Duplicate Candles"]}}</td>
                    <td>${{row["Gap Count"]}}</td>
                    <td><strong>${{row["Quality Score"]}}</strong></td>
                    <td><span class="status-badge badge-${{cleanStatus}}">${{row.Status}}</span></td>
                `;
                tbody.appendChild(tr);
            }});
        }}
        
        renderTable(tableData);
        
        // Search Filter
        function filterTable() {{
            const query = document.getElementById("searchInput").value.toUpperCase().trim();
            if(!query) {{
                renderTable(tableData);
                return;
            }}
            
            const filtered = tableData.filter(row => 
                row.Stock.toUpperCase().includes(query) || 
                row.Timeframe.toUpperCase().includes(query) || 
                row.Status.toUpperCase().includes(query)
            );
            renderTable(filtered);
        }}
        
        // Setup Chart 1: Classification Pie Chart
        const classData = {status_counts_json};
        new Chart(document.getElementById('classificationChart'), {{
            type: 'doughnut',
            data: {{
                labels: Object.keys(classData),
                datasets: [{{
                    data: Object.values(classData),
                    backgroundColor: ['#10b981', '#3b82f6', '#f59e0b', '#ef4444'],
                    borderColor: 'transparent',
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{
                        position: 'bottom',
                        labels: {{
                            color: '#94a3b8',
                            boxWidth: 12,
                            padding: 15
                        }}
                    }}
                }}
            }}
        }});
        
        // Setup Chart 2: Top Failures Bar Chart
        const failLabels = {top_fail_labels_json};
        const failCounts = {top_fail_counts_json};
        
        if (failCounts.length > 0) {{
            new Chart(document.getElementById('failuresChart'), {{
                type: 'bar',
                data: {{
                    labels: failLabels,
                    datasets: [{{
                        label: 'Rows Failed',
                        data: failCounts,
                        backgroundColor: 'rgba(239, 68, 68, 0.65)',
                        borderColor: '#ef4444',
                        borderWidth: 1,
                        borderRadius: 4
                    }}]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {{
                        y: {{
                            beginAtZero: true,
                            grid: {{ color: 'rgba(255, 255, 255, 0.05)' }},
                            ticks: {{ color: '#94a3b8' }}
                        }},
                        x: {{
                            grid: {{ display: false }},
                            ticks: {{ color: '#94a3b8', maxRotation: 45, minRotation: 45 }}
                        }}
                    }},
                    plugins: {{
                        legend: {{ display: false }}
                    }}
                }}
            }});
        }} else {{
            // Write "Perfect dataset" in chart wrapper if no failures
            const wrapper = document.getElementById('failuresChart').parentNode;
            wrapper.innerHTML = '<div style="display:flex;justify-content:center;align-items:center;height:100%;font-size:1.1rem;color:var(--excellent);font-weight:600;">🎉 100% PERFECT DATA - NO FAILING ROWS DETECTED</div>';
        }}
    </script>
</body>
</html>
""";
    with open(dashboard_path, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    return dashboard_path

@echo off
cd /d "f:\Exit time option\Algotest 0DTElogic and data"
echo ====================================================
echo Starting Institutional Report Generation Suite
echo ====================================================
python -u generate_reports.py
echo ====================================================
echo Done! Reports generated in output/study_opt_run_20260729_114148_final_reports/
echo ====================================================
pause

@echo off
cd /d G:\r2r-system
call conda activate reducer_opt
python -m uvicorn src.app.backend.main:app --host 127.0.0.1 --port 8000 --reload
pause
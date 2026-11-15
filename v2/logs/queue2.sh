cd "/c/Users/User/Desktop/ML for AI CON"
.venv/Scripts/python.exe v2/src/exp.py oof --workers 14 > v2/logs/exp_oof.log 2>&1
.venv/Scripts/python.exe v2/src/gru.py cv --tobs 0.1,0.3,1,3,10,30 --workers 14 > v2/logs/gru_cv.log 2>&1
echo ALLDONE2 >> v2/logs/queue2.out

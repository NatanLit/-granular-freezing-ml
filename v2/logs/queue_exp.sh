cd "/c/Users/User/Desktop/ML for AI CON"
while pgrep -f "exp.py tobs" >/dev/null 2>&1 || ps -ef | grep -v grep | grep -q "exp.py tobs"; do sleep 20; done
for e in budget smalln screen; do .venv/Scripts/python.exe v2/src/exp.py $e --workers 14 > v2/logs/exp_$e.log 2>&1; done
.venv/Scripts/python.exe v2/src/gru.py cv --tobs 0.1,0.3,1,3,10,30 --workers 14 > v2/logs/gru_cv.log 2>&1
echo ALLDONE >> v2/logs/queue_exp.out

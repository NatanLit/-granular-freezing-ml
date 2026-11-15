cd "/c/Users/User/Desktop/ML for AI CON"
until grep -q ALLDONE2 v2/logs/queue2.out 2>/dev/null; do sleep 20; done
.venv/Scripts/python.exe v2/src/theory_feats.py --sets 0:2407 --workers 14 > v2/logs/theory_feats.log 2>&1
echo ALLDONE3 >> v2/logs/queue3.out

cd "/c/Users/User/Desktop/ML for AI CON"
until grep -q "^finished" v2/logs/test2.log; do sleep 30; done
.venv/Scripts/python.exe v2/src/gen_fragments.py --sets 0:2007 --seeds 5 --N 5000,2000 --run-dir v2/data/runs_frag --workers 14 > v2/logs/frag_train.log 2>&1
.venv/Scripts/python.exe v2/src/gen_fragments.py --sets 2007:2407 --seeds 5 --N 5000,2000 --run-dir v2/data/runs_test2_frag --workers 14 > v2/logs/frag_test2.log 2>&1

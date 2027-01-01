#!/bin/bash
# check.sh NAME...: the tests of these films, by their names in the film tables. Set FILM_GROUPS first.
cd /c/Users/Jordach/Desktop/Dev/rawdev/.claude/worktrees/missing-film-stocks
J=/c/Users/Jordach/.claude/jobs/5dbf3b33/tmp; export PYTHONPATH=src PYTHONUTF8=1 FILM_FRAGMENTS="$J/fragments" QT_QPA_PLATFORM=offscreen NUMBA_NUM_THREADS=2
k=""; for n in "$@"; do k="${k:+$k or }$n"; done
"$J/venv/Scripts/python" -m pytest -q -p no:cacheprovider tests/test_colour_stocks.py tests/test_film_stocks.py tests/test_reversal.py tests/test_instant.py tests/test_stock_notes.py -k "$k" 2>&1 | grep -v "^$" | tail -${LINES_OUT:-50}

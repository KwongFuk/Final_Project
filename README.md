Robust Regression under Outliers (CPSC 8420, Topic C3)

robust.py implements Huber IRLS, LAD IRLS, and Huber gradient descent using NumPy.

run.py runs all experiments, baselines, and generates figures and tables.

Setup:

cd code
pip install -r requirements.txt
export OMP_NUM_THREADS=1

Run experiments:

python run.py verify (Table 1)

python run.py e1 (Figure 1)

python run.py e2 (Figure 2 and Table 2)

python run.py e3 (Figures 3–4 and Table 3)

python run.py e4 (Figure 5 and Table 4)

python run.py (all figures and tables)

Results are saved in results/.

Random seeds are fixed in run.py. E1 and E4 use seeds 0–19, Table 1 uses seed 0, E2 uses seed 7, California Housing splits use seeds 0–4, and true coefficients use seed 2026. 


Data source: https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html
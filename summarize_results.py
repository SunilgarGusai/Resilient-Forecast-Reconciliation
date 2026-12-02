from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent/'results'
j=pd.concat([pd.read_csv(R/f'{ds}_three_design_summary.csv') for ds in ('bike','household')],ignore_index=True)
assert len(j)==168
j[(j.erase_fraction==.2)&(j.corrupt_fraction==.2)].pivot(index=['dataset','method'],columns='design',values='mae').to_csv(R/'forecast_severe_estimator_summary.csv')
u=pd.read_csv(R/'paired_uncertainty.csv')
assert len(u)==14
u.to_csv(R/'forecast_paired_uncertainty.csv',index=False)

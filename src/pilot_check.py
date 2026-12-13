"""Post hoc boundary check, deliberately separate from the original pilot selection."""
import numpy as np
from threadpoolctl import threadpool_limits
import pinn

if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'), np.load(pinn.OUT / 'data.npz') as data:
        row = pinn.pilot_one(data, 100000.0)
        pinn.save_csv(pinn.OUT / 'pilot_check.csv', [row])
        print(row)

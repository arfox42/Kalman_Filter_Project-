from __future__ import division  # For correct float division in Python 2

'''
Batch implementation of KF that is suitable for post-processing. 
The algorithm utilizes constant sampling time dt=1 !!!!
'''

import matplotlib.pyplot as plt
import numpy as np

# do not forget to => pip2 install filterpy
from filterpy.kalman import KalmanFilter
import filterpy.stats as fstats

import kf_boiler as kfb


def tracker2d():
    rob_tracker = KalmanFilter ( dim_x=4, dim_z=2 )
    dt = 1.  # fixed time step

    # system dynamics
    rob_tracker.F = np.array ( [[1, dt, 0, 0],
                                [0, 1, 0, 0],
                                [0, 0, 1, dt],
                                [0, 0, 0, 1]] )
    rob_tracker.u = 0.
    rob_tracker.H = np.array ( [[1 / 1, 0, 0, 0],
                                [0, 0, 1 / 1, 0]] )

    # covariances of the process and noise
    rob_tracker.R = np.eye ( 2 ) * R_std ** 2
    q = kfb.Q_discrete_white_noise ( dim=2, dt=dt, var=Q_std ** 2 )
    rob_tracker.Q = kfb.block_diag ( q, q )

    # initial conditions of the state vector and the state estimation error covariance
    rob_tracker.x = np.array ( [[0, 0, 0, 0]] ).T
    rob_tracker.P = np.eye ( 4 ) * 0.25

    return rob_tracker


if __name__ == '__main__':

    n_rows = 3
    n_cols = 3
    i_plot = 0
    rl = [0.05, 0.1, 0.2]
    ql = [0.02, 0.1, 0.5]

    for R_std in rl:
        for Q_std in ql:

            sensor = kfb.PosSensor ( '../Intro2Pioneer/telem.csv', noise_std=R_std )

            zs = np.column_stack ( (sensor.xs, sensor.ys) )

            # Initialize and run KF filter in a batch mode
            robot_tracker = tracker2d ( )
            mu, cov, _, _ = robot_tracker.batch_filter ( zs )

            # Plot the results, use plt.ion()/off() == enable//disable of interactive mode if debugging
            #  plt.ion ( )
            i_plot = i_plot + 1
            plt.subplot(n_rows, n_cols, i_plot)
            kfb.plot_filter ( mu[:, 0], mu[:, 2], c='r' )
            kfb.plot_measurements ( zs[:, 0], zs[:, 1] )

            for idx, x, P in zip ( range ( sensor.dim ), mu, cov ):
                # state [x, y] est. error covariance
                cov = np.array ( [[P[0, 0], P[2, 0]],
                                  [P[0, 2], P[2, 2]]] )
                mean = (x[0, 0], x[2, 0])

                # display every 10th uncertainty ellipse
                if not idx % 10:
                    title_string = "R_std {}, Q_std {}".format(R_std, Q_std)
                    fstats.plot_covariance ( mean, cov=cov, std=3, fc='g', ec='b', alpha=0.1,
                                             title=title_string )

            plt.legend ( loc=2 )
            plt.xlabel ( "X, m" )
            plt.ylabel ( "Y, m" )
            print("i_plot", i_plot, title_string)

    plt.tight_layout()
    plt.show ( )
    plt.savefig ( "batch_KF.png", dpi=150 )

pass

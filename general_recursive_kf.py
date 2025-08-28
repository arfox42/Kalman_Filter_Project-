from __future__ import division  # For correct float division in Python 2

'''
Recursive implementation of KF that mimics continuous prediction-correction
mechanism as new measurements come over time. The algorithm utilizes actual
sampling time.
'''

import matplotlib.pyplot as plt
import numpy as np

# do not forget to => pip2 install filterpy
from filterpy.kalman import KalmanFilter
import filterpy.stats as fstats

import kf_boiler as kfb


def update_F(dt=1):
    """
    Updates the state transition matrix
    """
    return np.array ( [[1, dt, 0, 0],
                       [0, 1, 0, 0],
                       [0, 0, 1, dt],
                       [0, 0, 0, 1]] )


def tracker2d():
    # initilize standard components of KF
    rob_tracker = KalmanFilter ( dim_x=4, dim_z=2 )
    # in reality dt might be variable
    dt = 1.0  # default time step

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

    #  KF setup
    R_std = 0.35
    Q_std = 0.04
    sensor = kfb.PosSensor ( '../Intro2Pioneer/telem.csv', noise_std=R_std )

    zs = np.column_stack ( (sensor.xs, sensor.ys) )

    # Initialize and run KF filter in a batch mode
    robot_tracker = tracker2d ( )

    # first entries to logged mean and covariance,
    # the covariance is limited to position and velocity
    mu = robot_tracker.x
    cov = robot_tracker.P[0:3, 0:3].flatten ( )

    # the recursive loop that incrementally feeds KF with a measurement every dt
    for sample, dt in zip ( zs, sensor.dt ):
        #  Prediction step
        if dt != 1:
            robot_tracker.F = update_F ( dt )
        robot_tracker.predict ( )
        #  Correction step
        robot_tracker.update ( sample )
        #  Log the states, KF gain, and state err estimation covariance
        mu = np.append ( mu, robot_tracker.x, axis=1 )
        cov_flat = robot_tracker.P[0:3, 0:3].flatten ( ).T
        cov = np.vstack ( (cov, cov_flat) )

    # reshape the list of arrays into a single np.array
    mu = mu.T

    # Plot the results, use plt.ion()/off() == enable//disable of interactive mode if debugging
    plt.ion ( )
    kfb.plot_filter ( mu[:, 0], mu[:, 2], c='r' )
    kfb.plot_measurements ( zs[:, 0], zs[:, 1] )

    for idx, x, P in zip ( range ( sensor.dim ), mu, cov ):
        # state [x, y] est. error covariance
        covr = np.array ( [[P[0], P[2]],
                           [P[6], P[8]]] )
        mean = (x[0], x[2])

        # display every 10th uncertainty ellipse
        if not idx % 10:
            fstats.plot_covariance ( mean, cov=covr, std=3, fc='g', ec='b', alpha=0.1,
                                     title='KF performance' )

    plt.legend ( loc=2 )
    plt.xlabel ( "X, m" )
    plt.ylabel ( "Y, m" )
    plt.show ( )
    plt.savefig ( "recursive_KF.png", dpi=150 )

pass

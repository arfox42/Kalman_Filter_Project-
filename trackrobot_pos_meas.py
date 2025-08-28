"""
An example of a KF that tracks robot's [x, xdot, y, ydot] state vector for a given position measurements only.
This is an illustrative/teaching example that has some intended inconsistencies.
"""

from numpy.random import randn
from numpy.linalg import norm
import matplotlib.pyplot as plt
import numpy as np

import kf_boiler as kfb

from filterpy.kalman import KalmanFilter
from scipy.linalg import block_diag
from filterpy.common import Q_discrete_white_noise
from filterpy.stats import plot_covariance



class Sensor ( object ):
    """ Implements a model of positional measurements"""

    def __init__(self, pos=(0, 0), vel=(0, 0), noise_std=1.):

        ''' Instantiate sensor object '''

        self.vel = vel
        self.noise_std = noise_std
        self.pos = [pos[0], pos[1]]

    def read(self):
        """ additive model of the positional sensor.
        Adds Gaussian noise to the "true" state """

        '''Do you see anything "missing" here? What would be a better approach?'''
        self.pos[0] += self.vel[0]
        self.pos[1] += self.vel[1]

        return [self.pos[0] + randn ( ) * self.noise_std,
                self.pos[1] + randn ( ) * self.noise_std]


if __name__ == '__main__':

    # Covariances to play with
    R_std = 0.35
    Q_std = 0.04

    #  state transition matrix for state vector x=[x, x', y, y']
    tracker = KalmanFilter ( dim_x=4, dim_z=2 )
    dt = 1.  # time step 1 second

    tracker.F = np.array ( [[1, dt, 0, 0],
                            [0, 1, 0, 0],
                            [0, 0, 1, dt],
                            [0, 0, 0, 1]] )

    #  process noise matrix
    q = Q_discrete_white_noise ( dim=2, dt=dt, var=Q_std ** 2 )
    tracker.Q = block_diag ( q, q )
    print('Covariance of the process model')
    print(tracker.Q)

    # measurement matrix, includes conversion from ft to meters (0.3048)
    tracker.H = np.array ( [[1 / 0.3048, 0, 0, 0],
                            [0, 0, 1 / 0.3048, 0]] )
    print('Measurements matrix')
    print(tracker.H)

    # measurement noise matrix of two [x, y] independent N(0, R_std) => off-diagonals are zero
    # tracker.R = np.array ( [[R_std ** 2, 0],
    #                         [0, R_std ** 2]] )
    # use to visualize the effect of uncorrelated covariances
    tracker.R = np.array ( [[0.0004, 0],
                           [0, 0.0004]] )

    print('Covariance of the measurement noise')
    print(tracker.R)

    # initial conditions
    print('Guess of the initial state vector')
    tracker.x = np.array ( [[0, 0, 0, 0]] ).T
    print(tracker.x)
    print('Covariance of the state estimation error at initial state')
    tracker.P = np.eye ( 4 ) * 500.
    print(tracker.P)

    # simulate robot movement and implement the filter
    N = 50

    # Instantiate the PosSensor class
    sensor = Sensor ( (0, 0), (2, .2), noise_std=R_std )
    ps = np.array ( [sensor.read ( ) for _ in range ( N )] )

    fig1 = plt.figure ( facecolor='white' )
    kfb.plot_measurements(ps[:, 0], ps[:, 1], clip_on = False)
    plt.grid()

    zs = np.array ( [sensor.read ( ) for _ in range ( N )] )

    ''' Run the filter in batch mode.
    # It is worth Stepping-Into to see the details including the Saver method.
    TODO: Students=> utilize Saver class to log the internal dynamics of KF at each epoch'''
    mu, cov, _, _ = tracker.batch_filter ( zs )

    plt.ion ( )
    # plot results
    zs *= .3048  # convert to meters
    fig2 = plt.figure ( facecolor='white' )
    plt.plot ( mu[:, 0], mu[:, 2], 'b', label='filter', clip_on = False )
    plt.plot ( zs[:, 0], zs[:, 1], 'r.', label='measurements', clip_on = False )

    # plot covariance ellipses in a loop
    for x, P in zip ( mu, cov ):
        # covariance of x and y
        cov = np.array ( [[P[0, 0], P[2, 0]],
                          [P[0, 2], P[2, 2]]] )
        mean = (x[0, 0], x[2, 0])
        plot_covariance ( mean, cov=cov, fc='g', std=3, alpha=0.25, axis_equal=True )

    # annotate
    plt.legend ( loc=2 )
    # adjust limits to "fit" all items preferably not-skewed
    plt.xlim ( np.min ( mu[:, 0] - 2 ), np.max ( mu[:, 0] + 2 ) )
    plt.ylim ( np.min ( mu[:, 2] - 2 ), np.max ( mu[:, 2] + 2 ) )
    plt.grid ( )
    plt.tight_layout ( )
    plt.savefig ( "trackrobot_trj.png", dpi=150 )
    # plt.show()

    fig3,ax = plt.subplots(2)
    # do not forget to match the measurements
    pos_residual = np.sqrt((zs[:, 0] - mu[:, 0, 0])**2 +
                           (zs[:, 1] - mu[:, 2, 0])**2 )
    vel_estimate = np.sqrt(mu[:, 1, 0] **2 + mu[:, 3, 0] **2 )
    ax[0].plot ( np.arange(N)*dt , pos_residual, label = 'pos_error' )
    ax[0].grid(True)
    ax[0].legend()
    ax[1].plot ( np.arange(N)*dt , vel_estimate, label = 'velocity_est' )
    ax[1].grid(True)
    ax[1].legend()
    plt.tight_layout ( )
    plt.savefig ( "trackrobot_states.png", dpi=150 )

    pass

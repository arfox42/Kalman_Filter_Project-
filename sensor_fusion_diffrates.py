'''
Sensor fusion: Different Data Rates
Assume that the position sensor produces an update at 3 Hz,
and the wheel updates at 7 Hz. Further, assume that the timing is not precise,
there is a bit of jitter such that a measurement can occur a bit before
or after the predicted time. Let further complicate the situation by having
the wheel provide velocity estimates rather than position estimates.

We can do this by waiting for a data packet from either sensor.
When we get it, we determine the amount of time that has passed since the last update.
We then need to modify the affected matrices. Both F and Q contain a time term
dt, so we will need to adjust these on every innovation.
'''

import numpy as np
from numpy import array, asarray
import numpy.random as random
from numpy.random import randn

from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise

import kf_boiler as kfb

import matplotlib.pyplot as plt


def gen_sensor_data(t, ps_std, wheel_std):
    ''' generate simulated sensor data'''

    pos_data, vel_data = [], []
    dt = 0.
    for i in range ( t * 3 ):
        dt += 1 / 3.
        t_i = dt + randn ( ) * .01  # time jitter
        pos_data.append ( [t_i, t_i + randn ( ) * ps_std] )

    dt = 0.
    for i in range ( t * 7 ):
        dt += 1 / 7.
        t_i = dt + randn ( ) * .006  # time jitter
        vel_data.append ( [t_i, 1. + randn ( ) * wheel_std] )
    return pos_data, vel_data


def plot_fusion(xs, ts, zs_ps, zs_wheel):
    ''' plot the KF results'''

    xs = np.array ( xs )
    plt.subplot ( 211 )
    plt.plot ( zs_ps[:, 0], zs_ps[:, 1], ls='--', label='Pos Sensor' )
    kfb.plot_filter ( xs=ts, ys=xs[:, 0], c='r', label='Kalman filter' )
    plt.xlabel ( 'time, sec' )
    plt.ylabel ( 'P, m' )
    plt.xlim ( [0, ts[-1]] )
    plt.grid ( )
    plt.legend ( )

    plt.subplot ( 212 )
    kfb.plot_measurements ( zs_wheel[:, 0], zs_wheel[:, 1], label='Wheel' )
    kfb.plot_filter ( xs=ts, ys=xs[:, 1], c='r', label='Kalman filter' )
    plt.xlabel ( 'time, sec' )
    plt.ylabel ( 'V, m/s' )
    plt.xlim ( [0, ts[-1]] )
    plt.grid ( )
    plt.legend ( )

    plt.savefig ( "fuse_dualmeas_asynch.png", dpi=150 )


def fusion_test(pos_data, vel_data, wheel_std, ps_std):
    ''' define the KF filter and run it recursively'''
    kf = KalmanFilter ( dim_x=2, dim_z=1 )
    kf.F = array ( [[1., 1.], [0., 1.]] )   # look at the element (0,1) that is typically dt
    kf.H = array ( [[1., 0.], [0., 1.]] )  # position and velocity
    kf.x = array ( [[0.], [1.]] )
    kf.P *= 100

    xs, ts = [], []

    # copy data for plotting
    zs_wheel = np.array ( vel_data )
    zs_ps = np.array ( pos_data )

    last_t = 0
    # loop through the available samples
    # while identifying their source and adjusting the H and R matrices
    while len ( pos_data ) > 0 and len ( vel_data ) > 0:
        if pos_data[0][0] < vel_data[0][0]:
            t, z = pos_data.pop ( 0 )
            dt = t - last_t
            last_t = t

            kf.H = np.array ( [[1., 0.]] )
            kf.R[0, 0] = ps_std ** 2
        else:
            t, z = vel_data.pop ( 0 )
            dt = t - last_t
            last_t = t

            kf.H = np.array ( [[0., 1.]] )
            kf.R[0, 0] = wheel_std ** 2

        kf.F[0, 1] = dt # match/synchronize to the actual dt
        kf.Q = Q_discrete_white_noise ( 2, dt=dt, var=.02 )
        kf.predict ( )
        kf.update ( np.array ( [z] ) )

        xs.append ( kf.x.T[0] )
        ts.append ( t )

    plot_fusion ( xs, ts, zs_ps, zs_wheel )


if __name__ == '__main__':
    random.seed ( 1123 )
    pos_data, vel_data = gen_sensor_data ( 50, 1.5, 0.1 )  # t, ps_std, wheel_std
    fusion_test ( pos_data, vel_data, 1.5, 0.1 )

    pass

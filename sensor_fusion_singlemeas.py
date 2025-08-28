'''

Suppose we have a train on a railway. It has a sensor attached to the wheels
counting revolutions, which can be converted to a distance along the track.

'''

import numpy as np
from numpy import array
import numpy.random as random
from numpy.random import randn

from filterpy.kalman import KalmanFilter

import kf_boiler as kfb

import matplotlib.pyplot as plt

if __name__ == '__main__':
    dt = 0.1
    wheel_sigma = 1.5
    kf = KalmanFilter ( dim_x=2, dim_z=1 )
    kf.F = array ( [[1., dt], [0., 1.]] )
    kf.H = array ( [[1., 0.]] )
    kf.x = array ( [[0.], [1.]] )
    kf.Q *= 0.01
    kf.P *= 100
    kf.R[0, 0] = wheel_sigma ** 2

    random.seed ( 1123 )
    nom = range ( 1, 100 )
    zs = np.array ( [i + randn ( ) * wheel_sigma for i in nom] )
    xs, _, _, _ = kf.batch_filter ( zs )
    ts = np.arange ( 0.1, 10, .1 )

    res = nom - xs[:, 0, 0]
    print('std = ', np.std ( res ))

    plt.figure ( facecolor='white' )
    kfb.plot_filter ( ts, xs[:, 0], c='r', label='Kalman filter' )
    kfb.plot_measurements ( ts, zs, label='Wheel' )
    plt.xlabel ( 'time (sec)' )
    plt.ylabel ( 'meters' )
    plt.legend ( loc=4 )
    plt.grid ( )
    plt.show ( )

    pass

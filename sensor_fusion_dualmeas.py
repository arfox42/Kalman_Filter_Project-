'''
Consider a situation where we have two sensors measuring the system state.
How shall we incorporate that into our Kalman filter?

Suppose we have a train on a railway. It has a sensor attached to the wheels
counting revolutions, which can be converted to a distance along the track.
Then, suppose we have a GPS-like 'position sensor' mounted to the train which
reports position. Thus, we have two measurements, both reporting position
along the track.

Suppose further that the accuracy of the wheel sensor is 1m,
and the accuracy of the position sensor is 10m.

'''

import numpy as np
from numpy import array, asarray
import numpy.random as random
from numpy.random import randn

from filterpy.kalman import KalmanFilter

import kf_boiler as kfb
from filterpy.common import Saver

import matplotlib.pyplot as plt


def fusion_test(wheel_sigma, ps_sigma, do_plot=True):
    ''' defines a KF and runs it using simulated measurements'''

    dt = 0.1
    kf = KalmanFilter ( dim_x=2, dim_z=2 )

    kf.F = array ( [[1., dt], [0., 1.]] )
    kf.H = array ( [[1., 0.], [1., 0.]] )
    kf.x = array ( [[0.], [1.]] )
    kf.Q *= array ( [[(dt ** 3) / 3, (dt ** 2) / 2],
                     [(dt ** 2) / 2, dt]] ) * 0.02
    kf.P *= 100
    kf.R[0, 0] = wheel_sigma ** 2
    kf.R[1, 1] = ps_sigma ** 2

    # this is a good example of logging of all internal data of KF
    s = Saver ( kf )

    random.seed ( 1123 )
    for i in range ( 1, 100 ):
        m0 = i + randn ( ) * wheel_sigma
        m1 = i + randn ( ) * ps_sigma
        kf.predict ( )
        kf.update ( array ( [[m0], [m1]] ) )
        s.save ( )

    s.to_array ( )
    print('fusion std =', np.std ( s.y[:, 0] ))

    if do_plot:
        ts = np.arange ( 0.1, 10, .1 )
        plt.figure ( facecolor='white' )
        kfb.plot_measurements ( ts, s.z[:, 0], label='Wheel' )
        plt.plot ( ts, s.z[:, 1], ls='--', label='Pos Sensor' )
        kfb.plot_filter ( ts, s.x[:, 0], c='r', label='Kalman filter' )
        plt.legend ( loc=4 )
        plt.ylim ( 0, 100 )
        plt.xlabel ( 'time (sec)' )
        plt.ylabel ( 'meters' )
        plt.grid ( )
        # plt.show ( )

        plt.savefig ( "fuse_dualmeas_synch.png", dpi=150 )


if __name__ == '__main__':
    # both sensors: wheel_sigma, ps_sigma
    fusion_test ( 1.5, 2.0, do_plot=True )

    # An example of how to reject a measurement of a faulty sensor => inflate its covariance to inf
    fusion_test ( 1.5, 1.e32, do_plot=True )
    pass

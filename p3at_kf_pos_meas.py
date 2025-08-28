from __future__ import division

"""
Created by Vlad on 6/13/2018
using PyCharm

Pioneer3at with integrated Kalman Filter:
    - Instantiate Kalman filter assuming constant acceleration
    - Measurements include only positional states
    - Connect to the robot, move and turn in "open-loop" mode
    - Run KF algorithm at each heart beat == epoch, log data
    - Plot the trajectories and the covariance ellipses
    - Save the logged data
"""

from AriaPy import *
import sys
import os
import time
import matplotlib.pyplot as plt
import numpy as np
from filterpy.kalman import KalmanFilter
import filterpy.stats as fstats
import random as rng
import kf_boiler as kfb  # Assuming kf_boiler contains Q_discrete_white_noise function

''' Get the wall time'''
usec_time = lambda: int(round(time.time() * 1000))


def update_F(dt=1):
    """
    Updates the state transition matrix as dt changes
    """
    return np.array([[1, dt, 0, 0],
                     [0, 1, 0, 0],
                     [0, 0, 1, dt],
                     [0, 0, 0, 1]])


def update_Q(dim=4, dt=0.1, qvar=0.1):
    """
    Updates the covariance of the process noise as dt changes
    """
    q = kfb.Q_discrete_white_noise(dim/2, dt, qvar)
    return kfb.block_diag(q, q)


def tracker2d(xdim=4, zdim=2):
    """
    Initializes a 2D Kalman Filter tracker.

    :param xdim: State vector dimension
    :param zdim: Measurement vector dimension
    :return: KalmanFilter object
    """

    rob_tracker = KalmanFilter(dim_x=xdim, dim_z=zdim)
    dt = 0.1  # Default time step, at this point, it is just a placeholder

    rob_tracker.F = update_F(dt)
    rob_tracker.u = 0.
    rob_tracker.H = np.array([[1 / 1, 0, 0, 0],
                              [0, 0, 1 / 1, 0]])

    rob_tracker.R = np.eye(2) * R_std**2  # R_std should be defined somewhere
    q = kfb.Q_discrete_white_noise(dim=np.rint(xdim/2), dt=dt, var=Q_std**2)  # Q_std should be defined somewhere
    rob_tracker.Q = kfb.block_diag(q, q)

    rob_tracker.x = np.array([[0, 0, 0, 0]]).T
    rob_tracker.P = np.eye(xdim) * 0.25

    return rob_tracker


def estimate_robot_state():
    """
    Run the Kalman Filter algorithm to estimate the state of the robot.
    """
    robot.lock()

    time_instance = usec_time()
    dt = (time_instance - robot_tracker.tk) / 1e3
    robot_tracker.tk = time_instance

    ''' Demonstrate the actual pace of time'''
    print(dt, time_instance, robot.getCycleTime(), robot.getOdometerTime())

    ''' Simulate the measurements noise'''
    noise_xy = np.array([rng.gauss(0, 0.15), rng.gauss(0, 0.15)]).T

    ''' Update F & Q matrices'''
    robot_tracker.F = update_F(dt)
    robot_tracker.Q = update_Q(xdim, dt, Q_std**2)

    ''' Prediction step'''
    robot_tracker.predict()

    ''' Get measurement and do the update'''
    measurement = np.array([robot.getX(), robot.getY()]).T / 1e3 + noise_xy
    robot_tracker.update(measurement)

    ''' Append data to the logged arrays, in the next HW redo it by using filterpy.Saver() class'''
    robot_tracker.true = np.append(robot_tracker.true,
                                   np.array([robot.getX(),
                                             robot.getY(),
                                             robot.getVel()]) / 1e3)
    robot_tracker.mu = np.append(robot_tracker.mu, robot_tracker.x, axis=1)
    robot_tracker.meas = np.append(robot_tracker.meas, measurement)
    cov_flat = robot_tracker.P.flatten().T
    robot_tracker.cov = np.vstack((robot_tracker.cov, cov_flat))
    gain_flat = robot_tracker.K.flatten().T
    robot_tracker.gain = np.vstack((robot_tracker.gain, gain_flat))
    robot_tracker.dt = np.vstack((robot_tracker.dt, time_instance))

    robot.unlock()


def print_robot_pos():
    """
    Print the state of the robot.
    """
    print robot.getPose()


if __name__ == '__main__':
    ''' Main thread that implements the 2D KF onboard of Pioneer robot run in Open-Loop'''

    # KF setup
    R_std = 0.015
    Q_std = 0.1
    xdim = 4
    zdim = 2

    ''' Set printout properties for Numpy numbers'''
    np.set_printoptions(precision=3)
    np.set_printoptions(suppress=True)

    ''' Instantiate the KF object and set its key properties'''
    robot_tracker = tracker2d(xdim, zdim)
    robot_tracker.tk = usec_time()

    ''' Initialize memory placeholders for data logging, in the next HW redo it by using filterpy.Saver() class  '''
    robot_tracker.true = np.array([0, 0, 0]).T
    robot_tracker.mu = robot_tracker.x
    robot_tracker.meas = robot_tracker.x
    robot_tracker.cov = robot_tracker.P.flatten()
    robot_tracker.gain = robot_tracker.K.flatten()
    robot_tracker.dt = np.array([usec_time()])

    ''' Connect to the robot'''
    chooseWiBox()
    robot = ArRobot()
    parser = ArArgumentParser(sys.argv)
    conn = ArRobotConnector(parser, robot)

    parser.loadDefaultArguments()

    if not Aria_parseArgs():
        print "Failed to connect. Exiting"
        Aria_logOptions()
        Aria_exit(1)

    if not conn.connectRobot():
        print "Could not connect to robot. The settings are unknown. Exiting"
        Aria_exit(1)

    robot.runAsync(True)

    ''' Set cycle time of the internal processing loop of the robot, it is not guaranteed though'''
    robot.setCycleTime(200)

    ''' Add KF epoch implementation to a thread'''
    robot.addSensorInterpTask(estimate_robot_state, "kalman")

    ''' Choice of the OL control'''
    STRAIGHT_LINE = False

    robot.lock()

    if STRAIGHT_LINE:
        print "Sending command to move forward..."
        robot.setTransAccel(500)
        robot.setTransVelMax(9999)
        robot.enableMotors()
        robot.setVel(2000)
        robot.unlock()
        ArUtil.sleep(20000)
        robot.setVel(100)
        robot.unlock()
        ArUtil.sleep(10000)
    else:
        print "Sending command to move in a circle"
        robot.setTransAccel(100)
        robot.setTransVelMax(9999)
        robot.enableMotors()
        robot.setVel(10000)
        robot.setRotVel(20)
        robot.unlock()
        ArUtil_sleep(30000)
        robot.setVel(1000)
        robot.unlock()
        ArUtil.sleep(30000)

    robot.lock()

    ''' Reshape the logged data for saving and further processing, in the next HW redo it by using filterpy.Saver() class   '''
    state_true = robot_tracker.true.reshape(int(robot_tracker.true.size / 3), 3)
    state_est = robot_tracker.mu.T
    z_measured = robot_tracker.meas.reshape(int(robot_tracker.meas.size / robot_tracker.dim_z),
                                            robot_tracker.dim_z)
    min_dimension = np.min([state_est.shape[0], z_measured.shape[0],
                            robot_tracker.cov.shape[0], robot_tracker.dt.shape[0]])

    log_data = np.concatenate((state_est[0:min_dimension, :],
                               z_measured[0:min_dimension, :],
                               robot_tracker.cov[0:min_dimension, :],
                               robot_tracker.dt[0:min_dimension].reshape(min_dimension, 1),
                               state_true[0:min_dimension, :],
                               robot_tracker.gain[0:min_dimension, :]), axis=1)

    ''' Save the data in a CSV format'''
    with open('p3at_kf_pos_meas.csv', 'w') as out:
        np.savetxt('p3at_kf_pos_meas.csv', log_data, delimiter=',')

    ''' Plot the true, estimated and measured states of the trajectory, save the result as a PNG file'''
    plt.ioff()
    fig = plt.figure(facecolor='white')
    plt.plot(state_est[:, 0], state_est[:, 2], 'r', label='estimate')
    plt.scatter(z_measured[::2, 0], z_measured[::2, 1],
                color='k', marker='.', linewidths=0.25, label='measured')
    plt.plot(state_true[:, 0], state_true[:, 1], 'b', label='true')
    plt.legend()

    for idx, x, P in zip(range(robot_tracker.dt.size), state_est, robot_tracker.cov):
        cov = np.array([[P[0], P[2]],
                        [P[8], P[10]]])
        mean = (x[0], x[2])

        if not idx % 4:
            fstats.plot_covariance(mean, cov=cov, std=3, fc='g', ec='b', alpha=0.25,
                                   title='KF performance')

    plt.legend(loc=2)
    plt.xlabel("X, m")
    plt.ylabel("Y, m")
    plt.savefig("p3at_kf_pos_meas.png", dpi=150)

    ''' Clear the thread and exit the code'''
    robot.unlock()
    robot.removeTask("kalman")

    try:
        print "Exiting ARIA..."
        Aria_exit(0)
    except:
        pass
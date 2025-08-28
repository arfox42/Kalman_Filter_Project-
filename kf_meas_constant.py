from collections import namedtuple
import numpy as np
from numpy.random import randn
import matplotlib.pyplot as plt

'''use named tuple to enable more intuitive access to the gaussian process definition, 
https://www.geeksforgeeks.org/namedtuple-in-python/# '''
gaussian = namedtuple('Gaussian', ['mean', 'var'])
gaussian.__repr__ = lambda s: 'N(mean={:.3f}, var={:.3f})'.format(s[0], s[1])


#  measurement model
def volt(voltage, std):
    return voltage + (randn() * std)


def update(prior, measurement):
    x, P = prior  # mean and variance of prior
    z, R = measurement  # mean and variance of measurement

    y = z - x  # residual
    K = P / (P + R)  # Kalman gain

    x = x + K * y  # posterior
    P = (1 - K) * P  # posterior variance
    return gaussian(x, P)


def predict(posterior, movement):
    x, P = posterior  # mean and variance of posterior
    dx, Q = movement  # mean and variance of movement
    x = x + dx
    P = P + Q
    return gaussian(x, P)


if __name__ == '__main__':

    # std of voltage => R
    voltage_std = 0.5  # 1.0
    # true value that we attempt to estimate, but it is never known
    actual_voltage = 16.3
    #  process variance => P - my level of certainty in the model
    process_var = 0.05 ** 2

    # define X=N(math.expect, variance)
    x = gaussian(75., 1.)  # initial state with very poor guess and big variance
    process_model = gaussian(0., process_var)

    # number of measurements
    N = 200
    # use list comprehension instead of bulky loops
    zs = [volt(actual_voltage, voltage_std) for i in range(N)]
    # empty lists to hold future data
    ps = []
    estimates = []

    for z in zs:
        prior = predict(x, process_model)
        x = update(prior, gaussian(z, voltage_std ** 2))

        # save for latter plotting
        estimates.append(x.mean)
        ps.append(x.var)

    # plt.ion()/off() plt.show()
    # plot the filter output and the variance
    fig = plt.figure(figsize=(10, 4), facecolor='white')
    plt.plot(np.arange(len(zs)), zs, 'ro', label='z')
    plt.plot(np.arange(len(zs)), estimates, color='blue', label='estimate')
    plt.xlabel("time")
    plt.ylabel("Voltage")
    plt.legend()
    plt.grid('on')
    plt.tight_layout()
    plt.savefig('states_vs_measurements.png', facecolor='white', edgecolor='black', transparent=True)

    # plot the estimation error variance
    fig = plt.figure(figsize=(10, 4), facecolor='white')
    plt.plot(np.arange(len(zs)), ps, color='blue', label='Variance')
    plt.xlabel("time")
    plt.ylabel("Variance")
    plt.legend()
    plt.grid('on')
    plt.tight_layout()
    plt.savefig('convergence_of_variance.png', facecolor='white', edgecolor='black', transparent=True)

    # plt.show()
    print('Variance converges to {:.3f}'.format(np.mean(ps[-20:])))
    pass

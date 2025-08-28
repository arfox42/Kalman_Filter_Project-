from __future__ import division  # For correct float division in Python 2

'''
Post-processing of logged data obtained by 'p3at_Kfilter.py'
'''

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats

import filterpy.stats as fstats

import kf_boiler as kfb

def load_data(file_path):
    try:
        # Read log file
        data = np.loadtxt(file_path, comments=';', delimiter=',')
        return data
    except Exception as exc:
        print(exc)
        raise exc

def reshape_data(data, xdim, zdim, start_idx=2):
    # Adjust the starting index of plotting
    state_est = data[start_idx:, 0:xdim]
    z_measured = data[start_idx:, xdim:(xdim+zdim)]
    p_cov = data[start_idx:, (xdim+zdim):(xdim+zdim+xdim**2)]
    time = (data[start_idx:, (xdim+zdim+xdim**2)] - data[0, (xdim+zdim+xdim**2)])/1e3
    state_true = data[start_idx:, (xdim+zdim+xdim**2+1):(xdim+zdim+xdim**2+4)]  # Adds ground_speed
    kf_gain = data[start_idx:, (xdim+zdim+xdim**2+4):(xdim+zdim+xdim**2+4+xdim*zdim)]

    return state_est, z_measured, p_cov, time, state_true, kf_gain

def plot_trajectory(state_est, state_true, z_measured, p_cov):
    # Plot the results
    plt.ion()

    kfb.plot_filter(state_est[:, 0], state_est[:, 2], c='r', label='$KF_{estimate}$')
    kfb.plot_filter(state_true[:, 0], state_true[:, 1], c='g', label='$x_{true}$')
    kfb.plot_measurements(z_measured[::2, 0], z_measured[::2, 1], label='$Z_s$')

    for idx, x, P in zip(range(data.shape[0]), state_est, p_cov):
        # State [x, y] est. error covariance
        cov = np.array([[P[0], P[2]],
                        [P[8], P[10]]])
        mean = (x[0], x[2])

        # Display every 10th uncertainty ellipse
        if not idx % 10:
            fstats.plot_covariance(mean, cov=cov, std=3, fc='g', ec='b', alpha=0.1, title='KF performance')

    plt.legend(loc=2)
    plt.xlabel("X, m")
    plt.ylabel("Y, m")
    plt.savefig("p3at_postproc_trj.png", dpi=150)

def plot_metrics(time, z_measured, state_true, state_est, p_cov, kf_gain):
    try:
        fig, axs = plt.subplots(4, 1, sharex=True)

        # Positional errors
        axs[0].plot(time, np.sqrt((z_measured[:, 0] - state_true[:, 0])**2 +
                                  (z_measured[:, 1] - state_true[:, 1])**2), label='$z_s - x_{true}$')

        x_err = state_est[:, 0] - state_true[:, 0]
        y_err = state_est[:, 2] - state_true[:, 1]

        axs[0].plot(time, np.sqrt(x_err**2 + y_err**2), label='$\hat{x} - x_{true}$')

        x_res = z_measured[:, 0] - state_est[:, 0]
        y_res = z_measured[:, 1] - state_est[:, 2]

        axs[0].plot(time, np.sqrt(x_res**2 + y_res**2), label='$z_s - \hat{x}$')
        axs[0].grid(True)
        axs[0].set_ylabel('errors, m')
        axs[0].legend()

        # Velocity estimate and its error
        axs[1].plot(time, np.sqrt(state_est[:, 1]**2 + state_est[:, 3]**2), label='$\hat{V}$')
        axs[1].plot(time, state_true[:, 2], label='$V_{true}$')
        axs[1].grid(True)
        axs[1].set_ylabel('speed, m/s')
        axs[1].legend()

        # Trace of covariance
        axs[2].plot(time, np.trace(p_cov.reshape(p_cov.shape[0], xdim, xdim), axis1=1, axis2=2), label='Tr(P)')
        axs[2].grid(True)
        axs[2].set_ylabel('P')
        axs[2].legend()

        # Kalman gain components
        axs[3].plot(time, kf_gain, label='KF_{gains}')
        axs[3].grid(True)
        axs[3].set_xlabel('time, sec')
        axs[3].set_ylabel('KF gain')

        plt.tight_layout()
        plt.savefig("p3at_postproc_foms.png", dpi=150)

        # Plot x/y errors distributions
        plot_errors_distributions(x_err, y_err, x_res, y_res)

    except Exception as e:
        print("Error plotting metrics: {e}"%e)

def plot_errors_distributions(x_err, y_err, x_res, y_res):
    fig = plt.figure(facecolor='white')

    # Errors in x and y and their fitted PDFs
    mean_x, var_x = scipy.stats.distributions.norm.fit(x_err)
    mean_y, var_y = scipy.stats.distributions.norm.fit(y_err)
    mean_x_res, var_x_res = scipy.stats.distributions.norm.fit(x_res)
    mean_y_res, var_y_res = scipy.stats.distributions.norm.fit(y_res)
    x_fit = np.linspace(-3 * np.sqrt(var_x), 3 * np.sqrt(var_x), 1000)
    fitted_data_x = scipy.stats.distributions.norm.pdf(x_fit, mean_x, var_x)
    fitted_data_y = scipy.stats.distributions.norm.pdf(x_fit, mean_y, var_y)
    x_res_fit = np.linspace(-3 * np.sqrt(var_x_res), 3 * np.sqrt(var_x_res), 1000)
    predicted_pdf_x = scipy.stats.distributions.norm.pdf(x_res_fit, mean_x_res, var_x_res)
    predicted_pdf_y = scipy.stats.distributions.norm.pdf(x_res_fit, mean_y_res, var_y_res)
    x_fit = np.linspace(-3 * np.sqrt(var_x), 3 * np.sqrt(var_x), 1000)


    plt.subplot(2, 1, 1)
    plt.hist(x_err, density=True, label='$ e_{\hat{x}}$')
    plt.plot(x_fit, fitted_data_x, 'r-', linewidth=2, label='$ e_{\hat{x}}=x_{true}-\hat{x}$')
    plt.plot(x_res_fit, predicted_pdf_x, 'c-.', linewidth=2, label='$ e_x=z_s - \hat{x}$')
    plt.ylabel('pdf')
    plt.grid(True)
    plt.ylim([0, 5])
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.hist(y_err, density=True, label='$ e_{\hat{y}}$')
    plt.plot(x_fit, fitted_data_y, 'r-', linewidth=2, label='$ e_{\hat{y}}=y_{true}-\hat{y}$')
    plt.plot(x_res_fit, predicted_pdf_y, 'c-.', linewidth=2, label='$ e_y=z_s - \hat{y}$')
    plt.ylabel('pdf')
    plt.grid(True)
    plt.ylim([0, 5])
    plt.legend()

    plt.tight_layout()
    plt.savefig("p3at_postproc_pdfs.png", dpi=150)

if __name__ == '__main__':

    # Specify the file path
    file_path = 'p3at_kf_pos_meas.csv'

    # Set the dimensions
    xdim = 4
    zdim = 2

    # Load data
    data = load_data(file_path)

    # Reshape the data
    state_est, z_measured, p_cov, time, state_true, kf_gain = reshape_data(data, xdim, zdim)

    # Plot trajectory
    plot_trajectory(state_est, state_true, z_measured, p_cov)

    # Plot metrics
    plot_metrics(time, z_measured, state_true, state_est, p_cov, kf_gain)

    pass



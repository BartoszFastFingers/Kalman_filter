# prob.py
# This is

import random
import numpy as np
import queue
import math

from gridutil import *


class Agent:
    def __init__(self, size, walls, loc, dir, sigma_move, sigma_perc, dt):
        self.size = size
        self.walls = walls
        # list of valid locations
        self.locations = list({*locations(self.size)}.difference(self.walls))
        # dictionary from location to its index in the list
        self.loc_to_idx = {loc: idx for idx, loc in enumerate(self.locations)}
        self.loc = loc
        self.dir = dir
        self.dt = dt
        self.action_dir = 1
        self.sigma_move = sigma_move
        self.sigma_perc = sigma_perc

        self.t = 0

        # create matrices used in Kalman filter
        # TODO PUT YOUR CODE HERE

        self.mu = np.array([0.0, 0.0])  # początkowa średnia [x, v]
        self.Sigma = np.array([[1.0, 0.0], [0.0, 10.0]])  # początkowa kowariancja

        self.A = np.array([[1.0, self.dt],
                        [0.0, 1.0]])  # F
        dt2 = self.dt**2
        dt3 = self.dt**3
        dt4 = self.dt**4
        self.Q = np.array([[dt4/4, dt3/2],
                        [dt3/2, dt2]]) * self.sigma_move**2
        self.H = np.array([1.0, 0.0])  # pomiar tylko pozycji
        self.R = self.sigma_perc**2

        # ------------------

    def __call__(self):
        # use information about requested action to update posterior
        # TODO PUT YOUR CODE HERE

        self.predict_posterior()

        # ------------------

        # this function does not return anything
        return

    def predict_posterior(self):
        # predict posterior
        # TODO PUT YOUR CODE HERE

        self.mu = self.A @ self.mu
        self.Sigma = self.A @ self.Sigma @ self.A.T + self.Q

        # ------------------

        # this function does not return anything
        return

    def correct_posterior(self, percept):
        # correct posterior using measurements
        # TODO PUT YOUR CODE HERE

        y = percept - self.H @ self.mu
        S = self.H @ self.Sigma @ self.H.T + self.R
        K = self.Sigma @ self.H.T / S
        self.mu = self.mu + K * y
        self.Sigma = (np.eye(2) - np.outer(K, self.H)) @ self.Sigma

        # ------------------

        # this function does not return anything
        return

    def get_posterior(self):
        return self.mu, self.Sigma

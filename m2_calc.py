import pandas as pd
import os
import numpy as np
from scipy.optimize import curve_fit

class M2Calculator:
    def __init__(self, wavelength_nm):
        # Convert nm to mm (nm / 1,000,000)
        self.wavelength = wavelength_nm / 1000000.0
        self.z = []
        self.wx = []
        self.wy = []

    def load_csv(self, filename):
        if os.path.exists(filename):
            df = pd.read_csv(filename)
            
            # Clear lists to ensure we don't double-up data
            self.z = []
            self.wx = []
            self.wy = []

            # Use a standard for-loop to read every row one by one
            for i in range(len(df)):
                # Column 0: Distance in mm
                val_z = df.iloc[i, 0]
                self.z.append(val_z)
                
                # Column 1: X width in um -> convert to mm
                val_wx = df.iloc[i, 1] / 1000.0 / 2
                self.wx.append(val_wx)
                
                # Column 2: Y width in um -> convert to mm
                val_wy = df.iloc[i, 2] / 1000.0 / 2
                self.wy.append(val_wy)
            
            print("Successfully loaded data points.")
            return True
        else:
            print("File not found!")
            return False

    def adjust_z_distance(self, offset):
        # Explicit loop to update the distance values
        new_z_list = []
        for val in self.z:
            new_z_list.append(val + offset)
        self.z = new_z_list

    def m2_model(self, z, w0, z0, m2):
        # This is the standard math formula for beam propagation
        # We calculate the Rayleigh factor first
        top_part = m2 * self.wavelength * (z - z0)
        bottom_part = np.pi * (w0**2)
        rayleigh_factor = top_part / bottom_part
        
        # Then return the hyperbolic result
        return w0 * np.sqrt(1 + (rayleigh_factor**2))

    def calculate_fit(self, axis='x'):
        # Pick which list of widths to use
        if axis == 'x':
            widths = self.wx
        else:
            widths = self.wy

        # 1. Find the smallest width in the data
        w0_guess = min(widths)
        
        # 2. Find the index (row number) of that smallest width
        min_index = widths.index(w0_guess)
        
        # 3. Find the Z distance at that same row number
        z0_guess = self.z[min_index]
        
        # 4. Standard guess for M2
        m2_guess = 1.1

        # Put guesses in a list for the math engine
        initial_guesses = [w0_guess, z0_guess, m2_guess]

        # curve_fit tries thousands of combinations to find the best fit
        params, covariance = curve_fit(self.m2_model, self.z, widths, p0=initial_guesses)
        
        # Extract the results from the params list
        best_w0 = params[0]
        best_z0 = params[1]
        best_m2 = params[2]
        
        # Calculate the final Rayleigh Range (Zr) using the fitted results
        # Formula: Zr = (pi * w0^2) / (M2 * lambda)
        zr = (np.pi * (best_w0**2)) / (best_m2 * self.wavelength)
        
        return best_w0, best_z0, best_m2, zr

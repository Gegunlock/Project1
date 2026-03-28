import numpy as np

# Hard coded examples for presentation

def diffraction_mask(X, Y, dx):
    mid_x = np.max(X) / 2

    # Define the wall
    wall_y = 0.3
    wall = (Y > wall_y) & (Y < wall_y + 2*dx)
    
    # Define the slits
    slit_w = 0.02
    sep = 0.2
 
    s1 = (X > mid_x - sep/2 - slit_w/2) & (X < mid_x - sep/2 + slit_w/2)
    s2 = (X > mid_x + sep/2 - slit_w/2) & (X < mid_x + sep/2 + slit_w/2)
    
    # Boolean operation. Subtract the slits from the wall 
    return wall & ~s1 & ~s2

def diffraction_source(X, Y, t, dx, source_field):
    # Frequency
    f = 10

    # Horizontal bar. plane wave source
    source_mask = (Y > 0.05) & (Y < 0.05 + dx)

    # Pulse the source
    if t < 0.01:
        source_field[source_mask] = 1 * np.cos(2 * np.pi * f * t)
    else:
        source_field[source_mask] = 0

    return

def parabolic_mask(X, Y, dx):
    # Midpoint
    h = X[len(X[0])-1][0] / 2
    k = Y[0][len(Y[0])-1] / 8
    p = 20*dx
    # Use equation for parabola with foci.
    return ((X-h)**2 - 4*p*(Y-k) > dx) & ((X-h)**2 - 4*p*(Y-k) < 2.0*dx) & (Y<1.0)

def parabolic_source(X, Y, t, dx, source_field):
    # Frequency and radius of source
    f = 10
    r = dx 

    # Position the circular source at the focus
    h = X[len(X[0])-1][0] / 2
    k = Y[0][len(Y[0])-1] / 8
    p = 20*dx

    # Pulse the source
    source_mask = ((X - (h))**2 + (Y-(k+p))**2) < r**2
    if t < 0.1:
        source_field[source_mask] = 1*np.cos(2*np.pi*f*t)
    else:
        source_field[source_mask] = 0

    return


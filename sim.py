import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from demos import diffraction_mask as mask 
from demos import diffraction_source as source

# from demos import parabolic_mask as mask
# from demos import parabolic_source as source 

# Important globals and constants
RESOLUTION = 400 
dt = 1/RESOLUTION # seconds
TIME = 5 # seconds
FPS = 60
FRAMES = FPS * TIME
width = 2 # meters
dx = width/RESOLUTION # meters
dy = dx # meters
t = 0 # meters

# Initalize fields
E_z = np.zeros((RESOLUTION, RESOLUTION))
curl_E_x = np.zeros((RESOLUTION, RESOLUTION))
curl_E_y = np.zeros((RESOLUTION, RESOLUTION))
curl_B_z = np.zeros((RESOLUTION, RESOLUTION))
B_x = np.zeros((RESOLUTION, RESOLUTION))
B_y = np.zeros((RESOLUTION, RESOLUTION))

# Prepare a coordinate system for calculating conductivity mask and source using Cartesian coordinates instead of matrix indicies
x = np.linspace(0, width, RESOLUTION)
y = np.linspace(0, width, RESOLUTION)
X, Y = np.meshgrid(x,y, indexing="ij")

# conductivity below one acts as an infinite source, larger acts like an impedence? 
conductivity = 1000.0

# Prepare conductivity array
conductivity_field = np.full((RESOLUTION, RESOLUTION), 1.0)

# Conductivity mask, for simulating additional boundary conditions. 1 by default for freespace
conductivity_field[mask(X,Y, dx)] = conductivity

# Prepare driving source array
source_field = np.zeros((RESOLUTION, RESOLUTION))

def calculate(dt):
    global t, curl_E_x, curl_E_y, curl_B_z, E_z, B_x, B_y
   
    # Calculate the partial derivatives. E is polairzed in Z direction, so curl(E) will be in xy plane
    # Use numpy vectorization, since explicit looping is wayyy too slow

    # Recall: curl(E) = - partial B/partial t, so: dB = - curl(E) * dt
    # curl(E) has X hat and Y hat componenets: (dE_z/dy) xhat + (-dE_z/dx) yhat

    # Slicing is staggered such that first term is always one index ahead of second term
    curl_E_x[0: , 0:-1] = (E_z[0: , 1: ] - E_z[0: , 0:-1]) / dy
    # Cant do the last y-row since cant calculate deltaE_y anymore, otherwise will go out of range of array

    # Same constraint and slicing pattern for x
    curl_E_y[0:-1, 0:] = -1* ( E_z[1: , 0: ] - E_z[0:-1, 0: ]) / dx

    # !!! The curl of E is calculated using a forward difference, which means the calculated curl     
    # !!! is most representative of the curl at points half way between the integer steps. This is advantageous
    # !!! and is the foundation of the Yee Lattice. Since B field is calculated from the Curl of E, and E field
    # !!! from the curl of B, these half-steps stagger such that for each E_z there are 2 B_x and 2 B_y components
    # !!! that form a square, with E_z piercing the middle. When calculating the scalar curl of B (after calculating it from E) using forward difference,
    # !!! these half-steps again align with the position of the E field.


    # Update B field using curl and half the total timestep
    dB_x = -1 * curl_E_x * (dt/2)
    dB_y = -1 * curl_E_y * (dt/2)

    B_x += dB_x
    B_y += dB_y

    # At this point updated B field using E @ t=0, now have B @ t=dt/2
    # Then use B @ t=dt/2 to find E @ t = dt.

    # In absence of current density: curl(B) = partial E/ partial t, dE = curl(B) dt
    # curl(B) has Z hat only: (dB_y/dx - dB_x/dy)

    # have to clip both x and y, 1 unit around the border. Otherwise, if try to not clip there will be array dimension problems or infinite run-away
    # This means the canvas boundaries are mirrors, since E field is always zero, they have infinite conductivity
    curl_B_z = ((B_y[1:-1 , 1:-1 ] - B_y[0:-2 , 1:-1])/dx) - ((B_x[1:-1 , 1:-1] - B_x[1:-1 , 0:-2])/dy)

    # Update just the inner infill of the E field, since outer edge was clipped
    E_z[1:-1, 1:-1] += (curl_B_z * (dt/2))

    # Attenuate the E field by the conductivity
    E_z /= conductivity_field

    # Add source, this is like adding a non-zero current density vector at points defined by the mask, see implementation inside demos.
    source(X, Y, t, dx, source_field)
    
    # Drive the E field from the source 
    E_z += source_field

    return 

# Animation Loop
def draw(tick):
    # Fetch from pre-baked frames
    t = t_buffer[tick]
    E_z_plot.set_array(E_z_buffer[tick].T)
    B_x_plot.set_array(B_x_buffer[tick].T)
    
    # Debug info
    print(f"t = {t:<10.2f} {tick = }")

    return E_z_plot, B_x_plot

# Prepare frame buffers for calculation
E_z_buffer = np.zeros((FRAMES, RESOLUTION, RESOLUTION))
B_x_buffer = np.zeros((FRAMES, RESOLUTION, RESOLUTION))
t_buffer = np.zeros(FRAMES)
frame_interval = 1.0/FPS

# Compute all the frames for playback:
tick = 0
last_time = 0

print("Working")
# Its really hard to get the time and playback synchronized, so just approximate total timesteps with an int.
for time_step in range(int(TIME/dt)):
    
    # Physics
    calculate(dt)
    t += dt

    # If its time to take a frame
    if (t - last_time >= frame_interval) and (tick < FRAMES):
        # Update frame buffers
        t_buffer[tick] = t
        E_z_buffer[tick] = E_z
        B_x_buffer[tick] = B_x
        
        # Update state
        tick+=1
        last_time = t
    elif tick > FRAMES:
        break;


# Prepare E and B Plots
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

E_z_plot = ax1.imshow(E_z.T, vmin=-0.2, vmax = 0.2, cmap='berlin', origin='lower')
ax1.set_title("E_z Field")

B_x_plot = ax2.imshow(B_x.T, vmin=-0.2, vmax = 0.2, cmap='vanimo', origin='lower')
ax2.set_title("B_x")

mask_plot = ax3.imshow(conductivity_field.T, origin='lower')
ax3.set_title("Boundaries")

# Pass in callback and start loop
animation = FuncAnimation(fig, draw, frames = FRAMES, interval=frame_interval, blit=True)
plt.show()

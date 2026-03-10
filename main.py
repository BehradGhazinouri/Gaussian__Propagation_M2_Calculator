import matplotlib.pyplot as plt
import numpy as np
from m2_calc import M2Calculator

def main():
    print("--- Gaussian Beam M^2 Analysis ---")
    
    # Get wavelength
    wave_input = input("Enter laser wavelength in nm: ")
    wavelength = float(wave_input)
    
    # Initialize the class
    calc = M2Calculator(wavelength)
    
    # Loop for CSV loading
    file_status = False
    while file_status == False:

        file_status = calc.load_csv('sweep2.csv')

    # Get the offset
    print(f"\nCurrent Z-range: {min(calc.z)} to {max(calc.z)} mm")
    offset_val = input("Enter reference offset (mm) [0 for none]: ")
    calc.adjust_z_distance(float(offset_val))

    # Perform calculations
    print("\nProcessing math and generating diagrams...")
    w0x, z0x, m2x, zrx = calc.calculate_fit(axis='x')
    w0y, z0y, m2y, zry = calc.calculate_fit(axis='y')

    # --- DIAGRAM SECTION ---
    # We create a figure with 3 sub-plots
    fig = plt.figure(figsize=(12, 10))
    
    # Create a range of Z values for the smooth "Fit" lines
    z_smooth = np.linspace(min(calc.z), max(calc.z), 200)

    # SUBPLOT 1: X-Axis Propagation
    ax_x = fig.add_subplot(2, 2, 1)
    ax_x.scatter(calc.z, calc.wx, color='red', label='Data')
    ax_x.plot(z_smooth, calc.m2_model(z_smooth, w0x, z0x, m2x), 'r--', label='Fit')
    ax_x.set_title(f"X-Axis: M2={m2x:.2f}, Zr={zrx:.2f}mm")
    ax_x.set_xlabel("Z (mm)")
    ax_x.set_ylabel("Width (mm)")
    ax_x.legend()

    # SUBPLOT 2: Y-Axis Propagation
    ax_y = fig.add_subplot(2, 2, 2)
    ax_y.scatter(calc.z, calc.wy, color='blue', label='Data')
    ax_y.plot(z_smooth, calc.m2_model(z_smooth, w0y, z0y, m2y), 'b--', label='Fit')
    ax_y.set_title(f"Y-Axis: M2={m2y:.2f}, Zr={zry:.2f}mm")
    ax_y.set_xlabel("Z (mm)")
    ax_y.set_ylabel("Width (mm)")
    ax_y.legend()

    # SUBPLOT 3: 3D Beam Caustic (The Big One)
    ax_3d = fig.add_subplot(2, 1, 2, projection='3d')
    
    # Create the circle coordinates for the 3D tube
    angles = np.linspace(0, 2 * np.pi, 50)
    z_mesh, angle_mesh = np.meshgrid(z_smooth, angles)
    
    # Get the X and Y radii at every Z point
    radius_x = calc.m2_model(z_mesh, w0x, z0x, m2x)
    radius_y = calc.m2_model(z_mesh, w0y, z0y, m2y)
    
    # Convert to 3D Cartesian coordinates
    X_3d = radius_x * np.cos(angle_mesh)
    Y_3d = radius_y * np.sin(angle_mesh)
    
    # Plot the surface
    ax_3d.plot_surface(z_mesh, X_3d, Y_3d, cmap='plasma', alpha=0.7)
    ax_3d.set_title("3D Beam Propagation Profile")
    ax_3d.set_xlabel("Z (mm)")
    ax_3d.set_ylabel("X (mm)")
    ax_3d.set_zlabel("Y (mm)")

    # Save and Show
    plt.tight_layout()
    plt.savefig("beam_results.png", dpi=300)
    print("\nGraph saved as 'beam_results.png'.")
    print("Opening interactive window. You can zoom and rotate now.")
    plt.show()

if __name__ == "__main__":
    main()

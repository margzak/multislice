import jax.numpy as jnp
from jax import jit
from jax.lax import scan
import numpy as np

# @jit
def initialize(simulate_size, structure_step_size, structure_range, structure_offset, 
               z_range_optic, z_slice_size_optic, z_range_vacuum, z_slice_size_vacuum, 
               angle, wavelength):
    """
    Initialize simulation parameters and starting wavefront for JAX-based beam propagation.
    
    Returns all computed values as JAX arrays for downstream processing.
    """
    # Generate spatial coordinates
    x = np.arange(int(round(simulate_size/structure_step_size)))*structure_step_size
    nr_of_points = len(x)
    
    # Generate frequency coordinates for FFT
    fx = jnp.fft.fftfreq(nr_of_points, structure_step_size)
    
    # Calculate number of slices
    z_slice_nr_optic = int(jnp.round(z_range_optic / z_slice_size_optic))
    z_steps_vacuum = int(jnp.round(z_range_vacuum / z_slice_size_vacuum))
    
    # Create amplitude mask using JAX array operations
    amp = jnp.ones(nr_of_points)
    start_idx = int(structure_offset / structure_step_size)
    end_idx = start_idx + int(structure_range / structure_step_size)
    
    # Apply mask - set regions outside structure to zero
    amp = amp.at[:start_idx].set(0)
    amp = amp.at[end_idx:].set(0)
    
    # Calculate initial wavefront phase (beam angle)
    wf = angle * x * 2 * jnp.pi / wavelength
    
    # Create initial complex wavefront
    phi_start = amp * jnp.exp(1j * wf)
    
    return nr_of_points, fx, z_slice_nr_optic, z_steps_vacuum, x, phi_start, amp

# @jit
def max_zone(rn, f, lamb):
    """Calculate maximum zone number for given radius, focal length, and wavelength."""
    n_max = rn**2 / f / lamb
    return n_max

# @jit
def zone_plate_r(n, f, lamb):
    """Calculate radius of nth zone for given focal length and wavelength."""
    rn = jnp.sqrt(n * f * lamb + n**2 * lamb**2 / 4)
    return rn

# @jit
def build_zone_plate(nr_of_points, simulate_size, wavelength, focus_l, delta1, beta1, 
                     delta2, beta2, z_slice_nr_optic, shift_optic_axis):
    """
    Build zone plate structure with alternating optical properties.
    
    Returns delta and beta arrays defining the refractive index structure.
    """
    # Initialize arrays
    delta_build = jnp.zeros(nr_of_points)
    beta_build = jnp.zeros(nr_of_points)
    
    # Calculate maximum zone number
    if shift_optic_axis == 0:
        zone_max = max_zone(simulate_size, focus_l, wavelength)
    else:
        zone_max = max_zone(simulate_size - shift_optic_axis, focus_l, wavelength)
    
    zone_max_red = zone_max - 0.002 * zone_max
    nr_zones = int(zone_max_red)
    shifting = int(shift_optic_axis / simulate_size * nr_of_points)
    
    # Create zone boundaries and properties arrays
    zones = jnp.arange(nr_zones)
    
    # Calculate all zone radii at once
    r1_all = zone_plate_r(zones, focus_l, wavelength)
    r2_all = zone_plate_r(zones + 1, focus_l, wavelength)
    
    # Convert radii to array indices
    idx1_all = ((r1_all / simulate_size * nr_of_points) + shifting).astype(int)
    idx2_all = ((r2_all / simulate_size * nr_of_points) + shifting).astype(int)
    
    # Determine which zones get which properties (even/odd pattern)
    zone_type = zones % 2  # 0 for even zones, 1 for odd zones
    
    # Vectorized approach to fill the arrays
    def fill_zone_properties(delta_arr, beta_arr, zone_idx):
        """Fill properties for a single zone."""
        start_idx = idx1_all[zone_idx]
        end_idx = idx2_all[zone_idx]
        
        # Ensure indices are within bounds
        start_idx = jnp.clip(start_idx, 0, nr_of_points)
        end_idx = jnp.clip(end_idx, 0, nr_of_points)
        
        # Choose properties based on zone type
        delta_val = jnp.where(zone_type[zone_idx] == 0, delta1, delta2)
        beta_val = jnp.where(zone_type[zone_idx] == 0, beta1, beta2)
        
        # Create masks for this zone
        zone_mask = (jnp.arange(nr_of_points) >= start_idx) & (jnp.arange(nr_of_points) < end_idx)
        
        # Update arrays
        delta_new = jnp.where(zone_mask, delta_val, delta_arr)
        beta_new = jnp.where(zone_mask, beta_val, beta_arr)
        
        return delta_new, beta_new
    
    # Apply zone properties using scan for efficiency
    
    def scan_zones(carry, zone_idx):
        delta_arr, beta_arr = carry
        delta_new, beta_new = fill_zone_properties(delta_arr, beta_arr, zone_idx)
        return (delta_new, beta_new), None
    
    (delta_build, beta_build), _ = scan(scan_zones, (delta_build, beta_build), zones)
    
    # Replicate across z-slices using broadcasting
    # Shape: (nr_of_points, z_slice_nr_optic)
    delta = jnp.broadcast_to(delta_build[:, jnp.newaxis], (nr_of_points, z_slice_nr_optic))
    beta = jnp.broadcast_to(beta_build[:, jnp.newaxis], (nr_of_points, z_slice_nr_optic))
    
    return delta, beta

# @jit
def propagator(z_slice_size, wavelength, fx):
    """
    Calculate the free-space propagation kernel in frequency domain.
    
    Args:
        z_slice_size: Distance to propagate
        wavelength: Wavelength of the beam
        fx: Spatial frequency array
    
    Returns:
        Complex propagation kernel
    """
    # Calculate the propagation phase factor
    # Using the paraxial approximation: sqrt(1 - (lambda*fx)^2) ≈ 1 - (lambda*fx)^2/2
    # But keeping the full form as in original
    # kernel_prop = jnp.exp(-1j * 2 * jnp.pi * z_slice_size / wavelength * 
    #                      jnp.sqrt(1 - wavelength**2 * fx**2))
    kernel_prop = jnp.exp(-1j*2*jnp.pi*z_slice_size/wavelength * jnp.sqrt(1-wavelength**2*fx**2))
    return kernel_prop

# @jit
def material(z_slice_size, delta, beta, wavelength):
    """
    Calculate the material propagation kernel accounting for refractive index.
    
    Args:
        z_slice_size: Thickness of material slice
        delta: Real part of refractive index deviation from 1
        beta: Imaginary part of refractive index (absorption)
        wavelength: Wavelength of the beam
    
    Returns:
        Complex material kernel
    """
    # Material phase and absorption effects
    kernel_material = jnp.exp(1j * 2 * jnp.pi * z_slice_size / wavelength * 
                             (delta + 1j * beta))
    return kernel_material

# @jit
def material_vacuum(x, z_steps):
    """
    Create vacuum material properties (zero delta and beta).
    
    Args:
        x: Spatial coordinate array
        z_steps: Number of z-steps for vacuum propagation
    
    Returns:
        delta_vac, beta_vac: Zero arrays for vacuum optical properties
    """
    nr_points = len(x)
    z_steps_int = int(z_steps)
    
    # Create zero arrays for vacuum (no refractive index change, no absorption)
    delta_vac = jnp.zeros((nr_points, z_steps_int))
    beta_vac = jnp.zeros((nr_points, z_steps_int))
    
    return delta_vac, beta_vac

# Alternative more memory-efficient version for large simulations
# @jit
def material_vacuum_efficient(nr_points, z_steps):
    """
    More memory-efficient version that doesn't require the x array as input.
    
    Args:
        nr_points: Number of spatial points
        z_steps: Number of z-steps for vacuum propagation
    
    Returns:
        delta_vac, beta_vac: Zero arrays for vacuum optical properties
    """
    z_steps_int = int(z_steps)
    
    # Create zero arrays for vacuum
    delta_vac = jnp.zeros((nr_points, z_steps_int))
    beta_vac = jnp.zeros((nr_points, z_steps_int))
    
    return delta_vac, beta_vac

# @jit
def optic_loop(fx, delta, beta, phi, z_slice_size, wavelength):
    """
    Propagate beam through optical material using multislice method.
    
    This is the core multislice propagation function, highly optimized with JAX.
    
    Args:
        fx: Spatial frequency array
        delta: Real part of refractive index (shape: nr_points x nr_slices)
        beta: Imaginary part of refractive index (shape: nr_points x nr_slices)
        phi: Initial wavefront (complex array)
        z_slice_size: Thickness of each slice
        wavelength: Wavelength of the beam
    
    Returns:
        waves: Complete wavefront evolution (shape: nr_points x nr_slices+1)
        phi_out: Final wavefront after propagation
    """
    nr_points, nr_slices = delta.shape
    
    # Initialize waves array to store all intermediate results
    waves = jnp.zeros((nr_points, nr_slices + 1), dtype=jnp.complex128)
    waves = waves.at[:, 0].set(phi)
    
    # Pre-compute propagation kernel (same for all slices)
    prop_kernel = propagator(z_slice_size, wavelength, fx)
    
    def propagate_slice(phi_current, slice_idx):
        """
        Propagate through a single slice.
        
        Args:
            phi_current: Current wavefront
            slice_idx: Index of current slice
            
        Returns:
            phi_next: Wavefront after this slice
            phi_next: Same (for scan carry and output)
        """
        # Apply material effects
        delta_slice = delta[:, slice_idx]
        beta_slice = beta[:, slice_idx]
        mat_kernel = material(z_slice_size, delta_slice, beta_slice, wavelength)
        phi_after_material = phi_current * mat_kernel
        
        # Propagate through free space (Fresnel propagation)
        phi_fft = jnp.fft.fft(phi_after_material)
        phi_prop_fft = phi_fft * prop_kernel
        phi_next = jnp.fft.ifft(phi_prop_fft)
        
        return phi_next, phi_next
    
    # Use scan to efficiently loop through all slices
    phi_final, phi_all_slices = scan(propagate_slice, phi, jnp.arange(nr_slices))
    
    # Store all intermediate results
    waves = waves.at[:, 1:].set(phi_all_slices.T)
    
    return waves, phi_final

# Alternative version that saves memory by not storing intermediate results
# @jit
def optic_loop_memory_efficient(fx, delta, beta, phi, z_slice_size, wavelength):
    """
    Memory-efficient version that only returns the final wavefront.
    
    Useful for large simulations where you don't need intermediate results.
    """
    nr_slices = delta.shape[1]
    
    # Pre-compute propagation kernel
    prop_kernel = propagator(z_slice_size, wavelength, fx)
    
    def propagate_slice(phi_current, slice_idx):
        """Single slice propagation step."""
        delta_slice = delta[:, slice_idx]
        beta_slice = beta[:, slice_idx]
        mat_kernel = material(z_slice_size, delta_slice, beta_slice, wavelength)
        phi_after_material = phi_current * mat_kernel
        
        # Fresnel propagation
        phi_fft = jnp.fft.fft(phi_after_material)
        phi_prop_fft = phi_fft * prop_kernel
        phi_next = jnp.fft.ifft(phi_prop_fft)
        
        return phi_next, None  # No need to collect intermediate results
    
    phi_final, _ = scan(propagate_slice, phi, jnp.arange(nr_slices))
    
    return phi_final

# Version with optional FFT shifting for centered frequency grids
# @jit
def optic_loop_with_fftshift(fx, delta, beta, phi, z_slice_size, wavelength):
    """
    Version with FFT shifting for properly centered frequency grids.
    
    Use this if your frequency grid fx is centered (i.e., starts with negative frequencies).
    """
    nr_points, nr_slices = delta.shape
    
    waves = jnp.zeros((nr_points, nr_slices + 1), dtype=jnp.complex128)
    waves = waves.at[:, 0].set(phi)
    
    # Pre-compute propagation kernel with proper shifting
    prop_kernel = jnp.fft.fftshift(propagator(z_slice_size, wavelength, fx))
    
    def propagate_slice(phi_current, slice_idx):
        """Single slice propagation with FFT shifting."""
        delta_slice = delta[:, slice_idx]
        beta_slice = beta[:, slice_idx]
        mat_kernel = material(z_slice_size, delta_slice, beta_slice, wavelength)
        phi_after_material = phi_current * mat_kernel
        
        # Propagation with proper FFT centering
        phi_shifted = jnp.fft.ifftshift(phi_after_material)
        phi_fft = jnp.fft.fft(phi_shifted)
        phi_prop_fft = phi_fft * prop_kernel
        phi_next = jnp.fft.fftshift(jnp.fft.ifft(phi_prop_fft))
        
        return phi_next, phi_next
    
    phi_final, phi_all_slices = scan(propagate_slice, phi, jnp.arange(nr_slices))
    waves = waves.at[:, 1:].set(phi_all_slices.T)
    
    return waves, phi_final

# @jit
def wedged_mll_r(n, f, lamb, z):
    """
    Calculate radius of nth zone for wedged MLL at current z position.
    
    The wedged MLL has zone radii that vary with depth z to maintain focus.
    Formula: rn = sqrt(n*f*lamb + n²*lamb²/4) * (1 - z/(2*f))
    
    Args:
        n: Zone number
        f: Focal length
        lamb: Wavelength
        z: Current depth in the MLL
    
    Returns:
        Zone radius at depth z
    """
    rn = jnp.sqrt(n * f * lamb + n**2 * lamb**2 / 4) * (1 - z / (2 * f))
    return rn

# @jit
def build_wedged_mll(nr_of_points, simulate_size, wavelength, focus_l, delta1, beta1, 
                     delta2, beta2, z_slice_nr_optic, z_slice_size_optic, shift_optic_axis):
    """
    Build wedged multilayer Laue lens structure with z-dependent zone positions.
    
    Args:
        nr_of_points: Number of spatial points
        simulate_size: Size of simulation domain
        wavelength: Wavelength of the beam
        focus_l: Focal length
        delta1, beta1: Optical properties of first material
        delta2, beta2: Optical properties of second material
        z_slice_nr_optic: Number of z-slices in the optic
        z_slice_size_optic: Thickness of each z-slice
        shift_optic_axis: Shift of optical axis
    
    Returns:
        delta_array, beta_array: Arrays with shape (nr_of_points, z_slice_nr_optic)
    """
    # Calculate zone parameters
    if shift_optic_axis == 0:
        zone_max = max_zone(simulate_size, focus_l, wavelength)
    else:
        zone_max = max_zone(simulate_size - shift_optic_axis, focus_l, wavelength)
    
    zone_max_red = zone_max - 0.002 * zone_max
    nr_zones = int(zone_max_red)
    shifting = int(shift_optic_axis / simulate_size * nr_of_points)
    
    def build_slice_properties(j):
        """Build delta and beta for a single z-slice."""
        z_current = j * z_slice_size_optic
        
        # Initialize arrays for this slice
        delta_slice = jnp.zeros(nr_of_points)
        beta_slice = jnp.zeros(nr_of_points)
        
        def apply_zone_to_slice(carry, i):
            """Apply a single zone to the current slice."""
            delta_arr, beta_arr = carry
            
            # Calculate zone boundaries at current z
            r1 = wedged_mll_r(i, focus_l, wavelength, z_current)
            r2 = wedged_mll_r(i + 1, focus_l, wavelength, z_current)
            
            # Convert to array indices
            start_idx = jnp.clip(((r1 / simulate_size * nr_of_points) + shifting).astype(int), 0, nr_of_points)
            end_idx = jnp.clip(((r2 / simulate_size * nr_of_points) + shifting).astype(int), 0, nr_of_points)
            
            # Determine zone type (even/odd)
            is_even_zone = (i % 2) == 0
            
            # Choose properties
            delta_val = jnp.where(is_even_zone, delta1, delta2)
            beta_val = jnp.where(is_even_zone, beta1, beta2)
            
            # Create mask for this zone
            indices = jnp.arange(nr_of_points)
            zone_mask = (indices >= start_idx) & (indices < end_idx)
            
            # Apply zone properties
            delta_new = jnp.where(zone_mask, delta_val, delta_arr)
            beta_new = jnp.where(zone_mask, beta_val, beta_arr)
            
            return (delta_new, beta_new), None
        
        # Apply all zones to this slice
        (delta_slice, beta_slice), _ = scan(apply_zone_to_slice, (delta_slice, beta_slice), jnp.arange(nr_zones))
        
        return delta_slice, beta_slice
    
    # Build all slices using vmap for parallel processing
    from jax import vmap
    build_all_slices = vmap(build_slice_properties)
    
    # Generate all z-slice indices
    z_indices = jnp.arange(z_slice_nr_optic)
    
    # Build all slices at once
    delta_slices, beta_slices = build_all_slices(z_indices)
    
    # Transpose to get (nr_of_points, z_slice_nr_optic) shape
    delta_array = delta_slices.T
    beta_array = beta_slices.T
    
    return delta_array, beta_array

# Alternative memory-efficient version for very large structures
def build_wedged_mll_memory_efficient(nr_of_points, simulate_size, wavelength, focus_l, 
                                    delta1, beta1, delta2, beta2, z_slice_nr_optic, 
                                    z_slice_size_optic, shift_optic_axis):
    """
    Memory-efficient version that builds one slice at a time.
    Use this for very large structures that don't fit in memory.
    """
    # Calculate zone parameters
    if shift_optic_axis == 0:
        zone_max = max_zone(simulate_size, focus_l, wavelength)
    else:
        zone_max = max_zone(simulate_size - shift_optic_axis, focus_l, wavelength)
    
    zone_max_red = zone_max - 0.002 * zone_max
    nr_zones = int(zone_max_red)
    shifting = int(shift_optic_axis / simulate_size * nr_of_points)
    
    def build_single_slice(j):
        """Build a single z-slice (not JIT compiled for memory efficiency)."""
        z_current = j * z_slice_size_optic
        
        delta_slice = jnp.zeros(nr_of_points)
        beta_slice = jnp.zeros(nr_of_points)
        
        for i in range(nr_zones):
            r1 = wedged_mll_r(i, focus_l, wavelength, z_current)
            r2 = wedged_mll_r(i + 1, focus_l, wavelength, z_current)
            
            start_idx = int(jnp.clip((r1 / simulate_size * nr_of_points) + shifting, 0, nr_of_points))
            end_idx = int(jnp.clip((r2 / simulate_size * nr_of_points) + shifting, 0, nr_of_points))
            
            if (i % 2) == 0:
                mask = (jnp.arange(nr_of_points) >= start_idx) & (jnp.arange(nr_of_points) < end_idx)
                delta_slice = jnp.where(mask, delta1, delta_slice)
                beta_slice = jnp.where(mask, beta1, beta_slice)
            else:
                mask = (jnp.arange(nr_of_points) >= start_idx) & (jnp.arange(nr_of_points) < end_idx)
                delta_slice = jnp.where(mask, delta2, delta_slice)
                beta_slice = jnp.where(mask, beta2, beta_slice)
        
        return delta_slice, beta_slice
    
    # Build slices sequentially
    delta_list = []
    beta_list = []
    
    for j in range(z_slice_nr_optic):
        if j % 100 == 0:
            print(f"Building slice {j}/{z_slice_nr_optic}")
        
        delta_slice, beta_slice = build_single_slice(j)
        delta_list.append(delta_slice)
        beta_list.append(beta_slice)
    
    # Stack into final arrays
    delta_array = jnp.stack(delta_list, axis=1)
    beta_array = jnp.stack(beta_list, axis=1)
    
    return delta_array, beta_array


# @jit
def perfect_grating(nr_of_points, period, structure_step_size, simulate_size, 
                    delta1, delta2, beta1, beta2, z_slice_nr_optic):
    """
    Create a perfect periodic grating structure with alternating materials.
    
    Args:
        nr_of_points: Number of spatial points
        period: Grating period (spacing between lines)
        structure_step_size: Spatial resolution
        simulate_size: Total simulation size
        delta1, delta2: Real part of refractive index for materials 1 and 2
        beta1, beta2: Imaginary part (absorption) for materials 1 and 2
        z_slice_nr_optic: Number of z-slices
    
    Returns:
        delta, beta: Arrays with shape (nr_of_points, z_slice_nr_optic)
    """
    # Calculate grating parameters
    points_per_period = int(jnp.round(period / structure_step_size))
    nr_of_periods = int(jnp.round(simulate_size / period))
    half_period = int(jnp.round(points_per_period / 2))
    
    # Create position array
    positions = jnp.arange(nr_of_points)
    
    # Calculate which period each point belongs to
    # Use modulo operation to create periodic pattern
    position_in_period = positions % points_per_period
    
    # Create masks for the two materials
    # First half of each period gets material 1, second half gets material 2
    mask_material1 = position_in_period < half_period
    
    # Apply masks to create delta and beta rows
    delta_row = jnp.where(mask_material1, delta1, delta2)
    beta_row = jnp.where(mask_material1, beta1, beta2)
    
    # Replicate across z-slices using broadcasting
    # Shape: (nr_of_points, z_slice_nr_optic)
    delta = jnp.broadcast_to(delta_row[:, jnp.newaxis], (nr_of_points, z_slice_nr_optic))
    beta = jnp.broadcast_to(beta_row[:, jnp.newaxis], (nr_of_points, z_slice_nr_optic))
    
    return delta, beta

# Alternative version with explicit period construction (for debugging)
def perfect_grating_explicit(nr_of_points, period, structure_step_size, simulate_size, 
                            delta1, delta2, beta1, beta2, z_slice_nr_optic):
    """
    Alternative implementation using explicit loop construction.
    Useful for debugging or when you need to verify the pattern.
    """
    points_per_period = int(jnp.round(period / structure_step_size))
    nr_of_periods = int(jnp.round(simulate_size / period))
    half_period = int(jnp.round(points_per_period / 2))
    
    delta_row = jnp.zeros(nr_of_points)
    beta_row = jnp.zeros(nr_of_points)
    
    # Build the grating pattern using functional updates
    for i in range(nr_of_periods):
        # First half of period - material 1
        start1 = points_per_period * i
        end1 = points_per_period * i + half_period
        
        # Second half of period - material 2
        start2 = points_per_period * i + half_period
        end2 = min(points_per_period * (i + 1) + 1, nr_of_points)
        
        # Apply material 1
        mask1 = (jnp.arange(nr_of_points) >= start1) & (jnp.arange(nr_of_points) < end1)
        delta_row = jnp.where(mask1, delta1, delta_row)
        beta_row = jnp.where(mask1, beta1, beta_row)
        
        # Apply material 2
        mask2 = (jnp.arange(nr_of_points) >= start2) & (jnp.arange(nr_of_points) < end2)
        delta_row = jnp.where(mask2, delta2, delta_row)
        beta_row = jnp.where(mask2, beta2, beta_row)
    
    # Replicate across z-slices
    delta = jnp.broadcast_to(delta_row[:, jnp.newaxis], (nr_of_points, z_slice_nr_optic))
    beta = jnp.broadcast_to(beta_row[:, jnp.newaxis], (nr_of_points, z_slice_nr_optic))
    
    return delta, beta

# Ultra-fast version using JAX's native operations
# @jit
def perfect_grating_fast(nr_of_points, period, structure_step_size, simulate_size, 
                         delta1, delta2, beta1, beta2, z_slice_nr_optic):
    """
    Optimized version using vectorized operations.
    This is the fastest implementation for large gratings.
    """
    points_per_period = int(jnp.round(period / structure_step_size))
    half_period = int(jnp.round(points_per_period / 2))
    
    # Create a single period template
    period_template = jnp.concatenate([
        jnp.full(half_period, delta1),
        jnp.full(points_per_period - half_period, delta2)
    ])
    
    # Tile to create full grating
    nr_full_periods = nr_of_points // points_per_period
    remainder = nr_of_points % points_per_period
    
    # Construct delta_row by tiling and concatenating remainder
    delta_row = jnp.concatenate([
        jnp.tile(period_template, nr_full_periods),
        period_template[:remainder]
    ])
    
    # Same for beta
    beta_period_template = jnp.concatenate([
        jnp.full(half_period, beta1),
        jnp.full(points_per_period - half_period, beta2)
    ])
    
    beta_row = jnp.concatenate([
        jnp.tile(beta_period_template, nr_full_periods),
        beta_period_template[:remainder]
    ])
    
    # Broadcast to z-slices
    delta = jnp.broadcast_to(delta_row[:, jnp.newaxis], (nr_of_points, z_slice_nr_optic))
    beta = jnp.broadcast_to(beta_row[:, jnp.newaxis], (nr_of_points, z_slice_nr_optic))
    
    return delta, beta
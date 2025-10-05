import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def bloch_vector(rho):
    """Return the Bloch vector (x, y, z) for a 2x2 density matrix."""
    x = 2 * np.real(rho[0, 1])
    y = 2 * np.imag(rho[1, 0])
    z = np.real(rho[0, 0] - rho[1, 1])
    return np.array([x, y, z])

def density_matrix(theta=np.pi/2, phi=0):
    """Pure state |ψ> = cos(θ/2)|0> + e^{iφ}sin(θ/2)|1>"""
    psi = np.array([np.cos(theta/2), np.exp(1j*phi)*np.sin(theta/2)])
    return np.outer(psi, psi.conjugate())

def decohere(rho, strength):
    """Damp off-diagonal coherence by (1 - strength)."""
    rho2 = rho.copy()
    rho2[0,1] *= (1 - strength)
    rho2[1,0] *= (1 - strength)
    return rho2

# Initial pure superposition (alive+dead)/√2
rho0 = density_matrix(theta=np.pi/2, phi=0)

fig = plt.figure(figsize=(6,6))
ax = fig.add_subplot(111, projection='3d')
ax.set_xlim([-1,1])
ax.set_ylim([-1,1])
ax.set_zlim([-1,1])
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title("Schrödinger's Cat on the Bloch Sphere")

# Draw static sphere for reference
u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
x = np.cos(u)*np.sin(v)
y = np.sin(u)*np.sin(v)
z = np.cos(v)
ax.plot_wireframe(x, y, z, color="gray", alpha=0.2)

# Bloch vector (red)
vec, = ax.plot([], [], [], color='r', lw=3)

def init():
    vec.set_data([], [])
    vec.set_3d_properties([])
    return vec,

def update(frame):
    strength = frame / 100
    rho = decohere(rho0, strength)
    v = bloch_vector(rho)
    vec.set_data([0, v[0]], [0, v[1]])
    vec.set_3d_properties([0, v[2]])
    ax.set_title(f"Decoherence = {strength:.2f}")
    return vec,

anim = FuncAnimation(fig, update, frames=101, init_func=init, interval=100, blit=True)

plt.show()

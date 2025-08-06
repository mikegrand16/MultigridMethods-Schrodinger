#!/usr/bin/env python
# coding: utf-8

# # Project MTH-410
# ### Two-grid Solver of the Schrödinger Equation for a Free Particle in a Box
# 
# **Name:** <font color="red">**_Michael Grandinetti_**</font>

# #### Problem
# 
# We aim to approximate the wavefunction $\psi$ of the Schrödinger equation with Hamiltonian matrix $H$:
# 
# $H \psi = E \psi$
# 
# where $H$ is given by:
# 
# $H = -\frac{\hbar^2}{2m} \nabla^2 + U(x,y,z)$
# 
# For simplicity, we consider a one dimensional particle in a box where the Laplacian $\nabla^2$ in one dimension is discretized on a grid and the potential of the particle is $U(x) = 0$ inside the box (free particle in a box).
# 
# #### Discretization
# 
# Assume a free particle in a box with $U(x)=0$ inside the box and infinite elsewhere. Given this set up, the Hamiltonian reduces to the following.
# 
# $H = -\frac{\hbar^2}{2m}\frac{d^2 \psi(x)}{dx^2}$
# 
# Where the Schrodinger Equation then reduces to $-\frac{\hbar^2}{2m}\frac{d^2 \psi(x)}{dx^2} = E\psi(x)$ with boundary conditions $\psi(0) = 0$ and $\psi(L)=0$, where $L$ is the length of the box.
# 
# We discretize the Laplacian using finite differences on a uniform grid with spacing \(a\):
# 
# $\frac{d^2 \psi}{dx^2} \approx \frac{\psi_{i-1} - 2\psi_i + \psi_{i+1}}{a^2}$
# 
# The resulting Hamiltonian matrix $H$ for $N$ grid points is:
# 
# $H = -\frac{\hbar^2}{2m} \frac{1}{a^2} \begin{pmatrix}
# -2 & 1 & 0 & \cdots & 0 \\
# 1 & -2 & 1 & \cdots & 0 \\
# 0 & 1 & -2 & \cdots & 0 \\
# \vdots & \vdots & \vdots & \ddots & \vdots \\
# 0 & 0 & 0 & \cdots & -2
# \end{pmatrix}$
# 
# For the box of length $L$, we want to divide the box into $n$ intervals, so the number of grid points needed for the fine grid is $N = n+1$. And the grid spacing would then be $a = \frac{L}{n+1}$.
# 
# And for ease of interpretation we will set $\frac{\hbar^2}{2m} = 1$ and $L = 1$.

# In[1]:


import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def matvec(psi, H):
    return H @ psi

#Creates Hamiltonian
n = 16
H = sp.diags([2, -1, -1], [0, -1, 1], shape=(n, n), format='csr')


# ### Two-Grid Method Implementation
# **Pre-Smoothing:**
# - Start with initial guess.
#  - Using `np.zeros(n)` for $\psi_a^{\left(0\right)}$
# 

# - Perform $k$ iterations of Jacobi method where $H_{ii}≔(H_{a})_{ii},b_i≔(b_{a})_i$, and $\psi_i^{\left(k\right)}≔\left(\psi_{a}^{k}\right)_{i}$
#     
#     - $\psi_i^{\left(k+1\right)}= \psi_i^{(k)} + \frac{1}{H_{ii}}\left(b_i-\sum_{j\neq i} H_{ij}\psi_j^{\left(k\right)}\right)$

# In[2]:


def pre_smoothing(psi, b, H, num_iterations=3):
    D_inv = 1.0 / H.diagonal()
    i = 0
    while i < num_iterations:
        psi += D_inv * (b - matvec(psi, H))
        i += 1
    return psi


# **Compute Residual:**
# - Residual: $r_a=b_a-H_a\psi_a$

# In[3]:


def calculate_residual(psi, b, H):
    residual = b - matvec(psi, H)
    return residual


# **Restrict residual to coarse grid:**
# - Transfer residual to coarse grid by computing $r_{2a}=R_a^{2a}r_a$ 
# - Where $R_a^{2a}=\frac{1}{2}\left(P_{2h}^h\right)^T$, $P$ is the interpolation matrix where the original matrix is approximated by $H_{2a}=RH_aP$

# In[4]:


def restrict(residual):
    n = len(residual)
    residual_coarse = 0.5 * (residual[:-1:2] + residual[1::2])
    return residual_coarse


# **Coarse Correction:**
# - Solve for the coarse grid correction by solving $H_{2a}ℇ_{2a}=r_{2a}$, where $ℇ_{2a}$ is the coarse grid error.
#  - Using `spla.spsolve`

# In[5]:


def solve_coarse_grid(residual_coarse, H_coarse):
    return spla.spsolve(H_coarse, residual_coarse)


# **Interpolate back to fine grid:**
# - Interpolate the coarse grid error $ℇ_{2a}$ back to fine grid  $ℇ_a=P_{2a}^{a} ℇ_{2a}$ and add  $ℇ_a$ to $\psi_a$
#     - $\psi_a\gets\psi_a+ ℇ_a$
# - The weights for the interpolation matrix are:
#     - $(ℇ)_{2j}= (ℇ_{2a})_j$
#      
#     - $(ℇ)_{2j+1} = \frac{1}{2}\left((ℇ_{2a})_j+ (ℇ_{2a})_{j+1}\right)$

# In[6]:


def interpolate_error(e_coarse, n_fine):
    n_coarse = len(e_coarse)
    e_fine = np.zeros(n_fine)
    e_fine[::2] = e_coarse
    e_fine[1:-1:2] = 0.5 * (e_coarse[:-1] + e_coarse[1:])
    return e_fine


# **Post-Smoothing:**
# - Perform $k$ iterations of Jacobi method
# 
#     - Using `pre_smoothing` function.

# In[7]:


def post_smoothing(psi, b, H, num_it = 3):
    return pre_smoothing(psi, b, H, num_iterations = num_it)


# **Two-grid Method:**

# In[8]:


def two_grid_method(psi, b, H, iterations, k, tolerance=1e-3):
    n = len(psi)
    H_coarse = sp.diags([2, -1, -1], [0, -1, 1], shape=(n//2, n//2), format='csr')
    
    for i in range(iterations):
        #Pre-smoothing
        psi = pre_smoothing(psi, b, H, num_iterations = k)
        residual_pre = calculate_residual(psi, b, H)

        #Restriction
        residual_coarse = restrict(residual_pre)
        b_coarse = restrict(b)
        residual_restricted = calculate_residual(residual_coarse, b_coarse, H_coarse)

        #Coarse grid correction
        e_coarse = solve_coarse_grid(residual_coarse, H_coarse)
        residual_coarse_correction = calculate_residual(e_coarse, residual_coarse, H_coarse)

        #Interpolate back to fine grid
        e_fine = interpolate_error(e_coarse, n)
        psi += e_fine
        residual_corrected = calculate_residual(psi, b, H)

        #Post-smoothing
        psi = post_smoothing(psi, b, H, num_it = k)
        residual_post = calculate_residual(psi, b, H)

        norm_r = np.linalg.norm(residual_post)
        #print(f"Iteration {i}, Norm: {norm_r}\n")

        #Convergence check
        if norm_r < tolerance:
            print(f"Converged in {i+1} iterations")
            break
    return psi


#  - Convergence criteria is based on monitoring the norm of the residual.

# In[9]:


#Initalize psi
psi = np.zeros(n)

b = np.random.randn(n) #random rhs to see if two-grid method runs and converges

#Two-grid method parameters
k = 5
tol = 1e-8
max_iterations = 1000

#Run the Two-grid Method
psi = two_grid_method(psi, b, H, max_iterations, k, tolerance = tol)


# ### Analytical Solution
# 
# 
# Since we have a working two-grid method, we now need to test the accuracy by comparing our calculated solution to the analytical solution of the Schrödinger equation for a free particle in a box with $U(x)=0$. Also known as the "infinite potential well" problem.
# 
# The time-independent Schrödinger equation for a free particle in a box with mass $m$.
# 
# - $-\frac{\hbar^2}{2m}\frac{d^2 \psi(x)}{dx^2} = E\psi(x)$, 
# where
# $U(x) = \begin{cases} 0 & \text{if } 0 < x < L \\
# \infty & \text{otherwise}
# \end{cases}$
# 
# #### Boundary Conditions
# Since the potential is infinite outside the box, the wavefunction must be zero at the boundaries:
# 
# - $ \psi(0) = 0 $, $ \psi(L) = 0 $
# 
# #### Solution Inside the Box
# Inside the box $0 < x < L$, the potential $U(x) = 0$, so the Schrödinger equation simplifies to:
# $ \frac{d^2 \psi(x)}{dx^2} + \frac{2mE}{\hbar^2} \psi(x) = 0 $
# 
# Let $k^2 = \frac{2mE}{\hbar^2}$, then the equation becomes: $\frac{d^2 \psi(x)}{dx^2} + k^2 \psi(x) = 0$
# 
# The general solution to this differential equation is:
# $\psi(x) = A \sin(kx) + B \cos(kx)$
# 
# #### Applying Boundary Conditions
# At $ x = 0 $: $\psi(0) = A \sin(0) + B \cos(0) = 0$, which implies that $B = 0$
# - So the solution simplifies to: $\psi(x) = A \sin(kx)$
# 
# At $ x = L$: $\psi(L) = A \sin(kL) = 0$
# - For a non-trivial solution $(A \neq 0)$, we require: $\sin(kL) = 0$
#  - This implies: $kL = n\pi \rightarrow k = \frac{n\pi}{L}$, $\text{for } n = 1, 2, 3, \ldots$
#  
# #### Energy Levels
# Let $k = \frac{2mE}{\hbar^2}$, then $\left(\frac{n\pi}{L}\right)^2 = \frac{2mE}{\hbar^2}$. We can now define the allowed energy levels given this system as the following:
# 
# $\rightarrow E_n = \frac{n^2 \pi^2 \hbar^2}{2mL^2} \; \text{for } n = 1, 2, 3, \ldots$
# 
# #### Normalize Wavefunctions
# The wavefunctions are: $\psi_n(x) = A_n \sin\left(\frac{n\pi x}{L}\right)$. To normalize $\psi_n(x)$, we require: $\int_0^L |\psi_n(x)|^2 \, dx = 1$.
# 
# Therefore, $\int_0^L A_n^2 \sin^2\left(\frac{n\pi x}{L}\right) \, dx = 1$
# 
# Using the orthogonality and normalization properties of sine functions, we get: $A_n^2 \int_0^L \sin^2\left(\frac{n\pi x}{L}\right) \, dx = A_n^2 \frac{L}{2} = 1$
# 
# So $A_n = \sqrt{\frac{2}{L}}$ Therefore, the normalized wavefunctions for this system are given by: 
# - $\psi_n(x) = \sqrt{\frac{2}{L}} \sin\left(\frac{n\pi x}{L}\right)$
# 
# #### Summary
# For a free particle in a box with infinitely high potential walls at $x = 0$ and $x = L$:
# 1. The energy levels are:
# $E_n = \frac{n^2 \pi^2 \hbar^2}{2mL^2} = \frac{n^2 \pi^2}{2L^2} \quad \text{for } n = 1, 2, 3, \ldots$
# 2. The normalized wavefunctions are:
# $\psi_n(x) = \sqrt{\frac{2}{L}} \sin\left(\frac{n\pi x}{L}\right)$
# 
# These are the exact analytical solutions for the eigenvalues and eigenfunctions of the Schrödinger equation for a particle in a one-dimensional box with zero potential inside.
# 
# ### Comparison with Numerical Solution
# 
# Now that we have the analytical solution, we can set our right hand side ($b = E\psi$) using a discretized version of our wavefunction (eigenfunction) and the allowed energy levels (eigenvalues).
# 
# Our spacing was defined previously as $a = \frac{L}{n+1}$ where we will sample the known wavefuntion at grid points $i \frac{L}{n+1}$ for $i = 1, 2, ... , n $.

# In[10]:


#Length of box
L = 1.0

#First energy level
energy_level = 1

#Discretize the wavefunction
x = np.linspace(0, L, n + 2)[1:-1]  #Excludes boundaries, ensures 16 intervals for spacing
psi_exact = np.sqrt(2 / L) * np.sin(energy_level * np.pi * x / L)

#Compute the corresponding energy eigenvalue
E_exact = (energy_level * np.pi) ** 2

#Set right-hand side b to known solution
b = E_exact * psi_exact

#Implement two-grid method with rhs from analytical solution
#Initialize psi
psi = np.zeros(n)

#Two-grid method parameters
k = 5
tol = 1e-8
max_iterations = 1000

#Run the Two-grid Method
psi = two_grid_method(psi, b, H, max_iterations, k, tolerance=tol)


# In[11]:


#Normalize the computed psi
norm_exact = np.linalg.norm(psi_exact)
psi_exact_normalized = psi_exact/norm_exact
psi_normalized = psi * (1/ np.linalg.norm(psi))

#Unnormalized
print("Computed psi (before normalization):")
print(psi)

#Normalized psi
print("\nComputed psi (after normalization):")
print(psi_normalized)

#Analytical solution
print("Exact wavefunction psi:")
print(psi_exact_normalized)


# In[12]:


import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.plot(x, psi_exact_normalized, label='Analytical $\psi_1(x)$', linestyle='--', color='blue')
plt.plot(x, psi_normalized, label='Numerical $\psi_1(x)$', linestyle='-', color='red', alpha = 0.6)
plt.xlabel('x')
plt.ylabel('$\psi_1(x)$')
plt.title('Comparison of Numerical Solution to Analytical Solution')
plt.legend()
plt.show()


# In[ ]:





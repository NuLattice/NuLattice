"""
Provides useful constants to be used in the rest of the code as defined in the NLEFT papers
"""

# hbar*c only converts lattice spacings between MeV^-1 and fm, e.g., for densities; no energy
# depends on it. The CODATA value reproduces the spacings quoted by NLEFT, a = (100 MeV)^-1 = 1.97 fm
# and a = (150 MeV)^-1 = 1.32 fm (Lu et al., PLB 797, 134863 (2019)).
hbarc = 197.3269804  # MeV fm, CODATA (same as NuLattice.constants.hbarc)
mass  = 938.92
# g_A as in the NLEFT two-nucleon code for Elhatisari et al., PRL 119, 222505 (2017);
# the papers quote g_A = 1.29
g_A = 1.287
m_pi_0 = 134.98 # MeV
m_pi_c = 139.57 #MeV
f_pi = 92.2 #MeV

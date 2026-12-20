
# Fractional Heat Equation - Spectral Fractional Laplacian

How does the fractional order influence the diffusion process?

This repository illustrates the differences between classical and fractional diffusion through numerical simulations of the fractional heat equation in a two-dimensional periodic domain.

## Mathematical Model

We consider the fractional heat equation

```math
\frac{\partial u}{\partial t}
+(-\Delta_{\mathrm{per}})^s u=0,
\quad 0< s\leq 1.
```

with periodic boundary conditions on

```math
\Omega=(-10,10)\times(-10,10).
```

The initial condition is a smooth, compactly supported function given by

```math
u_0(x,y)=
\begin{cases}
\displaystyle\exp\left(1-\frac{1}{1-x^2-y^2}\right),
& x^2+y^2<1,\\
0,& \text{otherwise}.
\end{cases}
```

## Fractional Operator

The operator considered here is the spectral fractional Laplacian associated with periodic boundary conditions.

It is defined through its Fourier representation:

```math
\widehat{(-\Delta_{\mathrm{per}})^s u}(k)
=|k|^{2s}\widehat{u}(k),
\qquad k\in\frac{2\pi}{20}\mathbb{Z}^2.
```

For the zero Fourier mode, the multiplier is set to zero.

The case s = 1 corresponds to the classical Laplacian.

## Numerical Method

The equation is solved using a Fourier spectral method based on the Fast Fourier Transform (FFT).

The Fourier coefficients of the solution satisfy

```math
\frac{d\widehat{u}}{dt}(t,k)
+|k|^{2s}\widehat{u}(t,k)=0.
```

Hence, the solution is evaluated directly in Fourier space:

```math
\widehat{u}(t,k)
=e^{-t|k|^{2s}}\widehat{u}_0(k).
```

This approach provides the exact time evolution of the spatially discrete Fourier system, without introducing a time-stepping error.

### Simulation Parameters

| Parameter | Value |
|---|---|
| Spatial dimension | 2 |
| Domain | (-10,10) × (-10,10) |
| Boundary conditions | Periodic |
| Source term | f = 0 |
| Spatial grid | 256 × 256 |
| Fractional orders | 0.2, 0.4, 0.6, 0.8, 1.0 |
| Final time | T = 0.6 |

## Numerical Results

### Spatio-Temporal Evolution

![Fractional diffusion](results/fractional_heat_log_heatmaps.gif)

The simulations illustrate the influence of the fractional order on the diffusion process using a common logarithmic color scale.

### Comparison of Solution Profiles

![Solution profiles](results/fractional_heat_cross_sections.gif)

Comparison of the solution profiles along y = 0, highlighting the differences in spatial decay between classical and fractional diffusion.

## Numerical Validation

The implementation includes numerical checks of:

- Recovery of the initial condition.
- Conservation of mass.
- Decay of the discrete L² energy.
- Numerical positivity up to round-off errors.

## Reproducing the Simulations

### Python

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the script:

```bash
python fractional_heat_spectral.py
```

The generated figures and animations are saved in the `results` directory.

### MATLAB

Run the following command:

```matlab
fractional_heat_spectral.m
```

The figures and animations are saved in the `results_matlab` directory.

The Python implementation has been tested successfully. The MATLAB implementation has not yet been executed in MATLAB.

## Reference


## References

The operator considered in these simulations is the spectral
fractional Laplacian associated with periodic boundary conditions,
also known as the fractional Laplacian on the torus.

For a detailed study of this operator, see:

**L. Roncal and P. R. Stinga.**  
[Fractional Laplacian on the Torus](https://doi.org/10.1142/S0219199715500339).  
*Communications in Contemporary Mathematics*, 18(3), 2016.

For a broader overview of the different realizations of the
fractional Laplacian on bounded domains and their mathematical
properties, see our survey:

**M. Daoud and E.-H. Laamri.**  
[Fractional Laplacians: A Short Survey](https://doi.org/10.3934/dcdss.2021027).  
*Discrete and Continuous Dynamical Systems – S*, 15(1), 95–116, 2022.

## Author

**Maha Daoud**

[Personal Website](https://sites.google.com/view/mahadaoud/) |
[Simulation Gallery](https://sites.google.com/view/mahadaoud/simulation-gallery)

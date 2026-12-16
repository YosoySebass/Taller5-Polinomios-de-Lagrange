import matplotlib.pyplot as plt
import numpy as np


def lagrange(xs, ys, x):
    """Evalúa en x el polinomio de Lagrange que pasa por los puntos (xs[k], ys[k])."""
    n = len(xs)
    P = 0
    for k in range(n):
        L = 1
        for i in range(n):
            if i != k:
                L = L * (x - xs[i]) / (xs[k] - xs[i])
        P = P + ys[k] * L
    return P

verificacion = lagrange([1, 2, 3], [1, 2, 2], 2.5)
print(verificacion)

verificacionP2 = lagrange([1, 4, 9], [1, 2, 3], 2)
print(f"{verificacionP2:.6f}")

xs = np.array([1, 4, 9, 16])
resultado = abs(np.sqrt(2) - lagrange(xs, np.sqrt(xs), 2))
print(f"{resultado:.6f}")

xs = np.array([0, 1, 4, 9])
resultado2 = abs(np.sqrt(2) - lagrange(xs, np.sqrt(xs), 2))
print(f"{resultado2:.6f}")

xs = np.array([1, 2.25, 4])
resultado3 = abs(np.sqrt(2) - lagrange(xs, np.sqrt(xs), 2))
print(f"{resultado3:.6f}")

# --- PARTE C: GRÁFICA 1. POLINOMIOS BASE ---
nodos_base = np.array([1, 4, 9])
ys_base = np.sqrt(nodos_base)
x_graf1 = np.linspace(0, 10, 400)

L0_vals = lagrange(nodos_base, [1, 0, 0], x_graf1)
L1_vals = lagrange(nodos_base, [0, 1, 0], x_graf1)
L2_vals = lagrange(nodos_base, [0, 0, 1], x_graf1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(x_graf1, L0_vals, label=r"$L_0(x)$")
plt.plot(x_graf1, L1_vals, label=r"$L_1(x)$")
plt.plot(x_graf1, L2_vals, label=r"$L_2(x)$")
plt.scatter(nodos_base, [1, 1, 1], color="black", zorder=5, label="Valor 1 en su nodo")
plt.scatter(nodos_base, [0, 0, 0], color="gray", zorder=5, label="Valor 0 en otros nodos")
plt.title("Gráfica 1(a): Polinomios base L0, L1, L2")
plt.xlabel("x")
plt.ylabel("L_k(x)")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
P_quad = lagrange(nodos_base, ys_base, x_graf1)
P_recta = lagrange(np.array([1, 4]), np.array([1, 2]), x_graf1)
plt.plot(x_graf1, np.sqrt(x_graf1), label=r"$f(x) = \sqrt{x}$")
plt.plot(x_graf1, P_quad, "--", label="Polinomio Lagrange (1, 4, 9)")
plt.plot(x_graf1, P_recta, ":", label="Recta por (1, 1) y (4, 2)")
plt.scatter(nodos_base, ys_base, color="red", zorder=5, label="Datos (1, 1), (4, 2), (9, 3)")
plt.title(r"Gráfica 1(b): $\sqrt{x}$, Lagrange y recta")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# --- PARTE C: GRÁFICA 2. FENÓMENO DE RUNGE ---
def runge(x):
    return 1.0 / (1.0 + x**2)

x_runge = np.linspace(-5, 5, 1001)
f_runge = runge(x_runge)

plt.figure(figsize=(10, 6))
plt.plot(x_runge, f_runge, label=r"$f(x) = \frac{1}{1 + x^2}$", linewidth=2)

errores_equiesp = []
for n_grado in [4, 8, 12]:
    xs_eq = np.linspace(-5, 5, n_grado + 1)
    ys_eq = runge(xs_eq)
    P_eq = lagrange(xs_eq, ys_eq, x_runge)
    err_max = np.max(np.abs(f_runge - P_eq))
    errores_equiesp.append(err_max)
    plt.plot(x_runge, P_eq, label=f"Equiespaciados n={n_grado} (err máx={err_max:.4f})")
    plt.scatter(xs_eq, ys_eq, zorder=5, label=f"Nodos equiespaciados n={n_grado}")

n_cheb = 12
k_cheb = np.arange(n_cheb + 1)
xs_cheb = 5 * np.cos((2 * k_cheb + 1) * np.pi / (2 * (n_cheb + 1)))
ys_cheb = runge(xs_cheb)
P_cheb = lagrange(xs_cheb, ys_cheb, x_runge)
err_cheb = np.max(np.abs(f_runge - P_cheb))

plt.plot(x_runge, P_cheb, "--", linewidth=2, label=f"Chebyshev n={n_cheb} (err máx={err_cheb:.4f})")
plt.scatter(xs_cheb, ys_cheb, marker="x", zorder=6, label="Nodos Chebyshev n=12")

plt.ylim(-4, 2)
plt.title("Gráfica 2: Fenómeno de Runge y nodos de Chebyshev")
plt.xlabel("x")
plt.ylabel("y")
plt.legend(fontsize=8)
plt.grid(True)
plt.show()

print("Errores maximos equiespaciados (n = 4, 8, 12):")
for err_val in errores_equiesp:
    print(f"{err_val:.4f}")

print("Error maximo Chebyshev (n = 12):")
print(f"{err_cheb:.4f}")

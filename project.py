import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. ВИБІР БАГАТОКРОКОВОЇ СХЕМИ (НА3: неявна Адамса 3-го порядку)
# ============================================================

# Коефіцієнти ЛММ:

alpha = np.array([1.0, -1.0, 0.0])           # (1, -1, 0)
beta  = np.array([5.0/12.0, 8.0/12.0, -1.0/12.0])  # (5/12, 8/12, -1/12)


def P_b(rho: np.ndarray) -> np.ndarray:
    """Поліном P_b(ρ)."""
    return alpha[0] * rho**2 + alpha[1] * rho + alpha[2]

def P_g(rho: np.ndarray) -> np.ndarray:
    """Поліном P_g(ρ)."""
    return beta[0] * rho**2 + beta[1] * rho + beta[2]



def sigma(rho: np.ndarray) -> np.ndarray:
    """Дробово-раціональне відображення σ(ρ)."""
    return - P_g(rho) / P_b(rho)


# сітка по θ на [0, 2π]
theta = np.linspace(0.0, 2.0 * np.pi, 400)
rho = np.exp(1j * theta)           # ρ = e^{iθ}
sigma_vals = sigma(rho)            # σ(θ)
u = np.real(sigma_vals)            # u(θ)
v = np.imag(sigma_vals)            # v(θ)


print("Таблиця значень (фрагмент):")
print(f"{'θ (рад)':>10} | {'u(θ)':>12} | {'v(θ)':>12}")
print("-" * 40)
for th, uu, vv in list(zip(theta, u, v))[::20]:
    print(f"{th:10.4f} | {uu:12.6f} | {vv:12.6f}")

# Якщо потрібен повний вивід усіх точок, можна прибрати [::20].

# ============================================================
# 7. ГРАФІК ЗАЛЕЖНОСТІ v = f(u)
#    Це границя області абсолютної стійкості в площині σ.
# ============================================================

plt.figure(figsize=(6, 6))
plt.plot(u, v, linewidth=2)
plt.axhline(0, linewidth=0.8)
plt.axvline(0, linewidth=0.8)
plt.gca().set_aspect("equal", "box")
plt.xlabel("u(θ) = Re σ")
plt.ylabel("v(θ) = Im σ")
plt.title("Границя області абсолютної стійкості для схеми НА3")
plt.grid(True)
plt.show()

# ============================================================
# 8. ОБЛАСТЬ АБСОЛЮТНОЇ СТІЙКОСТІ
#    Внутрішня частина замкненої кривої σ(θ).
#    Нижче – допоміжна перевірка: чи стабільна схема для даного σ.
# ============================================================

def is_stable(sigma_val: complex) -> bool:
    """
    Перевірка стійкості для заданого σ = h λ.
    Розв'язуємо P_b(ρ) + σ P_g(ρ) = 0 і дивимось на |ρ|.
    """
    # коефіцієнти полінома по ρ: (alpha_0 + σ beta_0) ρ^2 + ...
    c2 = alpha[0] + sigma_val * beta[0]
    c1 = alpha[1] + sigma_val * beta[1]
    c0 = alpha[2] + sigma_val * beta[2]
    roots = np.roots([c2, c1, c0])
    return np.all(np.abs(roots) <= 1.0 + 1e-8)

# приклад: перевіряємо кілька точок на дійсній осі
test_sigmas = [0, -0.5, -1.0, -2.0, -3.0, 1.0]
print("\nПеревірка стійкості для окремих σ (на дійсній осі):")
for s in test_sigmas:
    print(f"σ = {s:5.2f} -> stable = {is_stable(s)}")



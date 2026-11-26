import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

class FitzhHughNagumo:
    def __init__(self, a=0.7, b=0.8, phi=0.08, init_state=[0.0, 0.0]):
        self.a = a
        self.b = b
        self.phi = phi

        self.init_state = init_state
        
        self.v_H_minus = -np.sqrt(1 - phi * b)
        self.v_H_plus = np.sqrt(1 - phi * b)

        self.I_H_minus = self.I_from_v(self.v_H_minus)
        self.I_H_plus = self.I_from_v(self.v_H_plus)

    def check_parameters_boundaries(self):
        assert self.phi * self.b < 1
        assert self.phi * (self.b**2) < 1

    def update_parameters(self, a=None, b=None, phi=None):
        if a is not None:
            self.a = a
        if b is not None:
            self.b = b
        if phi is not None:
            self.phi = phi

        self.v_H_minus = -np.sqrt(1 - self.phi * self.b)
        self.v_H_plus = np.sqrt(1 - self.phi * self.b)

        self.I_H_minus = self.I_from_v(self.v_H_minus)
        self.I_H_plus = self.I_from_v(self.v_H_plus)

    def fhn_system(self, t, state, I):
        v, w = state
        dv = v - (v**3)/3 - w + I
        dw = self.phi * (v + self.a - self.b * w)
        return [dv, dw]

    def get_equilibrium_points(self, I):
        roots = np.roots([1/3, 0, 1/self.b - 1, self.a/self.b - I])
        v_eq = roots[np.isreal(roots)].real[0]
        return v_eq, (v_eq + self.a) / self.b

    def I_from_v(self, v):
        return (v**3)/3 - v + (v + self.a)/self.b

    def canonical_I_values(self):        
        return [
            self.I_H_minus - 0.1, # wyraźnie poniżej progu bifurkacji
            self.I_H_minus-0.01, # krytyczne spowolnienie
            self.I_H_minus+0.00001, # odrobinę powyżej progu bifurkacyjnego - ewolucja w cykl graniczny
            self.I_H_minus + 0.3, # oscylacje relaksacyjne
            self.I_H_plus + 0.1 # silny prąd - blokada depolaryzacyjna
        ]

    def solve_system(self, t_span, t_eval, I_value, method='RK45', init_state=[0.0, 0.0], rtol=1e-8, atol=1e-10):
        return solve_ivp(
            self.fhn_system,
            t_span,
            init_state,
            args=(I_value,),
            t_eval=t_eval,
            method=method,
            rtol=rtol,
            atol=atol
        )

    def get_steady_state_behavior(self, fhn_solution):
        transient_cutoff = int(0.6 * len(fhn_solution.t))
        # _steady to docelowe zachowanie układu po odrzuceniu fazy przejściowej
        v_steady = fhn_solution.y[0][transient_cutoff:]
        t_steady = fhn_solution.t[transient_cutoff:]

        return v_steady, t_steady

    def plot_fhn_simulation(self, I_values, t_span, t_eval, init_state, titles=None, margin=0.1):
        '''
            Wygenerowane przez Gemini 4
        '''
        n_cols = len(I_values)
        fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 8.5), dpi=150, squeeze=False)
    
        fig.suptitle(
            "Symulacje dla a={:.1f}, b={:.1f}, phi={:.2f}".format(self.a, self.b, self.phi),
            fontsize=14,
            fontweight='bold'
        )
    
        for col, I_val in enumerate(I_values):
            ax_phase = axes[0, col]
            ax_time = axes[1, col]
    
            # Wyznaczenie punktu równowagi
            v_eq, w_eq = self.get_equilibrium_points(I_val)
    
            # Numeryczne rozwiązanie układu
            sol = self.solve_system(I_value=I_val, t_eval=t_eval, t_span=t_span)
    
            # Rysowanie wykresów
    
            # Dynamiczne granice wykresów fazowych i czasowych dla lepszego rysowania
            v_min = min(np.min(sol.y[0]), v_eq, -1.0)
            v_max = max(np.max(sol.y[0]), v_eq, 1.0)
            w_min = min(np.min(sol.y[1]), w_eq, -2/3 + I_val)
            w_max = max(np.max(sol.y[1]), w_eq, 2/3 + I_val)
    
            v_pad = max((v_max - v_min) * margin, 0.3)
            w_pad = max((w_max - w_min) * margin, 0.3)
    
            v_lim = (v_min - v_pad, v_max + v_pad)
            w_lim = (w_min - w_pad, w_max + w_pad)
    
            # Siatka pola kierunków i izoklin 
            v_grid = np.linspace(v_lim[0], v_lim[1], 300)
            V_mesh, W_mesh = np.meshgrid(
                np.linspace(v_lim[0], v_lim[1], 18),
                np.linspace(w_lim[0], w_lim[1], 18)
            )
    
            dV = V_mesh - (V_mesh**3)/3 - W_mesh + I_val
            dW = self.phi * (V_mesh + self.a - self.b * W_mesh)
            norm = np.hypot(dV, dW)
            norm[norm == 0] = 1.0
            ax_phase.quiver(V_mesh, W_mesh, dV/norm, dW/norm, alpha=0.25, color='gray', headwidth=3)
    
            # Izokliny zerowe oraz punkt równowagi
            ax_phase.plot(v_grid, v_grid - (v_grid**3)/3 + I_val, 'k-', lw=1.5, label=r'$\dot{v}=0$')
            ax_phase.plot(v_grid, (v_grid + self.a)/self.b, 'k--', lw=1.5, label=r'$\dot{w}=0$')
            ax_phase.plot(v_eq, w_eq, 'ko', markersize=6, zorder=6, label='Punkt równowagi')
    
            # Trajektorii fazowa i punkt startowy
            traj_color = '#1f77b4'
            ax_phase.plot(sol.y[0], sol.y[1], color=traj_color, lw=1.4,
                            label=f'IC: [{init_state[0]:.2f}, {init_state[1]:.2f}]')
            ax_phase.plot(init_state[0], init_state[1], marker='x', color=traj_color, markersize=7)
    
            # Przebiegi czasowe v(t) i w(t)
            ax_time.plot(sol.t, sol.y[0], color='#1f77b4', lw=1.4, label='v(t) - potencjał')
            ax_time.plot(sol.t, sol.y[1], color='#ff7f0e', lw=1.4, linestyle='--', label='w(t) - regeneracja')
    
            # Formatowanie kolumny
            col_title = titles[col] if (titles is not None and col < len(titles)) else f"I = {I_val:.4f}"
            ax_phase.set_title(col_title, fontsize=10, fontweight='bold')
            ax_phase.set_xlim(v_lim)
            ax_phase.set_ylim(w_lim)
            ax_phase.set_xlabel("Potencjał v")
            if col == 0:
                ax_phase.set_ylabel("Zmienna odzysku w")
                ax_phase.legend(fontsize=7.5, loc='upper left')
            ax_phase.grid(True, linestyle=':', alpha=0.5)
    
            ax_time.set_xlabel("Czas t")
            if col == 0:
                ax_time.set_ylabel("Wartość zmiennej")
                ax_time.legend(fontsize=8, loc='upper right')
            ax_time.grid(True, linestyle=':', alpha=0.5)
    
        plt.tight_layout()

    def compute_frequency_crossings(self, t, v, threshold):
        # Sprawdzenie, czy układ faktycznie oscyluje - odrzucenie szumu wokół punktu stałego
        if np.max(v) - np.min(v) < 1e-3:
            return [0.0, np.nan]
    
        # Wykrycie indeksów przejść przez próg
        crossings_idx = np.where((v[:-1] < threshold) & (v[1:] >= threshold))[0]
        if len(crossings_idx) < 2:
            return [0.0, np.nan]
    
        crossing_times = t[crossings_idx]
        avg_period = np.mean(np.diff(crossing_times))
        
        return [(1.0 / avg_period), avg_period]

    def plot_amplitude_diagram(self, I_span, v_min_list, v_max_list):
        plt.figure(figsize=(8, 5))
        plt.plot(I_span, v_max_list, 'b-', label='max v(t)')
        plt.plot(I_span, v_min_list, 'b--', label='min v(t)')
        plt.axvline(self.I_H_minus, color='r', linestyle=':', label=f'I_H^- = {self.I_H_minus:.3f}')
        plt.axvline(self.I_H_plus, color='r', linestyle=':', label=f'I_H^+ = {self.I_H_plus:.3f}')
        plt.xlabel("Prąd stymulacji I")
        plt.ylabel("Amplituda v")
        plt.title("Diagram bifurkacyjny (amplituda)")
        plt.grid(True, linestyle=':')
        plt.legend()
        plt.tight_layout()

    def plot_oscillation_frequency(self, I_span, freq_list):
        plt.figure(figsize=(8, 5))
        plt.plot(I_span, freq_list, 'g-o', markersize=3, label='Częstotliwość numeryczna')
        plt.axvline(self.I_H_minus, color='r', linestyle=':')
        plt.axvline(self.I_H_plus, color='r', linestyle=':')
        plt.xlabel("Prąd stymulacji I")
        plt.ylabel("Częstotliwość f [Hz]")
        plt.title("Zależność częstotliwości oscylacji od prądu I")
        plt.grid(True, linestyle=':')
        plt.legend()
        plt.tight_layout()

    def numerical_oscillation_period_approximation(self):
        omega_H = np.sqrt(self.phi * (1 - self.phi * (self.b**2)))
        period_theoretical = (2 * np.pi) / omega_H
        freq_theoretical = 1.0 / period_theoretical

        I_near_threshold = self.I_H_minus + 0.0005
        solution_on_threshold = self.solve_system(
            I_value=I_near_threshold,
            t_span=(0,2000),
            t_eval=np.linspace(0, 2000, 40000),
            init_state=[self.v_H_minus + 0.01, (self.v_H_minus + self.a) / self.b],
            rtol = 1e-11,
            atol=1e-13
        )

        # Docelowe przybliżone zachowanie w stanie ustalonym po odrzuceniu fazy przejściowej
        v_steady_tr = solution_on_threshold.y[0][int(0.5 * len(solution_on_threshold.t)):]
        t_steady_tr = solution_on_threshold.t[int(0.5 * len(solution_on_threshold.t)):]

        computed_freq, computed_period = self.compute_frequency_crossings(
            t_steady_tr, v_steady_tr, threshold=self.get_equilibrium_points(I_near_threshold)[0]
        )

        print(f"Częstość kątowa omega_H (teoria): {omega_H:.5f}")
        print(f"Teoretyczny okres oscylacji T_H:   {period_theoretical:.4f} s (f = {freq_theoretical:.5f} Hz)")
        print(f"Numeryczny okres blisko progu:     {computed_period:.4f} s (f = {computed_freq:.5f} Hz)")
        print(f"Błąd względny:                      {abs(computed_period - period_theoretical)/period_theoretical * 100:.2f}%")

    def I_pulse(self, t):
        # Impuls hiperpolaryzujący I = -0.6 w przedziale t in [50, 150]
        return -0.6 if 50.0 <= t <= 150.0 else 0.0

    def fhn_pulse(self, t, state):
        v, w = state
        I_val = self.I_pulse(t)
        return [v - (v**3)/3 - w + I_val, self.phi * (v + self.a - self.b * w)]

    def plot_anodal_break_oscillation(self):
        '''
            Wygenerowane przez Gemini 4
        '''
        v_eq, w_eq = self.get_equilibrium_points(I = 0)
        t_eval = np.linspace(0, 260, 5200)

        sol = solve_ivp(self.fhn_pulse, (0, 260), [v_eq, w_eq], t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-11)
        I_trace = np.array([self.I_pulse(ti) for ti in sol.t])

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=140)

        # Panel lewy: Przebieg czasowy v(t) oraz impuls stymulacji I(t)
        axes[0].plot(sol.t, sol.y[0], 'b-', lw=1.8, label='Potencjał błonowy v(t)')
        axes[0].plot(sol.t, I_trace, 'r--', lw=1.4, label='Prąd stymulacji I(t)')
        axes[0].axvspan(50, 150, color='red', alpha=0.08, label='Okres hamowania (I < 0)')
        axes[0].set_xlabel("Czas t")
        axes[0].set_ylabel("v(t), I(t)")
        axes[0].set_title("Anodal Break Excitation: impuls po wyłączeniu hamowania")
        axes[0].grid(True, linestyle=':', alpha=0.6)
        axes[0].legend(loc='upper right', fontsize=8.5)

        # Panel prawy: Płaszczyzna fazowa (v, w) dla dwóch położeń izokliny
        v_grid = np.linspace(-2.2, 2.2, 300)
        axes[1].plot(v_grid, v_grid - (v_grid**3)/3 + 0.0, 'k-', lw=1.5, label=r'Izoklina $\dot{v}=0$ ($I = 0$)')
        axes[1].plot(v_grid, v_grid - (v_grid**3)/3 - 0.6, 'r:', lw=1.5, label=r'Izoklina $\dot{v}=0$ ($I = -0.6$)')
        axes[1].plot(v_grid, (v_grid + self.a)/self.b, 'k--', lw=1.3, label=r'Izoklina $\dot{w}=0$')

        mask_before = sol.t <= 150.0
        mask_after = sol.t >= 150.0
        axes[1].plot(sol.y[0][mask_before], sol.y[1][mask_before], color='#d62728', lw=1.8, label='Faza hamowania (t ≤ 150)')
        axes[1].plot(sol.y[0][mask_after], sol.y[1][mask_after], color='#1f77b4', lw=1.8, label='Wyzwolenie impulsu (t > 150)')
        axes[1].plot(v_eq, w_eq, 'ko', markersize=6, zorder=6, label='Stan spoczynku (I = 0)')

        axes[1].set_xlim([-2.2, 2.2])
        axes[1].set_ylim([-1.3, 1.5])
        axes[1].set_xlabel("Potencjał błonowy v")
        axes[1].set_ylabel("Zmienna odzysku w")
        axes[1].set_title("Mechanizm geometryczny na płaszczyźnie fazowej")
        axes[1].grid(True, linestyle=':', alpha=0.6)
        axes[1].legend(loc='upper left', fontsize=8)

        plt.tight_layout()

    def plot_coherence_resonance(self, I):
        '''
            Wygenerowane przez Gemini 4
        '''
        sigmas = np.linspace(0.025, 0.35, 22)
        cvs = []
        for idx, s in enumerate(sigmas):
            t, v = self.run_em(sigma=s, I = I, T_max=12000, dt=0.05, seed=100 + idx)
            cut = int(500 / 0.05)
            t_st, v_st = t[cut:], v[cut:]
            crossings = np.where((v_st[:-1] < 0.5) & (v_st[1:] >= 0.5))[0]
            if len(crossings) >= 5:
                isis = np.diff(t_st[crossings])
                cvs.append(np.std(isis) / np.mean(isis))
            else:
                cvs.append(np.nan)

        fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=130)
        demo_sigmas = [(0.03, "Słaby szum (σ = 0.03) – rzadkie, przypadkowe impulsy"),
                    (0.10, "Optymalny szum (σ = 0.10) – rezonans koherencyjny (regularny rytm)"),
                    (0.32, "Silny szum (σ = 0.32) – chaotyczne wyładowania")]

        for ax, (s_val, title) in zip([axes[0, 0], axes[0, 1], axes[1, 0]], demo_sigmas):
            t, v = self.run_em(sigma=s_val, I=I,T_max=1200, dt=0.05, seed=7)
            mask = (t >= 200) & (t <= 900)
            ax.plot(t[mask], v[mask], lw=1.0, color='#1f77b4')
            ax.set_title(title, fontsize=10, fontweight='bold')
            ax.set_xlabel("Czas τ")
            ax.set_ylabel("Potencjał v(τ)")
            ax.set_ylim([-2.6, 2.6])
            ax.grid(True, linestyle=':', alpha=0.6)

        axes[1, 1].plot(sigmas, cvs, 'o-', color='#d62728', lw=1.8, markersize=5)
        axes[1, 1].set_title("Współczynnik zmienności CV(σ) – minimum przy σ ≈ 0.10", fontsize=10, fontweight='bold')
        axes[1, 1].set_xlabel("Amplituda szumu σ")
        axes[1, 1].set_ylabel("CV = std(ISI) / mean(ISI)")
        axes[1, 1].grid(True, linestyle=':', alpha=0.6)

        plt.tight_layout()

    # Euler-Maruyama
    def run_em(self, sigma, I, T_max=10000, dt=0.05, seed=42):
        '''
            Wygenerowane przez Gemini 4
        '''
        rng = np.random.default_rng(seed)
        n_steps = int(T_max / dt)
        v = np.empty(n_steps)
        w = np.empty(n_steps)
        v[0], w[0] = -1.0, -0.37
        noise = rng.standard_normal(n_steps) * sigma * np.sqrt(dt)
        for i in range(n_steps - 1):
            vi, wi = v[i], w[i]
            v[i+1] = vi + (vi - (vi**3)/3.0 - wi + I) * dt + noise[i]
            w[i+1] = wi + self.phi * (vi + self.a - self.b * wi) * dt
        t = np.arange(n_steps) * dt
        return t, v
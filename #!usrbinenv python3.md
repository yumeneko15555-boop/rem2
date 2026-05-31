# #!/usr/bin/env python3  
# -*- coding: utf-8 -*-  
"""  
動的再構成型液体光電融合プロセッサ  
自己最適化リアルタイム制御システム  
（完全MZI + 完全ヤコビアン + EKF + Actor-Critic + 報酬最適化版）  
"""  
  
import numpy as np  
import torch  
import torch.nn as nn  
import torch.optim as optim  
  
  
# ──────────────────────────────────────────────  
#  物理デバイス層：光集積回路モデル（完全MZI対応）  
# ──────────────────────────────────────────────  
  
class RealMZI:  
    """  
    2×2 Mach–Zehnder Interferometer (MZI)  
    mode="simple": 既存の簡略モデル（1段カプラ + 片腕位相）  
    mode="full"  : 完全MZI（2段カプラ + 片腕位相）  
    """  
  
    __slots__ = ("theta", "phi", "loss_factor", "mode")  
  
    def __init__(  
        self,  
        theta: float = np.pi / 2,  
        phi: float = 0.0,  
        loss_db: float = 0.4,  
        mode: str = "simple",  
    ):  
        self.theta = float(theta)  
        self.phi = float(phi)  
        # dB → 振幅スケール（20log10）  
        self.loss_factor = 10.0 ** (-loss_db / 20.0)  
        self.mode = mode  
  
    def _coupler(self, t: float) -> np.ndarray:  
        c = np.cos(t * 0.5)  
        s = np.sin(t * 0.5)  
        j = 1j  
        return np.array([[c, -j * s], [-j * s, c]], dtype=complex)  
  
    def _coupler_dtheta(self, t: float) -> np.ndarray:  
        dc = -0.5 * np.sin(t * 0.5)  
        ds = 0.5 * np.cos(t * 0.5)  
        j = 1j  
        return np.array([[dc, -j * ds], [-j * ds, dc]], dtype=complex)  
  
    def propagate_2x2(  
        self,  
        vec_2d: np.ndarray,  
        theta_drift: float = 0.0,  
        phi_drift: float = 0.0,  
    ) -> np.ndarray:  
        """  
        2ポート入力電界 vec_2d を MZI を通して伝播させる（電界のみ）。  
        """  
        t = self.theta + theta_drift  
        p = self.phi + phi_drift  
  
        if self.mode == "simple":  
            # 既存モデル：1段カプラ + 片腕位相  
            c = np.cos(t * 0.5)  
            s = np.sin(t * 0.5)  
            j = 1j  
  
            v0, v1 = vec_2d[0], vec_2d[1]  
            o0 = c * v0 - j * s * v1  
            o1 = -j * s * v0 + c * v1  
  
            phase = np.exp(1j * p)  
            o0 *= phase  
  
            return self.loss_factor * np.array([o0, o1], dtype=complex)  
  
        # 完全MZI：C → P → C  
        C = self._coupler(t)  
        P = np.array([[np.exp(1j * p), 0], [0, 1]], dtype=complex)  
        out = C @ (P @ (C @ vec_2d))  
        return self.loss_factor * out  
  
    def propagate_2x2_with_jacobian(  
        self,  
        vec_2d: np.ndarray,  
        theta_drift: float = 0.0,  
        phi_drift: float = 0.0,  
    ):  
        """  
        電界と θ, φ に関する偏微分（解析ヤコビアン）を返す。  
        mode="simple": 既存の簡略ヤコビアン  
        mode="full"  : 完全MZIのヤコビアン  
        """  
        t = self.theta + theta_drift  
        p = self.phi + phi_drift  
  
        if self.mode == "simple":  
            c = np.cos(t * 0.5)  
            s = np.sin(t * 0.5)  
            dc = -0.5 * s  
            ds = 0.5 * c  
  
            v0, v1 = vec_2d[0], vec_2d[1]  
            j = 1j  
  
            o0 = c * v0 - j * s * v1  
            o1 = -j * s * v0 + c * v1  
  
            phase = np.exp(1j * p)  
            o0 *= phase  
  
            # θ に関する偏微分  
            do0_dt = (dc * v0 - j * ds * v1) * phase  
            do1_dt = (-j * ds * v0 + dc * v1)  
  
            # φ に関する偏微分（位相のみ）  
            do0_dp = 1j * o0  
            do1_dp = 0.0 + 0.0j  
  
            L = self.loss_factor  
            o0 *= L  
            o1 *= L  
            do0_dt *= L  
            do1_dt *= L  
            do0_dp *= L  
  
            field = np.array([o0, o1], dtype=complex)  
            jac_theta = np.array([do0_dt, do1_dt], dtype=complex)  
            jac_phi = np.array([do0_dp, 0.0 + 0.0j], dtype=complex)  
  
            return field, jac_theta, jac_phi  
  
        # 完全MZI：C → P → C  
        C = self._coupler(t)  
        dC = self._coupler_dtheta(t)  
        P = np.array([[np.exp(1j * p), 0], [0, 1]], dtype=complex)  
        dP = np.array([[1j * np.exp(1j * p), 0], [0, 0]], dtype=complex)  
  
        # 出力  
        out = C @ (P @ (C @ vec_2d))  
  
        # θ 微分：dC * P * C + C * P * dC  
        d_out_dt = dC @ (P @ (C @ vec_2d)) + C @ (P @ (dC @ vec_2d))  
  
        # φ 微分：C * dP * C  
        d_out_dp = C @ (dP @ (C @ vec_2d))  
  
        L = self.loss_factor  
        field = out * L  
        jac_theta = d_out_dt * L  
        jac_phi = d_out_dp * L  
  
        return field, jac_theta, jac_phi  
  
  
class RealizedHardwareCircuit:  
    """  
    中間導波路にタップPDを埋め込んだ4ポート光集積回路モデル。  
    MZI2 の φ に液体状態を加算するモデル。  
    """  
  
    __slots__ = (  
        "mzi0",  
        "mzi1",  
        "mzi2",  
        "tap_ratio",  
        "signal_ratio",  
        "signal_amp_scale",  
    )  
  
    def __init__(self, use_standard_phase: bool = False):  
        if use_standard_phase:  
            self.mzi0 = RealMZI(np.pi / 2, 0.0, loss_db=0.0, mode="simple")  
            self.mzi1 = RealMZI(np.pi / 3, 0.0, loss_db=0.0, mode="simple")  
            self.mzi2 = RealMZI(np.pi / 4, 0.0, loss_db=0.0, mode="full")  
        else:  
            self.mzi0 = RealMZI(np.pi / 2, 0.2, loss_db=0.4, mode="simple")  
            self.mzi1 = RealMZI(np.pi / 3, -0.1, loss_db=0.4, mode="simple")  
            self.mzi2 = RealMZI(np.pi / 4, 0.5, loss_db=0.4, mode="full")  
  
        self.tap_ratio = 0.05  
        self.signal_ratio = 1.0 - self.tap_ratio  
        self.signal_amp_scale = np.sqrt(self.signal_ratio)  
  
    def propagate_with_monitors(  
        self,  
        input_field: np.ndarray,  
        drift_vector: np.ndarray,  
        fluid_phase_offset: float = 0.0,  
    ) -> tuple[np.ndarray, np.ndarray]:  
        """  
        光場をチップ内で伝播させ、タップPDと出力パワーを返す。  
        fluid_phase_offset は MZI2 の φ に加算される。  
        """  
        n0_t, n0_p, n1_t, n1_p, n2_t, n2_p = drift_vector  
  
        out_01 = self.mzi0.propagate_2x2(input_field[0:2], n0_t, n0_p)  
        out_23 = self.mzi1.propagate_2x2(input_field[2:4], n1_t, n1_p)  
  
        tap_ratio = self.tap_ratio  
        monitor_p0 = (np.abs(out_01[0]) ** 2) * tap_ratio  
        monitor_p1 = (np.abs(out_01[1]) ** 2) * tap_ratio  
        monitor_p2 = (np.abs(out_23[0]) ** 2) * tap_ratio  
        monitor_p3 = (np.abs(out_23[1]) ** 2) * tap_ratio  
  
        s_scale = self.signal_amp_scale  
        mid_field = np.array(  
            [out_01[0] * s_scale, out_01[1] * s_scale,  
             out_23[0] * s_scale, out_23[1] * s_scale],  
            dtype=complex,  
        )  
  
        vec_12 = np.array([mid_field[1], mid_field[2]], dtype=complex)  
  
        # 液体状態は MZI2 の φ に加算  
        n2_p_eff = n2_p + fluid_phase_offset  
        out_12 = self.mzi2.propagate_2x2(vec_12, n2_t, n2_p_eff)  
  
        final_field = np.array(  
            [mid_field[0], out_12[0], out_12[1], mid_field[3]],  
            dtype=complex,  
        )  
        final_power = np.abs(final_field) ** 2  
  
        observation_vector = np.array(  
            [  
                monitor_p0,  
                monitor_p1,  
                monitor_p2,  
                monitor_p3,  
                final_power[0],  
                final_power[1],  
                final_power[2],  
                final_power[3],  
            ],  
            dtype=float,  
        )  
        return final_field, observation_vector  
  
    def propagate_with_monitors_and_jacobian(  
        self,  
        input_field: np.ndarray,  
        drift_vector: np.ndarray,  
        fluid_phase_offset: float = 0.0,  
    ):  
        """  
        観測ベクトル z (8) と、ドリフト6成分＋fluid_stateに対するヤコビアン (8×7) を返す。  
        fluid_state は MZI2 の φ に加算されるので、φ に対するヤコビアンを流用。  
        """  
        n0_t, n0_p, n1_t, n1_p, n2_t, n2_p = drift_vector  
  
        def dP(E, dE):  
            return 2.0 * np.real(np.conj(E) * dE)  
  
        # 1) mzi0  
        f01, j01_t, j01_p = self.mzi0.propagate_2x2_with_jacobian(  
            input_field[0:2], n0_t, n0_p  
        )  
        # 2) mzi1  
        f23, j23_t, j23_p = self.mzi1.propagate_2x2_with_jacobian(  
            input_field[2:4], n1_t, n1_p  
        )  
  
        tap = self.tap_ratio  
        s_scale = self.signal_amp_scale  
  
        J = np.zeros((8, 7), dtype=float)  
  
        # タップ PD  
        P0 = np.abs(f01[0]) ** 2 * tap  
        J[0, 0] = dP(f01[0], j01_t[0]) * tap  
        J[0, 1] = dP(f01[0], j01_p[0]) * tap  
  
        P1 = np.abs(f01[1]) ** 2 * tap  
        J[1, 0] = dP(f01[1], j01_t[1]) * tap  
        J[1, 1] = dP(f01[1], j01_p[1]) * tap  
  
        P2 = np.abs(f23[0]) ** 2 * tap  
        J[2, 2] = dP(f23[0], j23_t[0]) * tap  
        J[2, 3] = dP(f23[0], j23_p[0]) * tap  
  
        P3 = np.abs(f23[1]) ** 2 * tap  
        J[3, 2] = dP(f23[1], j23_t[1]) * tap  
        J[3, 3] = dP(f23[1], j23_p[1]) * tap  
  
        # 中央 MZI2  
        mid = np.array([f01[1] * s_scale, f23[0] * s_scale], dtype=complex)  
        f12, j12_t, j12_p = self.mzi2.propagate_2x2_with_jacobian(  
            mid, n2_t, n2_p + fluid_phase_offset  
        )  
        j12_fluid = j12_p.copy()  
  
        final = np.array(  
            [  
                f01[0] * s_scale,  
                f12[0],  
                f12[1],  
                f23[1] * s_scale,  
            ],  
            dtype=complex,  
        )  
  
        # 出力ポート  
        J[4, 0] = dP(f01[0], j01_t[0]) * s_scale ** 2  
        J[4, 1] = dP(f01[0], j01_p[0]) * s_scale ** 2  
  
        J[5, 4] = dP(f12[0], j12_t[0])  
        J[5, 5] = dP(f12[0], j12_p[0])  
        J[5, 6] = dP(f12[0], j12_fluid[0])  
  
        J[6, 4] = dP(f12[1], j12_t[1])  
        J[6, 5] = dP(f12[1], j12_p[1])  
        J[6, 6] = dP(f12[1], j12_fluid[1])  
  
        J[7, 2] = dP(f23[1], j23_t[1]) * s_scale ** 2  
        J[7, 3] = dP(f23[1], j23_p[1]) * s_scale ** 2  
  
        observation = np.array(  
            [  
                P0,  
                P1,  
                P2,  
                P3,  
                np.abs(final[0]) ** 2,  
                np.abs(final[1]) ** 2,  
                np.abs(final[2]) ** 2,  
                np.abs(final[3]) ** 2,  
            ],  
            dtype=float,  
        )  
        return observation, J  
  
  
# ──────────────────────────────────────────────  
#  制御アルゴリズム層：拡張カルマンフィルタ（EKF, 観測スケーリング＋安定化版）  
# ──────────────────────────────────────────────  
  
class RobustIndustrialEKF:  
    """  
    産業運用を意識した拡張カルマンフィルタ（EKF）。  
    状態 x: [n0_t, n0_p, n1_t, n1_p, n2_t, n2_p, fluid_state]  
    観測はスケーリングしてから EKF に投入する。  
    """  
  
    DRIFT_CLIP = np.pi / 2  
    PD_NOISE_STD = 0.002  # 元の PD ノイズ標準偏差（参考用）  
  
    __slots__ = (  
        "dim",  
        "obs_dim",  
        "x",  
        "P",  
        "Q",  
        "R_base",  
        "S_EPS_BASE",  
        "health_flag",  
        "residual_history",  
        "no_signal_counter",  
        "MAX_STATE_STEP",  
        "MAX_S_COND",  
        "fluid_alpha",  
        "obs_scale",  
    )  
  
    def __init__(self):  
        self.dim = 7  
        self.obs_dim = 8  
  
        self.x = np.zeros(self.dim)  
        self.P = np.eye(self.dim) * 0.05  
  
        self.Q = np.eye(self.dim) * 2.25e-4  
  
        # 観測スケーリング（経験的に調整する）  
        self.obs_scale = np.array(  
            [20.0, 20.0, 20.0, 20.0,   # taps  
             5.0, 5.0, 5.0, 5.0],      # outputs  
            dtype=float,  
        )  
  
        # 正規化後の観測ノイズ共分散（ほぼ単位行列）  
        self.R_base = np.eye(self.obs_dim) * 1.0  
  
        self.S_EPS_BASE = 1e-6  
  
        self.health_flag = 1.0  
        self.residual_history: list[float] = []  
        self.no_signal_counter = 0  
  
        self.MAX_STATE_STEP = 0.05  
        self.MAX_S_COND = 1e10  # 使わないが残しておく  
  
        # 液体状態の1次遅れモデル係数  
        self.fluid_alpha = 0.05  
  
    def _update_health_by_residual(self, innovation: np.ndarray) -> None:  
        res_norm = float(np.linalg.norm(innovation))  
        self.residual_history.append(res_norm)  
        if len(self.residual_history) > 200:  
            self.residual_history.pop(0)  
        avg_res = float(np.mean(self.residual_history))  
        self.health_flag = 0.0 if avg_res > 0.1 else 1.0  
  
    def _predict_observation_and_jacobian(  
        self,  
        x_state: np.ndarray,  
        input_field: np.ndarray,  
        circuit: RealizedHardwareCircuit,  
    ):  
        """  
        生の観測 z_raw, J_raw を取得し、観測スケーリングを適用した  
        z_scaled, H_scaled を返す。  
        """  
        fluid_state = x_state[6]  
        z_raw, J_raw = circuit.propagate_with_monitors_and_jacobian(  
            input_field, x_state[0:6], fluid_phase_offset=fluid_state  
        )  
  
        # 観測スケーリング  
        z_scaled = z_raw * self.obs_scale  
  
        H = np.zeros((self.obs_dim, self.dim))  
        H[:, 0:6] = J_raw[:, 0:6]  
        H[:, 6] = J_raw[:, 6]  
  
        # 行方向にスケーリング  
        H_scaled = H * self.obs_scale[:, None]  
  
        return z_scaled, H_scaled  
  
    def update_hardware_loop(  
        self,  
        z_hardware_pd: np.ndarray,  
        input_field: np.ndarray,  
        circuit: RealizedHardwareCircuit,  
        fluid_cmd: float,  
    ) -> np.ndarray:  
        """  
        観測スケーリング＋Choleskyベースの安定化を入れた EKF 更新。  
        fluid_cmd は「目標液体位相」（絶対値）として扱う。  
        """  
        input_power = float(np.sum(np.abs(input_field) ** 2))  
  
        if input_power < 1e-4:  
            self.P = self.P + 0.1 * self.Q  
            self.no_signal_counter += 1  
            if self.no_signal_counter > 1000:  
                self.health_flag = 0.0  
            return self.x.copy()  
  
        self.no_signal_counter = 0  
  
        # 1) 予測ステップ：ランダムウォーク + 液体状態の1次遅れ  
        x_pred = self.x.copy()  
        x_pred[6] += self.fluid_alpha * (fluid_cmd - x_pred[6])  
        x_pred[6] = float(np.clip(x_pred[6], -self.DRIFT_CLIP, self.DRIFT_CLIP))  
  
        P_pred = self.P + self.Q  
  
        # 2) 観測予測（スケーリング込み）  
        z_pred_scaled, H_scaled = self._predict_observation_and_jacobian(  
            x_pred, input_field, circuit  
        )  
  
        # 3) 実測値にも同じスケーリングを適用  
        z_meas_scaled = z_hardware_pd * self.obs_scale  
  
        # 4) イノベーション  
        y = z_meas_scaled - z_pred_scaled  
  
        # 5) 残差ベースで health 更新  
        self._update_health_by_residual(y)  
        health = self.health_flag  
  
        # 6) R の有効値（health が悪いときは観測をあまり信用しない）  
        r_scale = 1.0 + 2.0 * (1.0 - health)  # health=1 →1.0, health=0 →3.0  
        R_eff = self.R_base * r_scale  
  
        # 7) S = H P H^T + R  
        S = H_scaled @ (P_pred @ H_scaled.T) + R_eff  
  
        # 8) Cholesky ベースの安定な解法  
        S += np.eye(self.obs_dim) * self.S_EPS_BASE  
        try:  
            L = np.linalg.cholesky(S)  
        except np.linalg.LinAlgError:  
            S += np.eye(self.obs_dim) * 1e-4  
            try:  
                L = np.linalg.cholesky(S)  
            except np.linalg.LinAlgError:  
                # 今回は更新を諦めて P だけ少し膨らませる  
                self.P = P_pred + np.eye(self.dim) * 1e-3  
                self.x = x_pred  
                self.health_flag = 0.0  
                return self.x.copy()  
  
        def solve_S(vec):  
            v = np.linalg.solve(L, vec)  
            return np.linalg.solve(L.T, v)  
  
        # 9) カルマンゲイン K = P H^T S^{-1}  
        PHt = P_pred @ H_scaled.T  
        S_inv_PHt = solve_S(PHt)  # (obs_dim, dim)  
        K = S_inv_PHt.T           # (dim, obs_dim)  
  
        # 10) 状態更新  
        dx = K @ y  
        norm_dx = float(np.linalg.norm(dx))  
        if norm_dx > self.MAX_STATE_STEP:  
            dx *= self.MAX_STATE_STEP / (norm_dx + 1e-9)  
  
        x_new = x_pred + dx  
        x_new = np.clip(x_new, -self.DRIFT_CLIP, self.DRIFT_CLIP)  
  
        # 11) 共分散更新（Joseph 形式）  
        I = np.eye(self.dim)  
        I_KH = I - (K @ H_scaled)  
        P_new = I_KH @ (P_pred @ I_KH.T) + K @ (R_eff @ K.T)  
  
        self.x = x_new  
        self.P = P_new  
  
        return self.x.copy()  
  
  
# ──────────────────────────────────────────────  
#  評価関数  
# ──────────────────────────────────────────────  
  
def calculate_nmse(target: np.ndarray, estimate: np.ndarray) -> float:  
    diff = target - estimate  
    num = float(np.mean(diff * diff))  
    den = float(np.mean(target * target) + 1e-12)  
    return num / den  
  
  
# ──────────────────────────────────────────────  
#  RL エージェント層：Actor-Critic（policy 修正版）  
# ──────────────────────────────────────────────  
  
class ActorNet(nn.Module):  
    def __init__(self, obs_dim: int, act_dim: int = 7, hidden_dim: int = 128):  
        super().__init__()  
        self.net = nn.Sequential(  
            nn.Linear(obs_dim, hidden_dim),  
            nn.ReLU(),  
            nn.Linear(hidden_dim, hidden_dim),  
            nn.ReLU(),  
            nn.Linear(hidden_dim, act_dim),  
        )  
        self.tanh = nn.Tanh()  
  
    def forward(self, obs: torch.Tensor) -> torch.Tensor:  
        x = self.net(obs)  
        return self.tanh(x)  
  
  
class CriticNet(nn.Module):  
    def __init__(self, obs_dim: int, hidden_dim: int = 128):  
        super().__init__()  
        self.net = nn.Sequential(  
            nn.Linear(obs_dim, hidden_dim),  
            nn.ReLU(),  
            nn.Linear(hidden_dim, hidden_dim),  
            nn.ReLU(),  
            nn.Linear(hidden_dim, 1),  
        )  
  
    def forward(self, obs: torch.Tensor) -> torch.Tensor:  
        return self.net(obs)  
  
  
class ActorCriticAgent:  
    """  
    観測：EKF 状態 (7) + PD 観測 (8) = 15 次元  
    アクション：7 次元（各 MZI の θ, φ 制御入力 + 液体制御コマンド）  
    """  
  
    def __init__(  
        self,  
        obs_dim: int = 15,  
        act_dim: int = 7,  
        actor_lr: float = 1e-4,  
        critic_lr: float = 5e-4,  
        gamma: float = 0.99,  
        action_scale: float = 0.05,  
        exploration_std: float = 0.05,  
        device: str = "cpu",  
    ):  
        self.device = torch.device(device)  
        self.obs_dim = obs_dim  
        self.act_dim = act_dim  
        self.gamma = gamma  
        self.action_scale = action_scale  
        self.exploration_std = exploration_std  
  
        self.actor = ActorNet(obs_dim, act_dim).to(self.device)  
        self.critic = CriticNet(obs_dim).to(self.device)  
  
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr)  
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr)  
  
        self.log_probs = []  
        self.values = []  
        self.rewards = []  
        self.dones = []  
  
    @staticmethod  
    def build_observation(ekf: RobustIndustrialEKF, z: np.ndarray) -> np.ndarray:  
        return np.concatenate([ekf.x.astype(np.float32), z.astype(np.float32)], axis=0)  
  
    def select_action(self, obs_np: np.ndarray):  
        """  
        正しい確率的 policy:  
        μ = actor(obs) * action_scale  
        a ~ Normal(μ, exploration_std)  
        """  
        obs = torch.from_numpy(obs_np).float().to(self.device).unsqueeze(0)  
  
        raw_mu = self.actor(obs)                 # [-1,1]  
        mu = raw_mu * self.action_scale          # 物理スケールに合わせる  
  
        dist = torch.distributions.Normal(mu, self.exploration_std)  
        sampled_action = dist.rsample()  
        log_prob = dist.log_prob(sampled_action).sum(dim=-1)  
  
        value = self.critic(obs)  
  
        action_np = sampled_action.detach().cpu().numpy().reshape(-1)  
        return action_np, log_prob.squeeze(0), value.squeeze(0)  
  
    def store_transition(self, log_prob, value, reward, done):  
        self.log_probs.append(log_prob)  
        self.values.append(value)  
        self.rewards.append(torch.tensor([reward], dtype=torch.float32, device=self.device))  
        self.dones.append(done)  
  
    def update(self):  
        if len(self.rewards) == 0:  
            return  
  
        log_probs = torch.stack(self.log_probs)  
        values = torch.stack(self.values).squeeze(-1)  
        rewards = torch.stack(self.rewards).squeeze(-1)  
        dones = torch.tensor(self.dones, dtype=torch.float32, device=self.device)  
  
        returns = []  
        G = 0.0  
        for r, d in zip(reversed(rewards), reversed(dones)):  
            G = r + self.gamma * G * (1.0 - d)  
            returns.insert(0, G)  
        returns = torch.stack(returns)  
  
        advantages = returns - values.detach()  
  
        actor_loss = -(log_probs * advantages).mean()  
        critic_loss = nn.functional.mse_loss(values, returns)  
        loss = actor_loss + 0.5 * critic_loss  
  
        self.actor_opt.zero_grad()  
        self.critic_opt.zero_grad()  
        loss.backward()  
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)  
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)  
        self.actor_opt.step()  
        self.critic_opt.step()  
  
        self.log_probs.clear()  
        self.values.clear()  
        self.rewards.clear()  
        self.dones.clear()  
  
  
# ──────────────────────────────────────────────  
#  自己最適化 RL 環境：EKF + RL + 光回路 + 液体状態  
# ──────────────────────────────────────────────  
  
class OpticalRLControlEnv:  
    """  
    - physical_chip: 実機チップモデル  
    - ideal_chip   : 理想チップ（ターゲット出力）  
    - EKF          : ドリフト + 液体状態推定  
    - RL           : EKF 推定値に対する物理制御入力を学習  
  
    実機指向の最適化：  
    - 1エピソード内で入力光を固定  
    - 液体コマンドは絶対値（積分しない）  
    """  
  
    def __init__(  
        self,  
        num_steps_per_episode: int = 200,  
        drift_std: float = 0.015,  
        seed: int = 0,  
    ):  
        self.num_steps = num_steps_per_episode  
        self.drift_std = drift_std  
        self.rng = np.random.RandomState(seed)  
  
        self.physical_chip = RealizedHardwareCircuit(use_standard_phase=False)  
        self.ideal_chip = RealizedHardwareCircuit(use_standard_phase=True)  
        self.ekf = RobustIndustrialEKF()  
  
        self.DRIFT_CLIP = np.pi / 2  
        self.pd_noise_std = RobustIndustrialEKF.PD_NOISE_STD  
  
        self.DSP_GAIN_PER_PORT = np.array(  
            [  
                10.0 ** (0.4 / 20.0),  
                10.0 ** (0.8 / 20.0),  
                10.0 ** (0.8 / 20.0),  
                10.0 ** (0.4 / 20.0),  
            ],  
            dtype=float,  
        )  
  
        self.step_idx = 0  
        self.actual_fluid_drift = np.zeros(6, dtype=float)  
        self.input_field = np.zeros(4, dtype=complex)  
        self.target_power = np.zeros(4, dtype=float)  
        self.target_tap_power = np.zeros(4, dtype=float)  
  
        # 液体状態（1次遅れ系）  
        self.fluid_state = 0.0  
        self.fluid_cmd = 0.0  
        self.fluid_drift_std = 0.003  
        self.FLUID_CLIP = np.pi / 2  
        self.fluid_alpha = 0.05  
  
        # 前回アクション（Δu 用）  
        self.prev_action = np.zeros(7, dtype=float)  
  
        # 制御ゲイン（物理ドリフトに対する制御の寄与）  
        self.CONTROL_GAIN = 1.0  
  
    def _sample_input_field(self):  
        amp = self.rng.uniform(0.3, 1.0, 4)  
        phase = self.rng.uniform(0.0, 2 * np.pi, 4)  
        raw_in = amp * np.exp(1j * phase)  
        self.input_field = raw_in / np.max(np.abs(raw_in))  
  
    def _update_target_power(self):  
        ideal_field, ideal_obs = self.ideal_chip.propagate_with_monitors(  
            self.input_field, np.zeros(6), fluid_phase_offset=0.0  
        )  
        self.target_power = np.abs(ideal_field) ** 2  
        self.target_tap_power = ideal_obs[0:4].copy()  
  
    def reset(self):  
        self.step_idx = 0  
        self.actual_fluid_drift[:] = 0.0  
        self.fluid_state = 0.0  
        self.fluid_cmd = 0.0  
        self.prev_action[:] = 0.0  
        self.ekf = RobustIndustrialEKF()  
  
        # 1エピソード内で固定する入力光をサンプル  
        self._sample_input_field()  
        self._update_target_power()  
  
        _, z_raw_obs = self.physical_chip.propagate_with_monitors(  
            self.input_field,  
            self.actual_fluid_drift,  
            fluid_phase_offset=self.fluid_state,  
        )  
        z_raw_obs = np.maximum(  
            0.0, z_raw_obs + self.rng.normal(0.0, self.pd_noise_std, 8)  
        )  
  
        _ = self.ekf.update_hardware_loop(  
            z_raw_obs, self.input_field, self.physical_chip, self.fluid_cmd  
        )  
  
        obs = ActorCriticAgent.build_observation(self.ekf, z_raw_obs)  
        return obs  
  
    def step(self, action: np.ndarray):  
        self.step_idx += 1  
  
        # 1) 光学ドリフト（MZI 側）  
        self.actual_fluid_drift += self.rng.normal(0.0, self.drift_std, 6)  
        self.actual_fluid_drift = np.clip(  
            self.actual_fluid_drift, -self.DRIFT_CLIP, self.DRIFT_CLIP  
        )  
  
        # 1') 液体コマンドを RL アクションから直接決定（絶対値コマンド）  
        fluid_control = action[6]  
        self.fluid_cmd = float(  
            np.clip(fluid_control, -self.FLUID_CLIP, self.FLUID_CLIP)  
        )  
  
        # 1'') 液体状態はコマンドに 1 次遅れで追従 + ノイズ  
        noise = self.rng.normal(0.0, self.fluid_drift_std)  
        self.fluid_state += self.fluid_alpha * (self.fluid_cmd - self.fluid_state) + noise  
        self.fluid_state = float(  
            np.clip(self.fluid_state, -self.FLUID_CLIP, self.FLUID_CLIP)  
        )  
  
        # 2) 入力光・ターゲットはエピソード内で固定  
  
        # 3) 生観測（液体状態は mzi2 の φ オフセット）  
        _, z_raw_obs = self.physical_chip.propagate_with_monitors(  
            self.input_field,  
            self.actual_fluid_drift,  
            fluid_phase_offset=self.fluid_state,  
        )  
        z_raw_obs = np.maximum(  
            0.0, z_raw_obs + self.rng.normal(0.0, self.pd_noise_std, 8)  
        )  
  
        # 4) EKF 更新（fluid_cmd を渡して内部モデルと整合）  
        _ = self.ekf.update_hardware_loop(  
            z_raw_obs, self.input_field, self.physical_chip, self.fluid_cmd  
        )  
        health = self.ekf.health_flag  
  
        # 5) 位相シフタ制御入力（MZI 側）  
        control_phase = action[0:6]  
        control_phase = np.clip(control_phase, -self.DRIFT_CLIP, self.DRIFT_CLIP)  
  
        # 実機を意識して、制御はドリフトに対して線形ゲインで加算  
        effective_phase = self.actual_fluid_drift + self.CONTROL_GAIN * control_phase  
        effective_phase = np.clip(effective_phase, -self.DRIFT_CLIP, self.DRIFT_CLIP)  
  
        # 6) 制御適用後の伝搬  
        _, z_corrected_obs = self.physical_chip.propagate_with_monitors(  
            self.input_field,  
            effective_phase,  
            fluid_phase_offset=self.fluid_state,  
        )  
        final_corrected_power = np.maximum(  
            0.0,  
            z_corrected_obs[4:8]  
            + self.rng.normal(0.0, self.pd_noise_std, 4),  
        ) * self.DSP_GAIN_PER_PORT  
  
        # 7) 多目的報酬（完全MZI向けに整理）  
  
        nmse_out = calculate_nmse(self.target_power, final_corrected_power)  
        nmse_tap = calculate_nmse(self.target_tap_power, z_corrected_obs[0:4])  
  
        # 主タスク：出力一致  
        r_power = 1.0 / (1.0 + nmse_out)  
  
        # 副タスク：タップ一致（重みは少し弱め）  
        r_tap = 0.2 * (1.0 / (1.0 + nmse_tap))  
  
        # アクションの滑らかさ（弱め）  
        du = action - self.prev_action  
        r_smooth = -0.002 * float(np.linalg.norm(du))  
  
        # アクションの大きさ（さらに弱め）  
        r_action = -0.0005 * float(np.linalg.norm(action))  
  
        # EKF health をスケールとして使う  
        health_scale = 0.5 + 0.5 * health  # [0.5, 1.0]  
  
        reward_raw = r_power + r_tap + r_smooth + r_action  
        reward = float(health_scale * reward_raw)  
  
        self.prev_action = action.copy()  
  
        # 8) 次状態観測  
        obs_next = ActorCriticAgent.build_observation(self.ekf, z_raw_obs)  
  
        done = bool(self.step_idx >= self.num_steps)  
  
        info = {  
            "nmse_out": nmse_out,  
            "nmse_tap": nmse_tap,  
            "health": health,  
            "fluid_true": self.fluid_state,  
            "fluid_est": float(self.ekf.x[6]),  
        }  
  
        return obs_next, reward, done, info  
  
  
# ──────────────────────────────────────────────  
#  簡易トレーニングループ（サンプル）  
# ──────────────────────────────────────────────  
  
if __name__ == "__main__":  
    env = OpticalRLControlEnv(num_steps_per_episode=200, drift_std=0.015, seed=0)  
    agent = ActorCriticAgent(device="cpu")  
  
    num_episodes = 10  # 実際の学習ではもっと増やす  
  
    for ep in range(num_episodes):  
        obs = env.reset()  
        ep_reward = 0.0  
  
        while True:  
            action, log_prob, value = agent.select_action(obs)  
            next_obs, reward, done, info = env.step(action)  
  
            agent.store_transition(log_prob, value, reward, done)  
  
            ep_reward += reward  
            obs = next_obs  
  
            if done:  
                agent.update()  
                print(  
                    f"Episode {ep+1}/{num_episodes}  "  
                    f"Reward={ep_reward:.3f}  "  
                    f"NMSE_out={info['nmse_out']:.4f}  "  
                    f"NMSE_tap={info['nmse_tap']:.4f}  "  
                    f"Health={info['health']:.2f}  "  
                    f"Fluid_true={info['fluid_true']:.3f}  "  
                    f"Fluid_est={info['fluid_est']:.3f}"  
                )  
                break  

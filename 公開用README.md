公開用README  
  
# Optical RL Control for Photonic MZI Circuits  
  
This repository provides a fully worked example of a **dynamic reconfigurable optical-electrical control system** for a Mach–Zehnder interferometer (MZI) based photonic circuit, combining:  
  
- Physical MZI model (including **full C–P–C MZI**)  
- Analytical Jacobians  
- Extended Kalman Filter (EKF) with industrial-grade stabilization  
- Actor–Critic reinforcement learning agent  
- Liquid-state phase control model  
  
All code is released under **CC0 (public domain)**.  
  
---  
  
## Features  
  
- **RealMZI**    
  - Simple and full MZI models    
  - Analytical Jacobians for θ, φ  
  
- **RealizedHardwareCircuit**    
  - 4-port photonic circuit with tap photodiodes    
  - Liquid phase offset applied to the central MZI  
  
- **RobustIndustrialEKF**    
  - State: 6 optical drifts + 1 liquid state    
  - Observation scaling    
  - Cholesky-based stable update    
  - Health flag and residual-based robustness  
  
- **ActorCriticAgent**    
  - Observation: EKF state + PD readings    
  - Action: 6 phase controls + 1 liquid command    
  - Proper stochastic policy: Normal(μ, σ)  
  
- **OpticalRLControlEnv**    
  - Integrates physical chip, EKF, and RL    
  - Fixed input per episode    
  - Multi-objective reward (output NMSE, tap NMSE, smoothness, EKF health)  
  
---  
  
## Example usage  
  
```python  
from optical_rl_all_in_one import OpticalRLControlEnv, ActorCriticAgent  
import numpy as np  
  
env = OpticalRLControlEnv(num_steps_per_episode=200)  
agent = ActorCriticAgent()  
  
obs = env.reset()  
done = False  
  
while not done:  
    action, log_prob, value = agent.select_action(obs)  
    next_obs, reward, done, info = env.step(action)  
  
    agent.store_transition(log_prob, value, reward, done)  
    obs = next_obs  
  
agent.update()  

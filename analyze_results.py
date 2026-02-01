import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from BESS_EV_Env import BESS_EV_Env

# ==============================================================================
# 1. تنظیم مسیرها (دقیقاً مطابق ساختار شما)
# ==============================================================================
MODEL_PATH = pathlib.Path("models") / "sac_bess_ev" / "best_model.zip"
VECNORM_PATH = pathlib.Path("models") / "sac_bess_ev" / "vec_normalize.pkl"
DATA_PATH = "mock_timeseries_data.csv"

def run_diagnostic():
    # 2. آماده‌سازی محیط
    raw_env = BESS_EV_Env(data_path=DATA_PATH)
    env = DummyVecEnv([lambda: raw_env])
    
    # بارگذاری نرمال‌ساز
    if VECNORM_PATH.exists():
        env = VecNormalize.load(str(VECNORM_PATH), env)
        env.training = False
        env.norm_reward = False
        print("✅ Normalization stats loaded.")
    else:
        print(f"❌ Error: {VECNORM_PATH} not found!")
        return

    # 3. بارگذاری مدل
    try:
        model = SAC.load(MODEL_PATH)
        print(f"✅ Best model loaded from: {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    # 4. اجرای شبیه‌سازی برای یک اپیزود
    obs = env.reset()
    soc_history = []
    reward_history = []
    price_history = []
    ev_req_history = []
    ev_alloc_history = []
    print("Columns found in data:", raw_env.episode_data.columns.tolist())
    print("Simulating 24 hours (96 steps)...")
    for step in range(96):
        action, _ = model.predict(obs, deterministic=True)
        
        # گرفتن مقادیر واقعی قبل از اعمال Step (برای نمودار)
        # obs[0] شامل SoC, Time, Price, Congestion است
        original_obs = env.get_original_obs()[0]
        soc_history.append(original_obs[0])
        price_history.append(original_obs[3])
        
        # اجرای گام
        obs, reward, terminated, info = env.step(action)
        
        reward_history.append(reward[0])
        ev_alloc_history.append(action[0][1]) # اختصاص داده شده به EV
        
        # مقدار واقعی مورد نیاز EV را از دیتافریم محیط می‌گیریم
        current_data = raw_env.episode_data.iloc[step]
        # به جای خط قبلی، این منطق ایمن را قرار دهید:
        if 'EV_Required_Power' in current_data:
            ev_req_val = current_data['EV_Required_Power'] / 1000.0
        else:
            # اگر نام ستون متفاوت است، اینجا اصلاح کنید یا مقدار 0 بگیرید
            ev_req_val = 0.0
            
        ev_req_history.append(ev_req_val)

        if terminated: break

    # 5. رسم نمودار متمرکز بر T10
    steps = np.arange(len(soc_history))
    plt.figure(figsize=(12, 12))

    # الف) نمودار SoC و قیمت
    plt.subplot(3, 1, 1)
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    ax1.plot(steps, soc_history, 'b-', label='Battery SoC', linewidth=2)
    ax2.plot(steps, price_history, 'r--', label='Market Price ($)', alpha=0.6)
    ax1.set_ylim([0, 1])
    ax1.set_ylabel('SoC (0.1 to 0.9)', color='b')
    ax2.set_ylabel('Price', color='r')
    plt.title('Diagnostic 1: Battery Management vs Price Signal')
    ax1.legend(loc='upper left')

    # ب) نمودار پاسخگویی به تقاضای EV
    plt.subplot(3, 1, 2)
    plt.plot(steps, ev_req_history, 'k-', label='Required EV Load', alpha=0.3)
    plt.plot(steps, ev_alloc_history, 'g-', label='DRL Allocation', linewidth=1.5)
    plt.ylabel('Power (MW)')
    plt.title('Diagnostic 2: EV Load Satisfaction (Look for gaps at T10)')
    plt.legend()

    # ج) نمودار پاداش و تحلیل نقطه T10
    plt.subplot(3, 1, 3)
    plt.plot(steps, reward_history, 'm-', label='Step Reward')
    # مشخص کردن محدوده T10 (فرض بر این است که T10 حدود گام 40 تا 50 است)
    plt.axvspan(35, 45, color='yellow', alpha=0.2, label='T10 Critical Zone')
    plt.ylabel('Reward')
    plt.xlabel('Steps (15-min intervals)')
    plt.title('Diagnostic 3: Reward Drops (Is the drop happening here?)')
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_diagnostic()
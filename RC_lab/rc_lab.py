import time
import serial
import matplotlib.pyplot as plt

# ==========================================
# 1. 實驗設定（只需修改這三行）
# ==========================================
PORT = "/dev/ttyUSB0"   # Windows 改為 "COM3" 等；Linux 為 "/dev/ttyUSB0"
BOARD = "ESP32"         # 原始板填 "ESP32"；C3 板填 "ESP32C3"
CIRCUIT = "LPF"         # 低通填 "LPF"；高通改為 "HPF"

# 題目規定：(頻率Hz, 是否方波, 取樣間隔us, 總點數)
TESTS = [
    (5,   False, 1000, 600),   # 5 Hz 正弦波 (0.6s = 3 週期)
    (16,  False, 400,  500),   # 16 Hz 正弦波 (0.2s = 3.2 週期)
    (150, False, 100,  400),   # 150 Hz 正弦波 (0.04s = 6 週期)
    (10,  True,  500,  600),   # 10 Hz 方波 (0.3s = 3 週期)
]

# ==========================================
# 2. 動態產生要注入 ESP32 的 MicroPython 程式碼
# ==========================================
def build_esp_code(board, freq, is_sq, sample_us, n_samples):
    if board == "ESP32":
        hw_init = """
from machine import Pin, DAC, ADC
if 'dac_sig' not in globals():
    dac_sig = globals().get('dac') or DAC(Pin(25))
if 'dac_ref' not in globals():
    dac_ref = DAC(Pin(26))
    dac_ref.write(128)
adc_in = ADC(Pin(34))
adc_out = ADC(Pin(35))
adc_in.atten(ADC.ATTN_11DB)
adc_out.atten(ADC.ATTN_11DB)
def set_out(v): dac_sig.write(int(128 + 39 * v))
"""
    else:  # ESP32C3 (無內建 DAC，改用 40kHz PWM)
        hw_init = """
from machine import Pin, PWM, ADC
if 'pwm_sig' not in globals():
    pwm_sig = PWM(Pin(4), freq=40000)
if 'pwm_ref' not in globals():
    pwm_ref = PWM(Pin(5), freq=40000)
    pwm_ref.duty_u16(32768)
adc_in = ADC(Pin(0))
adc_out = ADC(Pin(1))
adc_in.atten(ADC.ATTN_11DB)
adc_out.atten(ADC.ATTN_11DB)
def set_out(v): pwm_sig.duty_u16(int(32768 + 9930 * v))
"""

    return f"""
import time, math
{hw_init}
freq = {freq}
is_sq = {is_sq}
sample_us = {sample_us}
n_samples = {n_samples}

# 暖機 0.3 秒進入穩態
t0 = time.ticks_us()
while time.ticks_diff(time.ticks_us(), t0) < 300000:
    dt = time.ticks_diff(time.ticks_us(), t0) / 1000000.0
    v = math.sin(2 * math.pi * freq * dt)
    set_out((1 if v >= 0 else -1) if is_sq else v)

# 高速取樣進記憶體 (直接讀取原廠校正微伏 uV)
bt, bi, bo = [0]*n_samples, [0]*n_samples, [0]*n_samples
t_start = time.ticks_us()
last_t = t_start
for i in range(n_samples):
    while time.ticks_diff(time.ticks_us(), last_t) < sample_us:
        pass
    now = time.ticks_us()
    last_t = time.ticks_add(last_t, sample_us)
    dt = time.ticks_diff(now, t_start)
    v = math.sin(2 * math.pi * freq * (dt / 1000000.0))
    set_out((1 if v >= 0 else -1) if is_sq else v)
    bt[i] = dt
    bi[i] = adc_in.read_uv()
    bo[i] = adc_out.read_uv()

print("START")
for i in range(n_samples):
    print(bt[i], bi[i], bo[i], sep=",")
print("END")
"""

# ==========================================
# 3. 透過 Raw REPL 分段注入並接收數據
# ==========================================
def run_on_esp(ser, code):
    # 中斷原本的 main.py 並進入 Raw REPL
    ser.write(b"\x03\x03")
    time.sleep(0.2)
    ser.reset_input_buffer()
    ser.write(b"\x01")
    time.sleep(0.2)
    ser.reset_input_buffer()

    # 分段傳送程式碼（避免 ESP32 UART RX buffer 溢位掉字）
    data = code.encode("utf-8")
    for i in range(0, len(data), 64):
        ser.write(data[i:i+64])
        time.sleep(0.01)

    ser.write(b"\x04")  # Ctrl-D 執行

    # 讀取回傳數據（加入超時防呆與錯誤顯示）
    t_ms, vin, vout = [], [], []
    recording = False
    raw_logs = []

    while True:
        raw = ser.readline()
        if not raw:
            print("【超時】ESP32 未回傳 END，收到的原始輸出如下：")
            print("\n".join(raw_logs))
            raise TimeoutError("ESP32 無回應或執行報錯")

        line = raw.decode("utf-8", errors="ignore").strip()
        if "START" in line:
            recording = True
            continue
        if "END" in line:
            break
        if recording and "," in line:
            p = line.split(",")
            t_ms.append(float(p[0]) / 1000.0)
            vin.append(float(p[1]) / 1000000.0)
            vout.append(float(p[2]) / 1000000.0)
        elif line:
            raw_logs.append(line)

    return t_ms, vin, vout

# ==========================================
# 4. 主流程：依序量測、畫圖、印出總表
# ==========================================
ser = serial.Serial(PORT, 115200, timeout=5)
time.sleep(1.0)
results = []

try:
    for freq, is_sq, sample_us, n_samples in TESTS:
        wave = "Square" if is_sq else "Sine"
        print(f"正在量測 {CIRCUIT} - {freq} Hz {wave} ...")

        code = build_esp_code(BOARD, freq, is_sq, sample_us, n_samples)
        t_ms, vin, vout = run_on_esp(ser, code)

        # 時間歸零與計算 Vpp
        t0 = t_ms[0]
        t_ms = [t - t0 for t in t_ms]
        vpp_in = max(vin) - min(vin)
        vpp_out = max(vout) - min(vout)
        ratio = vpp_out / vpp_in
        results.append((freq, wave, vpp_in, vpp_out, ratio))

        # 繪圖並自動存檔
        plt.figure(figsize=(8, 4))
        plt.plot(t_ms, vin, label="Vin (CH1)")
        plt.plot(t_ms, vout, label="Vout (CH2)")
        plt.title(f"{CIRCUIT} - {freq} Hz {wave} (Ratio = {ratio:.3f})")
        plt.xlabel("Time (ms)")
        plt.ylabel("Voltage (V)")
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{CIRCUIT}_{freq}Hz_{wave}.png", dpi=150)
        plt.close()
finally:
    ser.write(b"\x02")  # Ctrl-B 退出 Raw REPL 恢復正常狀態
    ser.close()

# 印出報告用總表
print("\n" + "=" * 55)
print(f"【{CIRCUIT} 實測結果總表】 (板子: {BOARD})")
print(f"{'訊號':<14} | {'Vin (Vpp)':<10} | {'Vout (Vpp)':<10} | {'振幅比':<8}")
print("-" * 55)
for freq, wave, vi, vo, r in results:
    print(f"{freq:>3} Hz {wave:<7} | {vi:<10.3f} | {vo:<10.3f} | {r:<8.3f}")
print("=" * 55)
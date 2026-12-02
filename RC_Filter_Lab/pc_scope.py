import time
import serial
import matplotlib.pyplot as plt

PORT = "/dev/ttyUSB0"        # Windows 填 "COMX" 等；Linux 填 "/dev/ttyUSB0"
CIRCUIT = "LPF"              # 量低通填 "LPF"，量高通改成 "HPF"

# 題目規定的四組測試：
tests = [
    (5,   False, 1000, 600),   # 5 Hz 正弦波 
    (16,  False, 400,  500),   # 16 Hz 正弦波 
    (150, False, 100,  400),   # 150 Hz 正弦波 
    (10,  True,  500,  600),   # 10 Hz 方波 
]

ser = serial.Serial(PORT, 115200, timeout=2)
time.sleep(1.5)              # 等待 ESP32 重新啟動完成
ser.reset_input_buffer()     # 清空舊的雜訊資料

for freq, is_sq, sample_us, n_samples in tests:
    sq_flag = 1 if is_sq else 0
    cmd = f"{freq},{sq_flag},{sample_us},{n_samples}\n"
    ser.write(cmd.encode())

    # 準備空串列存放收到的數據
    t_ms = []
    vin = []
    vout = []
    recording = False

    # 持續讀取 ESP32 回傳的每一行資料
    while True:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line == "START":
            recording = True
            continue
        if line == "END":
            break
        if recording and "," in line:
            parts = line.split(",")
            t_ms.append(float(parts[0]) / 1000.0)          # 微秒轉毫秒 (ms)
            vin.append(float(parts[1]) * 3.3 / 4095.0)     # ADC 轉電壓 (V)
            vout.append(float(parts[2]) * 3.3 / 4095.0)

    t0 = t_ms[0]
    for i in range(len(t_ms)):
        t_ms[i] = t_ms[i] - t0

    # 計算 Vpp 與振幅比 (Vout / Vin)
    vpp_in = max(vin) - min(vin)
    vpp_out = max(vout) - min(vout)
    ratio = vpp_out / vpp_in

    wave_name = "Square" if is_sq else "Sine"
    print(f"[{CIRCUIT} {freq} Hz {wave_name}] Vin_pp = {vpp_in:.3f} V | Vout_pp = {vpp_out:.3f} V | 振幅比 = {ratio:.3f}")

    plt.figure(figsize=(8, 4))
    plt.plot(t_ms, vin, label="Vin (CH1)")
    plt.plot(t_ms, vout, label="Vout (CH2)")
    plt.title(f"{CIRCUIT} - {freq} Hz {wave_name} (Ratio = {ratio:.3f})")
    plt.xlabel("Time (ms)")
    plt.ylabel("Voltage (V)")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{CIRCUIT}_{freq}Hz_{wave_name}.png")
    plt.show()

ser.close()
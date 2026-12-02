import time
import math
from machine import Pin, DAC, ADC

FREQ = 16           # 正弦波填 5, 16, 150；方波填 10
IS_SQUARE = False   # 正弦波填 False，方波填 True
SAMPLES = 600       # 取樣點數
DELAY_US = 500      # 每次取樣間隔 (微秒)，600點 x 500us = 0.3秒

dac_sig = DAC(Pin(25))    # 訊號輸出腳 (接 Vin)
dac_ref = DAC(Pin(26))    # 直流偏壓腳 
dac_ref.write(128)        # 128 約等於 3.3V / 2 = 1.65V

adc_in = ADC(Pin(34))     # 量測 Vin
adc_out = ADC(Pin(35))    # 量測 Vout
adc_in.atten(ADC.ATTN_11DB)   # 設定量測範圍為 0 ~ 3.3V
adc_out.atten(ADC.ATTN_11DB)

# 準備空串列來存數據 
vin_list = []
vout_list = []

start_time = time.ticks_ms()
while time.ticks_diff(time.ticks_ms(), start_time) < 300:
    t = time.ticks_diff(time.ticks_ms(), start_time) / 1000.0
    val = math.sin(2 * math.pi * FREQ * t)
    
    if IS_SQUARE:
        if val >= 0:
            dac_sig.write(128 + 39)  # 1.65V + 0.5V
        else:
            dac_sig.write(128 - 39)  # 1.65V - 0.5V
    else:
        dac_sig.write(int(128 + 39 * val))

t0 = time.ticks_us()
for i in range(SAMPLES):
    t = time.ticks_diff(time.ticks_us(), t0) / 1000000.0
    val = math.sin(2 * math.pi * FREQ * t)
    
    if IS_SQUARE:
        if val >= 0:
            dac_sig.write(128 + 39)
        else:
            dac_sig.write(128 - 39)
    else:
        dac_sig.write(int(128 + 39 * val))
        
    v_in = adc_in.read() * (3.3 / 4095.0)
    v_out = adc_out.read() * (3.3 / 4095.0)
    
    vin_list.append(v_in)
    vout_list.append(v_out)
    
    time.sleep_us(DELAY_US)

for i in range(SAMPLES):
    print(vin_list[i], vout_list[i])

vin_vpp = max(vin_list) - min(vin_list)
vout_vpp = max(vout_list) - min(vout_list)
ratio = vout_vpp / vin_vpp

print("------------------------")
print("頻率:", FREQ, "Hz")
print("Vin  Vpp =", round(vin_vpp, 3), "V")
print("Vout Vpp =", round(vout_vpp, 3), "V")
print("振幅比 (Vout/Vin) =", round(ratio, 3))
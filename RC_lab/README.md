# RC 濾波器量測

這個程式會讓電腦透過 USB 序列埠，將量測程式送到 ESP32 執行，讀取濾波器輸入與輸出電壓，並產生波形圖和振幅比結果。

## 需要準備

- 已安裝 MicroPython 韌體的 ESP32 或 ESP32-C3
- 電腦已安裝 Python
- USB 序列埠可正常連接開發板

安裝電腦端套件：

```bash
python -m pip install pyserial matplotlib
```

## 執行

1. 用 USB 連接 ESP32，確認系統辨識到的序列埠名稱。
2. 打開 `rc_lab.py`，依實際情況修改設定：

   ```python
   PORT = "/dev/ttyUSB0"  # 改成你的序列埠
   BOARD = "ESP32"        # "ESP32" 或 "ESP32C3"
   CIRCUIT = "LPF"        # 圖表標籤；不會切換實際電路
   ```

3. 在此資料夾執行：

   ```bash
   python rc_lab.py
   ```

程式會依序執行 `TESTS` 中的測試，將圖表存成 PNG，並在終端機印出 Vin、Vout 的峰對峰值及振幅比。

每筆 `TESTS` 設定依序代表：頻率（Hz）、是否使用方波（`False` 為正弦波，`True` 為方波）、取樣間隔（微秒）、取樣點數。

## 接線與板型

- **ESP32**：程式以 GPIO25 輸出訊號、GPIO26 輸出固定參考電位；GPIO34 讀取 Vin，GPIO35 讀取 Vout。
- **ESP32-C3**：程式以 GPIO4、GPIO5 輸出 PWM；GPIO0 讀取 Vin，GPIO1 讀取 Vout。PWM 不是 DAC 類比輸出，接線與濾波方式需依實際電路確認。
- ESP32、濾波電路與量測訊號須共地。輸入 ADC 的電壓不可超出開發板規格；接線前請確認板子的腳位與電路。

## 執行方式補充

`rc_lab.py` 會透過 MicroPython 的 raw REPL 傳送並執行量測程式，不會在每次量測時重新燒錄韌體。開發板需先安裝 MicroPython；量測程式本身通常只在執行期間留在板子的記憶體中。

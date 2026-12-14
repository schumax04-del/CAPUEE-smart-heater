# CAPUEE Smart Heater

ESP32 and Python controller for the CAPUEE 26-27 (CITCEA UPC) smart plug project. It fetches Spanish spot electricity prices (`Europe/Madrid`) from the REE API and heats water during the cheapest 15-minute slots before a target deadline.

## Structure

```text
CAPUEE-smart-heater/
├── Boiler_parameter_estimation/
│   ├── T_vs_time_graphs.py
│   ├── kettle_fitted_equations.png
│   └── kettle_temperature.txt
├── Results/
│   ├── boiler_summary_v5.png
│   └── test_v5.txt
├── src/
│   ├── control.py
│   └── esp_controller/
│       ├── esp_controller.ino
│       └── secrets.h              # local only (ignored by Git)
├── Project_Report.docx
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

1. Clone the repository and create a local Python virtual environment:

   ```powershell
   git clone https://github.com/schumax04-del/CAPUEE-smart-heater.git
   cd CAPUEE-smart-heater
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Create `src/esp_controller/secrets.h` locally with your `ssid`, `password`, `BOTtoken`, and `CHAT_ID` (never commit it), then flash `src/esp_controller/esp_controller.ino` via Arduino IDE.

## Usage

* **Run the controller** (defaults to `30.0 °C` at `07:00` on `COM8`, `115200` baud; press `Ctrl+C` to stop and save the summary plot to `Results/`):

  ```powershell
  .\.venv\Scripts\python.exe src\control.py
  ```

* **Fit heating/cooling curves:**

  ```powershell
  .\.venv\Scripts\python.exe Boiler_parameter_estimation\T_vs_time_graphs.py
  ```

* **Telegram commands:** `/ready HH:MM [temp]`, `/temp <15-59>`, and `/status`.
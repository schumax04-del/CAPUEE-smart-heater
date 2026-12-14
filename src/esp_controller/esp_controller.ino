/*
 * energy_controller.ino  (ESP32)
 *
 * Features:
 *   - Controls the heater relay on pin D2 (starts OFF) via serial commands ('H' ON, 'L' OFF).
 *   - Measures AC RMS current via an ADS1115 I2C ADC (0x48) and reports current and flow changes.
 *   - Reads a TMP36 sensor on A0 every 5 ms and reports a trimmed-mean temperature once per second.
 *   - Runs a Telegram bot on Core 0 (credentials in secrets.h) for /ready, /temp, and /status,
 *     defaulting to 30.0 C at 07:00 and forwarding target updates over mutex-protected Serial.
 *
 * Serial protocol (115200 baud):
 *   ESP32 -> Python : "T:45.62", "T:ERR", "I:1.234", "FLOW:ON/OFF", "STATE:ON/OFF",
 *                     "READY:18:30", "TARGET:45.0"
 *   Python -> ESP32 : 'H' relay ON, 'L' relay OFF
 */

#include <Wire.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <UniversalTelegramBot.h>
#include <ArduinoJson.h>
#include <algorithm>
#include "secrets.h"  // Local Wi-Fi and Telegram credentials

//==================================================================================================
// CONFIGURATION
//==================================================================================================
const int RELAY_PIN = D2;
#define T_SENSOR A0               // must be an ADC1 pin

const uint8_t RELAY_ON_LEVEL  = HIGH;
const uint8_t RELAY_OFF_LEVEL = LOW;


WiFiClientSecure client;
UniversalTelegramBot bot(BOTtoken, client);
const unsigned long BOT_REQUEST_DELAY = 3000;
unsigned long lastTimeBotRan = 0;

// ADS1115 current sensor
#define ADS1115_ADDRESS 0x48
const float Rshunt = 33.3;

unsigned long time_ant = 0, act_time = 0, difTime = 0;
double quadratic_sum_rms = 0.0;
int    quadratic_sum_counter = 0;
const int sampleDuration = 20;
double freq = 50.0;

double accumulated_current = 0.0;
int    accumulated_counter = 0;
const int sampleAverage = 50;

// Temperature (TMP36)
double T_offset = 0.8;            // recalibrate against a reference thermometer
unsigned long lastTempReportMs = 0;
unsigned long lastTempAdcMs    = 0;
const int TEMP_N = 32;
uint32_t tempBuf[TEMP_N];
int  tempIdx  = 0;
bool tempFull = false;
volatile float lastTempC = NAN;

// Shared state
volatile double lastFilteredIrms = 0.0;
volatile bool   relayOn          = false;
volatile bool   currentFlowing   = false;
const float FLOW_THRESHOLD_A = 0.2;
float  targetTempC  = 30.0;       // Default target temperature (°C)
String readyTimeStr = "07:00";    // Default target ready time (7:00 AM)
const float MIN_TARGET_C = 15.0;
const float MAX_TARGET_C = 59.0;

SemaphoreHandle_t serialMutex;  // Serializes writes between Core 0 and Core 1

//==================================================================================================
// Serial output (thread-safe, one full line at a time)
//==================================================================================================
// Sends one complete line over Serial while holding the mutex so Core 0 and Core 1 outputs do not mix.
void sendLine(const String& s) {
  xSemaphoreTake(serialMutex, portMAX_DELAY);
  Serial.println(s);
  xSemaphoreGive(serialMutex);
}

//==================================================================================================
// ADS1115
//==================================================================================================
// Initializes the I2C bus and configures the ADS1115 for continuous single-ended sampling on AIN1 at 860 SPS.
void config_i2c() {
  Wire.begin();
  Wire.beginTransmission(ADS1115_ADDRESS);
  Wire.write(1);
  Wire.write(0b11010010);   // AIN1-GND, 4.096 V, continuous
  Wire.write(0b11100101);   // 860 SPS
  Wire.endTransmission();
  delay(500);
}

// Reads the latest 16-bit conversion register from the ADS1115 and converts it to volts.
float read_voltage() {
  Wire.beginTransmission(ADS1115_ADDRESS);
  Wire.write(0x00);
  Wire.endTransmission();
  Wire.requestFrom(ADS1115_ADDRESS, 2);
  int16_t result = Wire.read() << 8 | Wire.read();
  return result * 4.096 / 32768.0;
}

//==================================================================================================
// Relay
//==================================================================================================
// Updates the relay output pin and reports the new relay state over Serial.
void setRelay(bool on) {
  relayOn = on;
  digitalWrite(RELAY_PIN, on ? RELAY_ON_LEVEL : RELAY_OFF_LEVEL);
  sendLine(on ? "STATE:ON" : "STATE:OFF");
}

// Builds a single summary string containing relay state, temperature, target settings, current, and flow status.
String statusText() {
  float t = lastTempC;
  return "Relay: " + String(relayOn ? "ON" : "OFF") +
         " | Temp: " + (isnan(t) ? String("n/a") : String(t, 1) + " C") +
         " | Target: " + String(targetTempC, 1) + " C @ " + readyTimeStr +
         " | Current: " + String((double)lastFilteredIrms, 3) + " A" +
         " | Flow: " + String(currentFlowing ? "YES" : "NO");
}

//==================================================================================================
// Temperature
//==================================================================================================
// Sets the ESP32 ADC to 12-bit resolution and initializes the temperature sampling timers.
void setupTemperature() {
  analogReadResolution(12);
  lastTempReportMs = millis();
  lastTempAdcMs    = lastTempReportMs;
}

// Samples the TMP36 every 5 ms and transmits a trimmed-mean Celsius reading once per second.
void sampleTemperature() {
  unsigned long now = millis();

  if (now - lastTempAdcMs >= 5) {
    lastTempAdcMs = now;
    tempBuf[tempIdx] = analogReadMilliVolts(T_SENSOR);
    tempIdx = (tempIdx + 1) % TEMP_N;
    if (tempIdx == 0) tempFull = true;
  }

  if (now - lastTempReportMs >= 1000) {
    lastTempReportMs = now;
    if (!tempFull) return;

    uint32_t s[TEMP_N];
    memcpy(s, tempBuf, sizeof(s));
    std::sort(s, s + TEMP_N);
    uint32_t sum = 0;
    for (int i = TEMP_N / 4; i < 3 * TEMP_N / 4; i++) sum += s[i];   // trimmed mean
    double mV = (double)sum / (TEMP_N / 2);

    if (mV < 50) {
      sendLine("T:ERR");
      return;
    }

    lastTempC = (mV - 500.0) / 10.0 + T_offset;  // TMP36: 500 mV at 0 C, 10 mV/C
    sendLine("T:" + String(lastTempC, 2));
  }
}

//==================================================================================================
// Current
//==================================================================================================
// Accumulates squared current samples into RMS windows, averages 50 windows, and reports current and flow changes over Serial.
void sampleCurrent() {
  act_time = micros();
  difTime  = act_time - time_ant;

  if (difTime >= 1000) {
    time_ant = act_time;
    double Vinst = read_voltage() - 1.65;
    if (fabs(Vinst) < 0.1) Vinst = 0;
    double Iinst = Vinst * Rshunt;
    quadratic_sum_rms += Iinst * Iinst * difTime / 1000000.0;
    quadratic_sum_counter++;
  }

  if (quadratic_sum_counter >= sampleDuration) {
    double Irms = sqrt(freq * quadratic_sum_rms);
    quadratic_sum_rms = 0;
    quadratic_sum_counter = 0;
    if (Irms < 0.1) Irms = 0;
    accumulated_current += Irms;
    accumulated_counter++;
  }

  if (accumulated_counter >= sampleAverage) {
    lastFilteredIrms = accumulated_current / accumulated_counter;
    accumulated_current = 0;
    accumulated_counter = 0;

    sendLine("I:" + String((double)lastFilteredIrms, 3));

    bool flowingNow = lastFilteredIrms > FLOW_THRESHOLD_A;
    if (flowingNow != currentFlowing) {
      currentFlowing = flowingNow;
      sendLine(currentFlowing ? "FLOW:ON" : "FLOW:OFF");
    }
  }
}

//==================================================================================================
// Serial commands from Python
//==================================================================================================
// Reads incoming bytes from Python and switches the relay ON for 'H' or OFF for 'L'.
void handleSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == 'H') setRelay(true);
    else if (c == 'L') setRelay(false);
  }
}

//==================================================================================================
// Telegram
//==================================================================================================
// Parses a numeric temperature string and checks that it falls within the allowed target range.
bool parseTargetTemp(String arg, float& outTemp) {
  arg.trim();
  arg.replace(',', '.');  // Accept decimal comma
  if (arg.length() == 0) return false;

  bool hasDigit = false, hasDot = false;
  for (unsigned int i = 0; i < arg.length(); i++) {
    char c = arg[i];
    if (isDigit(c)) hasDigit = true;
    else if (c == '.' && !hasDot) hasDot = true;
    else return false;
  }
  if (!hasDigit) return false;

  float val = arg.toFloat();
  if (val < MIN_TARGET_C || val > MAX_TARGET_C) return false;
  outTemp = val;
  return true;
}

// Parses an HH or HH:MM string and validates that hours and minutes are within 24-hour clock bounds.
bool parseReadyTime(String arg, int& outH, int& outM) {
  arg.trim();
  if (arg.length() == 0 || !isDigit(arg[0])) return false;

  int colon = arg.indexOf(':');
  String hStr = (colon >= 0) ? arg.substring(0, colon) : arg;
  String mStr = (colon >= 0) ? arg.substring(colon + 1) : "0";
  if (hStr.length() == 0 || (colon >= 0 && mStr.length() == 0)) return false;

  for (unsigned int i = 0; i < hStr.length(); i++) if (!isDigit(hStr[i])) return false;
  for (unsigned int i = 0; i < mStr.length(); i++) if (!isDigit(mStr[i])) return false;

  int h = hStr.toInt();
  int m = mStr.toInt();
  if (h < 0 || h >= 24 || m < 0 || m >= 60) return false;
  outH = h;
  outM = m;
  return true;
}

// Processes authorized /ready, /temp, and /status Telegram commands and forwards updates over Serial.
void handleNewMessages(int numNewMessages) {
  for (int i = 0; i < numNewMessages; i++) {
    String chat_id = String(bot.messages[i].chat_id);
    String text    = bot.messages[i].text;
    text.trim();
    if (chat_id != CHAT_ID) continue;

    if (text == "/ready" || text.startsWith("/ready ")) {
      String arg = text.substring(6);
      arg.trim();
      int spaceIdx = arg.indexOf(' ');
      String timeArg = (spaceIdx >= 0) ? arg.substring(0, spaceIdx) : arg;
      String tempArg = (spaceIdx >= 0) ? arg.substring(spaceIdx + 1) : "";
      tempArg.trim();

      int h = 0, m = 0;
      float newTemp = targetTempC;
      bool validTime = parseReadyTime(timeArg, h, m);
      bool hasTemp   = tempArg.length() > 0;
      bool validTemp = !hasTemp || parseTargetTemp(tempArg, newTemp);

      if (validTime && validTemp) {
        char hhmm[8];
        snprintf(hhmm, sizeof(hhmm), "%02d:%02d", h, m);
        readyTimeStr = String(hhmm);
        sendLine("READY:" + readyTimeStr);
        if (hasTemp) {
          targetTempC = newTemp;
          sendLine("TARGET:" + String(targetTempC, 1));
        }
        bot.sendMessage(chat_id, "Water will be " + String(targetTempC, 1) + " C at " + readyTimeStr, "");
      } else {
        bot.sendMessage(chat_id, "Usage: /ready HH:MM [temp] (e.g. /ready 18:30 or /ready 18:30 45; temp 15-59 C)", "");
      }
    } else if (text == "/temp" || text.startsWith("/temp ")) {
      String arg = text.substring(5);
      float newTemp = 0.0f;
      if (parseTargetTemp(arg, newTemp)) {
        targetTempC = newTemp;
        sendLine("TARGET:" + String(targetTempC, 1));
        bot.sendMessage(chat_id, "Target temperature set to " + String(targetTempC, 1) +
                                 " C (ready at " + readyTimeStr + ")", "");
      } else {
        bot.sendMessage(chat_id, "Usage: /temp <15-59> (e.g. /temp 45 or /temp 45.5)", "");
      }
    } else if (text == "/status") {
      bot.sendMessage(chat_id, statusText(), "");
    }
  }
}

// Polls the Telegram Bot API at the configured interval and passes any new messages to handleNewMessages.
void handleTelegram() {
  if (millis() - lastTimeBotRan >= BOT_REQUEST_DELAY) {
    int numNewMessages = bot.getUpdates(bot.last_message_received + 1);
    while (numNewMessages) {
      handleNewMessages(numNewMessages);
      numNewMessages = bot.getUpdates(bot.last_message_received + 1);
    }
    lastTimeBotRan = millis();
  }
}

// Runs Telegram polling continuously inside a FreeRTOS task pinned to Core 0.
void telegramTask(void*) {
  for (;;) {
    handleTelegram();
    vTaskDelay(pdMS_TO_TICKS(50));
  }
}

// Connects the ESP32 to Wi-Fi, configures Telegram TLS verification, and sends a startup message.
void setupTelegram() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);
  client.setCACert(TELEGRAM_CERTIFICATE_ROOT);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  sendLine("WiFi connected");
  bot.sendMessage(CHAT_ID, "Bot started. Commands: /ready HH:MM [temp], /temp C, /status", "");
}

//==================================================================================================
// setup / loop
//==================================================================================================
// Initializes Serial, sensors, the relay in the OFF state, Wi-Fi/Telegram, and the Core 0 Telegram task.
void setup() {
  Serial.begin(115200);
  serialMutex = xSemaphoreCreateMutex();

  config_i2c();
  setupTemperature();

  pinMode(RELAY_PIN, OUTPUT);
  setRelay(false);

  setupTelegram();
  xTaskCreatePinnedToCore(telegramTask, "telegram", 12288, nullptr, 1, nullptr, 0);  // Run polling on Core 0
}

// Repeatedly polls current sensing, temperature measurement, and incoming Serial commands on Core 1.
void loop() {
  sampleCurrent();
  sampleTemperature();
  handleSerial();
}

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include <LittleFS.h>
#include <ArduinoJson.h>
#include <TensorFlowLite_ESP32.h>

// ========== ESP32-CAM PIN DEFINITIONS ==========
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ========== HARDWARE PINS ==========
#define TRIG_PIN_1  14
#define ECHO_PIN_1  15
#define UP_RELAY_PIN 12
#define DOWN_RELAY_PIN 13
#define RELAY_ON   HIGH
#define RELAY_OFF  LOW

// ========== WIFI & SERVER ==========
const char* ssid = "ABEDAI_Bin";
const char* password = "12345678";
WebServer server(80);

// ========== SYSTEM VARIABLES ==========
float fillLevel = 0;
bool personDetected = false;
bool isBinOpen = false;
bool isAutoMode = true;

enum BinState { IDLE, OPENING, WAITING_FOR_USER, CLOSING };
BinState currentState = IDLE;
unsigned long stateStartTime = 0;
unsigned long personLeftTime = 0;
unsigned long lastReadingTime = 0;
const unsigned long READING_INTERVAL = 150;
const unsigned long openingTime = 2380;
const unsigned long closingTime = 1600;
const unsigned long waitAfterOpen = 2000;
const unsigned long waitAfterPersonLeft = 2000;
const float BIN_HEIGHT = 78.0;
const float FULL_THRESHOLD = 85.0;

// ========== TENSORFLOW LITE SETUP ==========
static tflite::MicroErrorReporter micro_error_reporter;
tflite::ErrorReporter* error_reporter = &micro_error_reporter;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
constexpr int kTensorArenaSize = 150 * 1024; 
static uint8_t tensor_arena[kTensorArenaSize];

// ==========================================
// 1. ULTRASONIC & RELAY CONTROLS
// ==========================================
float readUltrasonic(int trigPin, int echoPin) {
  digitalWrite(trigPin, LOW); delayMicroseconds(2);
  digitalWrite(trigPin, HIGH); delayMicroseconds(10);
  digitalWrite(trigPin, LOW);
  long duration = pulseIn(echoPin, HIGH, 30000);
  if (duration == 0) return -1;
  return duration * 0.034 / 2;
}
void openLid() { digitalWrite(UP_RELAY_PIN, RELAY_ON); digitalWrite(DOWN_RELAY_PIN, RELAY_OFF); isBinOpen = true; }
void closeLid() { digitalWrite(UP_RELAY_PIN, RELAY_OFF); digitalWrite(DOWN_RELAY_PIN, RELAY_ON); isBinOpen = false; }
void stopLid() { digitalWrite(UP_RELAY_PIN, RELAY_OFF); digitalWrite(DOWN_RELAY_PIN, RELAY_OFF); }

// ==========================================
// 2. AI PERSON DETECTION (UPDATED RGB FIX)
// ==========================================
bool runObjectDetection() {
  camera_fb_t * fb = esp_camera_fb_get();
  if (!fb) return false;
  
  // Allocate buffer for RGB888 conversion (320x240 x 3 bytes)
  size_t out_len = 320 * 240 * 3;
  uint8_t * rgb_buf = (uint8_t *)malloc(out_len);
  if (!rgb_buf) {
    esp_camera_fb_return(fb);
    return false;
  }
  
  // Decode the JPEG frame into raw RGB
  bool success = fmt2rgb888(fb->buf, fb->len, PIXFORMAT_JPEG, rgb_buf);
  esp_camera_fb_return(fb); // Free the JPEG buffer
  if (!success) {
    free(rgb_buf);
    return false;
  }

  // Downscale 320x240 to 96x96 RGB, and Normalize to -1.0 to 1.0
  float* input_data = interpreter->input(0)->data.f;
  int idx = 0;
  for (int y = 0; y < 96; y++) {
    for (int x = 0; x < 96; x++) {
      int src_x = (x * 320) / 96; 
      int src_y = (y * 240) / 96;
      int pixel_idx = (src_y * 320 + src_x) * 3;
      
      // MobileNetV2 expects -1.0 to 1.0 normalization (Not 0.0 to 1.0)
      float r = (rgb_buf[pixel_idx + 0] / 127.5f) - 1.0f;
      float g = (rgb_buf[pixel_idx + 1] / 127.5f) - 1.0f;
      float b = (rgb_buf[pixel_idx + 2] / 127.5f) - 1.0f;
      
      input_data[idx++] = r;
      input_data[idx++] = g;
      input_data[idx++] = b;
    }
  }
  free(rgb_buf); // Clean up memory

  // Run the Inference
  if (interpreter->Invoke() != kTfLiteOk) {
    return false;
  }

  // Get Person Confidence (Index 1)
  float person_score = interpreter->output(0)->data.f[1];
  
  // Return true if confidently a person (> 50% threshold)
  return person_score > 0.50; 
}

// ==========================================
// 3. MJPEG STREAMER
// ==========================================
void streamCamera() {
  WiFiClient client = server.client();
  String response = "HTTP/1.1 200 OK\r\n";
  response += "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
  server.sendContent(response);
  while (client.connected()) {
    camera_fb_t * fb = esp_camera_fb_get();
    if (fb) {
      String header = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + String(fb->len) + "\r\n\r\n";
      server.sendContent(header);
      server.sendContent((char*)fb->buf, fb->len);
      server.sendContent("\r\n");
      esp_camera_fb_return(fb);
    }
    delay(50); 
  }
}

// ==========================================
// 4. WEB SERVER ROUTES
// ==========================================
void setupRoutes() {
  server.serveStatic("/", LittleFS, "/index.html");
  server.serveStatic("/style.css", LittleFS, "/style.css");
  server.serveStatic("/logo.png", LittleFS, "/logo.png"); // Note: Changed to .png just in case
  server.serveStatic("/logo.jpeg", LittleFS, "/logo.jpeg");
  
  server.on("/stream", HTTP_GET, streamCamera);
  
  server.on("/data", HTTP_GET, []() {
    StaticJsonDocument<256> doc;
    doc["fill"] = fillLevel;
    doc["isOpen"] = isBinOpen;
    doc["personDetected"] = personDetected;
    String stateStr[] = {"IDLE", "OPENING", "WAITING", "CLOSING"};
    doc["state"] = stateStr[currentState];
    String res; serializeJson(doc, res); server.send(200, "application/json", res);
  });
  
  server.on("/mode", HTTP_GET, []() {
    String mode = server.arg("mode");
    if (mode == "auto") { 
      isAutoMode = true; 
      stopLid(); currentState = IDLE; 
    } else if (mode == "manual") { 
      isAutoMode = false; 
      stopLid(); currentState = IDLE; 
    }
    server.send(200, "application/json", "{\"success\":true}");
  });
  
  server.on("/open", HTTP_GET, []() {
    if (!isAutoMode) {
      stopLid(); 
      currentState = OPENING; stateStartTime = millis(); openLid(); 
      server.send(200, "application/json", "{\"success\":true}"); 
    } else server.send(400, "application/json", "{\"success\":false, \"error\":\"Bin is in Auto Mode\"}");
  });

  server.on("/close", HTTP_GET, []() {
    if (!isAutoMode) {
      stopLid(); 
      currentState = CLOSING; stateStartTime = millis(); closeLid(); 
      server.send(200, "application/json", "{\"success\":true}"); 
    } else server.send(400, "application/json", "{\"success\":false, \"error\":\"Bin is in Auto Mode\"}");
  });
}

// ==========================================
// 5. ESP32 SETUP
// ==========================================
void setup() {
  Serial.begin(115200);
  
  // Camera Config
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0; config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM; config.pin_d1 = Y3_GPIO_NUM; config.pin_d2 = Y4_GPIO_NUM; config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM; config.pin_d5 = Y7_GPIO_NUM; config.pin_d6 = Y8_GPIO_NUM; config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM; config.pin_pclk = PCLK_GPIO_NUM; config.pin_vsync = VSYNC_GPIO_NUM; config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM; config.pin_sscb_scl = SIOC_GPIO_NUM; config.pin_pwdn = PWDN_GPIO_NUM; config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000; config.pixel_format = PIXFORMAT_JPEG; config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 12; config.fb_count = 2;
  esp_camera_init(&config);

  // Pins
  pinMode(UP_RELAY_PIN, OUTPUT); pinMode(DOWN_RELAY_PIN, OUTPUT); stopLid();
  pinMode(TRIG_PIN_1, OUTPUT); pinMode(ECHO_PIN_1, INPUT);
  
  // Mount LittleFS & Load TFLite Model
  if (!LittleFS.begin(true)) { Serial.println("LittleFS Mount Failed"); return; }
  
  File modelFile = LittleFS.open("/model.tflite", "r");
  if (modelFile) {
    size_t modelSize = modelFile.size();
    uint8_t* modelData = (uint8_t*)malloc(modelSize);
    modelFile.read(modelData, modelSize); modelFile.close();
    model = tflite::GetModel(modelData);
    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;
    interpreter->AllocateTensors();
    input = interpreter->input(0);
    output = interpreter->output(0);
    Serial.println("✅ TFLite Model Loaded");
  } else Serial.println("❌ Failed to load model.tflite");

  // WiFi & Server
  WiFi.softAP(ssid, password); 
  Serial.println("IP: " + WiFi.softAPIP().toString());
  setupRoutes(); 
  server.begin();
}

// ==========================================
// 6. MAIN LOOP (STATE MACHINE)
// ==========================================
void loop() {
  server.handleClient();

  if (millis() - lastReadingTime >= READING_INTERVAL) {
    lastReadingTime = millis();

    // 1. Update Ultrasonic Fill Level
    float dist1 = readUltrasonic(TRIG_PIN_1, ECHO_PIN_1);
    if (dist1 > 0 && dist1 <= BIN_HEIGHT) { 
      fillLevel = constrain(((BIN_HEIGHT - dist1) / BIN_HEIGHT) * 100, 0, 100); 
    }

    // 2. Run AI Detection (every 300ms to prevent freezing)
    static unsigned long lastInference = 0;
    if (millis() - lastInference > 300) { 
      lastInference = millis();
      personDetected = runObjectDetection(); 
    }

    // 3. STATE MACHINE
    if (isAutoMode) {
      switch (currentState) {
        case IDLE:
          if (personDetected && fillLevel < FULL_THRESHOLD) {
            currentState = OPENING; stateStartTime = millis(); openLid();
          }
          break;
        case OPENING:
          if (millis() - stateStartTime >= openingTime) { 
            stopLid(); currentState = WAITING_FOR_USER; stateStartTime = millis(); personLeftTime = 0; 
          }
          break;
        case WAITING_FOR_USER:
          if (personDetected) { 
            personLeftTime = 0; stateStartTime = millis(); 
          } else if (personLeftTime == 0) { 
            personLeftTime = millis(); 
          }
          if (millis() - stateStartTime >= waitAfterOpen && personLeftTime > 0 && millis() - personLeftTime >= waitAfterPersonLeft) {
            currentState = CLOSING; stateStartTime = millis(); closeLid();
          }
          break;
        case CLOSING:
          if (millis() - stateStartTime >= closingTime) { 
            stopLid(); currentState = IDLE; 
          }
          break;
      }
      // Emergency close if bin physically full
      if (fillLevel >= FULL_THRESHOLD && currentState != IDLE && currentState != CLOSING) {
        currentState = CLOSING; stateStartTime = millis(); closeLid();
      }
    } else {
      // MANUAL MODE: Ensure timers finish if manually triggered
      if (currentState == OPENING && millis() - stateStartTime >= openingTime) { stopLid(); currentState = IDLE; }
      if (currentState == CLOSING && millis() - stateStartTime >= closingTime) { stopLid(); currentState = IDLE; }
    }
  }
}
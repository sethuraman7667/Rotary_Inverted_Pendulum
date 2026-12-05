
#include <Arduino.h>
#include <Wire.h>
#include <SimpleFOC.h>

#include "policy_inference.h"

// ----------------------------------
// HARDWARE CONFIGURATION
// ----------------------------------

#define IN1_PIN 25
#define IN2_PIN 26
#define IN3_PIN 27
#define EN_PIN  14

// Do not guess these values.
// Measure resistance and count rotor pole pairs first.
#define MOTOR_POLE_PAIRS       7       // PLACEHOLDER ONLY
#define PHASE_RESISTANCE_OHM   10.0f   // PLACEHOLDER ONLY

#define MOTOR_KV 140.0f

// AS5600 encoder assumption
MagneticSensorI2C sensor = MagneticSensorI2C(AS5600_I2C);

// Motor and driver
BLDCMotor motor(
    MOTOR_POLE_PAIRS,
    PHASE_RESISTANCE_OHM,
    MOTOR_KV
);

BLDCDriver3PWM driver(
    IN1_PIN,
    IN2_PIN,
    IN3_PIN,
    EN_PIN
);

// ----------------------------------
// TRAINING PARAMETERS
// ----------------------------------

const float TRAINED_TORQUE_LIMIT = 0.05f;

// Initial conservative hardware limit.
// Increase only after validation.
const float STARTUP_TORQUE_LIMIT = 0.005f;
const float STARTUP_CURRENT_LIMIT = 0.10f;

const float KT_ESTIMATE =
    60.0f / (2.0f * PI * MOTOR_KV);

const uint32_t POLICY_INTERVAL_US = 50000;

// Change to -1 if physical angle direction
// is opposite to the MuJoCo convention.
const float ENCODER_SIGN = 1.0f;

// ----------------------------------
// STATE
// ----------------------------------

float uprightOffset = 0.0f;
float iqCommand = 0.0f;

bool calibrated = false;
bool armed = false;

uint32_t lastPolicyTime = 0;

// ----------------------------------
// HELPERS
// ----------------------------------

float wrapToPi(float angle) {

    while (angle > PI) {
        angle -= 2.0f * PI;
    }

    while (angle < -PI) {
        angle += 2.0f * PI;
    }

    return angle;
}

// ----------------------------------
// SETUP
// ----------------------------------

void setup() {

    Serial.begin(115200);

    Serial.println("SAC Pendulum Controller");

    // Encoder
    Wire.begin(21, 22);

    sensor.init();
    motor.linkSensor(&sensor);

    // Driver
    driver.voltage_power_supply = 8.0f;
    driver.voltage_limit = 1.0f;

    if (!driver.init()) {
        Serial.println("Driver initialization failed");
        while (true) {}
    }

    motor.linkDriver(&driver);

    // Torque control using estimated current.
    // This is not measured phase current.
    motor.controller = MotionControlType::torque;

    motor.torque_controller =
        TorqueControlType::estimated_current;

    motor.voltage_limit = 1.0f;

    motor.updateCurrentLimit(STARTUP_CURRENT_LIMIT);

    motor.LPF_velocity.Tf = 0.01f;

    // FOC initialization
    if (!motor.init()) {
        Serial.println("Motor initialization failed");
        while (true) {}
    }

    if (!motor.initFOC()) {
        Serial.println("FOC alignment failed");
        while (true) {}
    }

    motor.move(0.0f);

    Serial.println("FOC ready.");
    Serial.println("Place pendulum upright, then send U.");
    Serial.println("Send S to arm. Send X to stop.");
}

// ----------------------------------
// SERIAL SAFETY COMMANDS
// ----------------------------------

void readCommands() {

    while (Serial.available()) {

        char c = Serial.read();

        if (c == 'U' || c == 'u') {

            armed = false;
            iqCommand = 0.0f;

            uprightOffset = motor.shaft_angle;
            calibrated = true;

            Serial.println("Upright reference captured.");
        }

        else if (c == 'S' || c == 's') {

            if (calibrated) {
                armed = true;
                lastPolicyTime = micros();

                Serial.println("Policy armed.");
            }
            else {
                Serial.println("Calibrate first using U.");
            }
        }

        else if (c == 'X' || c == 'x') {

            armed = false;
            iqCommand = 0.0f;

            Serial.println("Policy stopped.");
        }
    }
}

// ----------------------------------
// SAC CONTROL
// ----------------------------------

void updatePolicy() {

    // Angle relative to upright position
    float theta = wrapToPi(
        ENCODER_SIGN *
        (motor.shaft_angle - uprightOffset)
    );

    // Match the training observation order exactly
    float obs[3] = {
        cosf(theta),
        sinf(theta),
        ENCODER_SIGN * motor.shaft_velocity
    };

    // SAC normalized action
    float action = runSACPolicy(obs);

    action = constrain(action, -1.0f, 1.0f);

    // Original training torque mapping
    float requestedTorque =
        action * TRAINED_TORQUE_LIMIT;

    // Conservative hardware bring-up clamp
    requestedTorque = constrain(
        requestedTorque,
        -STARTUP_TORQUE_LIMIT,
        STARTUP_TORQUE_LIMIT
    );

    // Approximate torque -> q-axis current
    iqCommand = requestedTorque / KT_ESTIMATE;

    iqCommand = constrain(
        iqCommand,
        -STARTUP_CURRENT_LIMIT,
        STARTUP_CURRENT_LIMIT
    );

    Serial.print("theta=");
    Serial.print(theta, 4);

    Serial.print(" velocity=");
    Serial.print(motor.shaft_velocity, 4);

    Serial.print(" action=");
    Serial.print(action, 4);

    Serial.print(" iq=");
    Serial.println(iqCommand, 4);
}

// ----------------------------------
// MAIN LOOP
// ----------------------------------

void loop() {

    // Run the FOC loop continuously
    motor.loopFOC();

    readCommands();

    if (armed) {

        uint32_t now = micros();

        if ((uint32_t)(now - lastPolicyTime)
            >= POLICY_INTERVAL_US) {

            lastPolicyTime = now;
            updatePolicy();
        }

        motor.move(iqCommand);
    }
    else {

        iqCommand = 0.0f;
        motor.move(0.0f);
    }
}

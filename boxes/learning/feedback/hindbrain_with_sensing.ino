/* Arduino sketch for controlling the "hindbrain" - the Arduino Nano driving the servos for our robot.
Author: Eirinn Mackay

This version ("hindbrain_with_sensing") is a copy of hindbrain-serial.ino with one
addition: it can read the 6-axis IMU (LSM6DSOX) mounted on the robot and report
the accelerometer and gyroscope values over serial.

Wiring: continuous rotation servo for the left and right driving wheels on pins D9 and D10, respectively.
Standard servos for pan and tilt on pins D3 and D4, respectively.
The LSM6DSOX IMU is connected to the I2C bus: SDA to A4, SCL to A5 (and 3.3V and GND).
Commands are sent from the Raspberry Pi to the Arduino Nano over serial (115200 baud), one line per command:
    <char><integer>
Where <char> is one of:
 - p: pan servo
 - t: tilt servo
 - l: left wheel servo
 - r: right wheel servo
 - e: enable (engage motors)
 - d: disable (disengage motors)
 - ?: report one IMU sensor line (no integer needed)
 - s: start streaming IMU sensor values (no integer needed)
 - S: stop streaming IMU sensor values (no integer needed)

And <integer> is the desired position for the servo:
    - 0-180 for pan and tilt,
    - 0-180 for left and right wheels, where 90 is stop, 0 is full speed backwards, and 180 is full speed forwards

IMU readings are emitted as plain comma-separated lines with no prefix:
    ax,ay,az,gx,gy,gz
where ax,ay,az are acceleration in m/s^2 and gx,gy,gz are angular velocity in rad/s.

The 's' command starts streaming this line at about 50 Hz (every 20 ms) until the
'S' command is received. Using plain CSV means the stream can also be plotted
directly in the Arduino Serial Plotter. The '?' command still returns one line on
demand.

If the IMU was not found at startup, '?' and 's' print an error message instead.
Startup and error messages are plain text, so host software should ignore any line
that is not exactly six comma-separated numbers.

All the motor commands (e, d, p, t, l, r) are silent - they send no reply. Apart
from the two lines printed once at startup, the Arduino only produces output while
streaming or in reply to '?'.

Note: the right wheel servo is mounted in reverse, so a value LESS than 90 makes the right wheel drive the robot forwards (and a value greater than 90 drives it backwards). The left wheel is mounted normally (greater than 90 is forwards). Any host software that drives this sketch must account for this.

The commands 'e' and 'd' are used to enable and disable the motors, and do not need to be followed by an integer.
Motors are disabled by default on startup. When the motors are disabled, the servos are unpowered, enabling manual movement if required.
Send the 'e' command to enable the motors before sending any other commands.
The builtin LED will flash to indicate that the motors are powered.

Important: commands must end with a newline character (linefeed or carriage return).
The arduino serial monitor adds this automatically, but PySerial does not.

Libraries required (install with the Arduino Library Manager):
 - "Adafruit LSM6DSOX" (which also needs "Adafruit Unified Sensor" and "Adafruit BusIO")
*/

#include <Servo.h>
#include <Wire.h>
#include <Adafruit_LSM6DSOX.h>

Servo pan, tilt, leftWheel, rightWheel; // declare Servo objects from the servo library
Adafruit_LSM6DSOX lsm6dsox; // declare the IMU object
bool imuOK = false; // flag to track whether the IMU was found at startup
bool motorsEnabled = false; // flag to track whether the motors are enabled or disabled
bool streaming = false; // flag to track whether IMU values are being streamed
const unsigned long STREAM_INTERVAL_MS = 20; // emit an IMU line every 20 ms (~50 Hz)
unsigned long lastStreamTime = 0; // variable to track the last time an IMU line was sent
long lastLEDflashTime = 0; // variable to track the last time the LED was flashed

void setup() {
    Serial.begin(115200);
    pinMode(13, OUTPUT); // Set the builtin LED pin as an output
    digitalWrite(13, LOW); // Initialize the builtin LED to off

    // Start the IMU on the I2C bus (A4 = SDA, A5 = SCL on the Nano).
    // The LSM6DSOX answers at address 0x6A by default (0x6B if SA0 is pulled high).
    if (!lsm6dsox.begin_I2C()) {
        Serial.println("LSM6DSOX not found - check the I2C wiring (SDA->A4, SCL->A5)");
    } else {
        lsm6dsox.setAccelRange(LSM6DSOX_ACCEL_RANGE_2_G);
        lsm6dsox.setGyroRange(LSM6DSOX_GYRO_RANGE_250_DPS);
        lsm6dsox.setAccelDataRate(LSM6DSOX_RATE_104_HZ);
        lsm6dsox.setGyroDataRate(LSM6DSOX_RATE_104_HZ);
        imuOK = true;
        Serial.println("LSM6DSOX ready");
    }
}

// Read the latest accelerometer/gyroscope values and print one CSV line.
void send_imu_line() {
    sensors_event_t accel, gyro, temp;
    lsm6dsox.getEvent(&accel, &gyro, &temp);
    // Send them on one line: ax,ay,az (m/s^2) then gx,gy,gz (rad/s)
    Serial.print(accel.acceleration.x, 4);
    Serial.print(",");
    Serial.print(accel.acceleration.y, 4);
    Serial.print(",");
    Serial.print(accel.acceleration.z, 4);
    Serial.print(",");
    Serial.print(gyro.gyro.x, 4);
    Serial.print(",");
    Serial.print(gyro.gyro.y, 4);
    Serial.print(",");
    Serial.println(gyro.gyro.z, 4);
}

void loop() {
    if(Serial.available()){
        // Read the incoming byte:
        int incomingByte = Serial.read();
        // if the byte is a recognised command character, read the next integer (if necessary) and set the servo position accordingly
        // Motor commands are silent: they send no reply. Sensor values are
        // emitted as plain CSV while streaming or in reply to '?'.
        switch(incomingByte) {
            case 'e': {
                motorsEnabled = true;
                leftWheel.attach(9);
                rightWheel.attach(10);
                pan.attach(3);
                tilt.attach(4);
                break;
            }
            case 'd': {
                motorsEnabled = false;
                leftWheel.detach();
                rightWheel.detach();
                pan.detach();
                tilt.detach();
                break;
            }
            case 'p': {
                int panAngle = Serial.parseInt();
                pan.write(panAngle);
                break;
            }
            case 't': {
                int tiltAngle = Serial.parseInt();
                tilt.write(tiltAngle);
                break;
            }
            case 'l': {
                int leftWheelAngle = Serial.parseInt();
                leftWheel.write(leftWheelAngle);
                break;
            }
            case 'r': {
                int rightWheelAngle = Serial.parseInt();
                rightWheel.write(rightWheelAngle);
                break;
            }
            case 's': {
                if (!imuOK) {
                    Serial.println("IMU not available");
                    break;
                }
                streaming = true;
                lastStreamTime = millis();
                break;
            }
            case 'S': {
                streaming = false;
                break;
            }
            case '?': {
                if (!imuOK) {
                    Serial.println("IMU not available");
                    break;
                }
                send_imu_line();
                break;
            }
        }
    }

    // Emit IMU values at a fixed rate while streaming is enabled.
    if (streaming && imuOK) {
        unsigned long now = millis();
        if (now - lastStreamTime >= STREAM_INTERVAL_MS) {
            lastStreamTime = now;
            // Only print if there is room for a whole line (~52 bytes max)
            // so a slow or non-reading host can never block servo handling.
            if (Serial.availableForWrite() >= 56) {
                send_imu_line();
            }
        }
    }

    if (motorsEnabled) {
        if (millis() - lastLEDflashTime >= 250) { // flash the LED every 250ms
            digitalWrite(13, !digitalRead(13)); // toggle the LED state
            lastLEDflashTime = millis();
        }
    } else {
        digitalWrite(13, LOW); // turn off the builtin LED to indicate that the motors are unpowered
    }
}
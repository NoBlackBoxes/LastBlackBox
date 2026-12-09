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
 - ?: report the IMU sensor values (no integer needed)

And <integer> is the desired position for the servo:
    - 0-180 for pan and tilt,
    - 0-180 for left and right wheels, where 90 is stop, 0 is full speed backwards, and 180 is full speed forwards

The '?' command replies with one line of comma-separated values:
    ax,ay,az,gx,gy,gz
where ax,ay,az are acceleration in m/s^2 and gx,gy,gz are angular velocity in rad/s.
If the IMU was not found at startup, the '?' command replies with an error message instead.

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

void loop() {
    if(Serial.available()){
        // Read the incoming byte:
        int incomingByte = Serial.read();
        // if the byte is a recognised command character, read the next integer (if necessary) and set the servo position accordingly
        switch(incomingByte) {
            case 'e': {
                Serial.println("Enabling motors");
                motorsEnabled = true;
                leftWheel.attach(9);
                rightWheel.attach(10);
                pan.attach(3);
                tilt.attach(4);
                break;
            }
            case 'd': {
                Serial.println("Disabling motors");
                motorsEnabled = false;
                leftWheel.detach(); 
                rightWheel.detach();
                pan.detach();
                tilt.detach();
                break;
            }
            case 'p': {
                int panAngle = Serial.parseInt();
                Serial.print("Panning to ");
                Serial.println(panAngle);
                pan.write(panAngle);
                break;
            }
            case 't': {
                int tiltAngle = Serial.parseInt();
                Serial.print("Tilting to ");
                Serial.println(tiltAngle);
                tilt.write(tiltAngle);
                break;
            }
            case 'l': {
                int leftWheelAngle = Serial.parseInt();
                Serial.print("Setting left wheel to ");
                Serial.println(leftWheelAngle);
                leftWheel.write(leftWheelAngle);
                break;
            }
            case 'r': {
                int rightWheelAngle = Serial.parseInt();
                Serial.print("Setting right wheel to ");
                Serial.println(rightWheelAngle);
                rightWheel.write(rightWheelAngle);
                break;
            }
                        case '?': {
                                        if (!imuOK) {
                                            Serial.println("IMU not available");
                                            break;
                                        }
                                        // Read the latest accelerometer and gyroscope values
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
                                        break;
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
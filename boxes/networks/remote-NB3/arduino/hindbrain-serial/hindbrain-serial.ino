/* Arduino sketch for controlling the "hindbrain" - the Arduino Nano driving the servos for our robot.
Author: Eirinn Mackay

Wiring: continuous rotation servo for the left and right driving wheels on pins D9 and D10, respectively. 
Standard servos for pan and tilt on pins D3 and D4, respectively. 
Commands are sent from the Raspberry Pi to the Arduino Nano over serial (115200 baud), one line per command:
    <char><integer>
Where <char> is one of:
 - p: pan servo
 - t: tilt servo
 - l: left wheel servo
 - r: right wheel servo
 - e: enable (engage motors)
 - d: disable (disengage motors)

And <integer> is the desired position for the servo:
    - 0-180 for pan and tilt,
    - 0-180 for left and right wheels, where 90 is stop, 0 is full speed backwards, and 180 is full speed forwards

Note: the right wheel servo is mounted in reverse, so a value LESS than 90 makes the right wheel drive the robot forwards (and a value greater than 90 drives it backwards). The left wheel is mounted normally (greater than 90 is forwards). Any host software that drives this sketch must account for this.

The commands 'e' and 'd' are used to enable and disable the motors, and do not need to be followed by an integer. 
Motors are disabled by default on startup. When the motors are disabled, the servos are unpowered, enabling manual movement if required. 
Send the 'e' command to enable the motors before sending any other commands.
The builtin LED will flash to indicate that the motors are powered. 

Important: commands must end with a newline character (linefeed or carriage return). 
The arduino serial monitor adds this automatically, but PySerial does not.
*/

#include <Servo.h>

Servo pan, tilt, leftWheel, rightWheel; // declare Servo objects from the servo library
bool motorsEnabled = false; // flag to track whether the motors are enabled or disabled
long lastLEDflashTime = 0; // variable to track the last time the LED was flashed

void setup() {
    Serial.begin(115200);
    pinMode(13, OUTPUT); // Set the builtin LED pin as an output
    digitalWrite(13, LOW); // Initialize the builtin LED to off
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
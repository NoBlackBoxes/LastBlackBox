# Learning : Feedback

This box is about **control using feedback**. We will attach a motion sensor to the robot so we can measure what it is *actually* doing, and correcting the motors until it does what we want.

Say we want to make the NB3 drive in a square:

1. drive forwards in a straight line,
2. turn 90 degrees to the right,
3. repeat four times.

The difficulty with "driving in a straight line" is that the two continuous-rotation servos that we we use for our wheels are never perfectly matched, so "both wheels forwards" almost never means "straight ahead" - the robot curves left or right. Similarly, "turn 90 degrees to the right" is impossible without knowing the exact speed of the motors. The only way to do these things accurately is to **measure** the motion and correct it. That is feedback.

## The hardware

- A **LSM6DSOX** 6-axis IMU (accelerometer + gyroscope) is connected to the Arduino Nano's I2C bus:
   - **SDA to A4, SCL to A5**, plus 3.3V and GND.
   - TODO: clarify Stemma QT wiring.
- The IMU is mounted flat on the robot, so its **Z axis points straight up**. That means the Z gyroscope measures how fast the robot is turning left or right - its *angular velocity*.

> **About the IMU:** The [Inertial Measurement Unit (IMU)](https://en.wikipedia.org/wiki/Inertial_measurement_unit) is a chip containing a 3-axis accelerometer and a 3-axis gyroscope. For an overview of how MEMS sensing works, see [this article](https://howtomechatronics.com/how-it-works/electrical-engineering/mems-accelerometer-gyrocope-magnetometer-arduino/).

> **About I2C:** this is a communication bus (wires) and a protocol for communication between a microcontroller (your Arduino Nano) and a peripheral (the IMU). If you are curious about I2C, check out [Adafruit's guide on the topic](https://learn.adafruit.com/working-with-i2c-devices/overview).
I2C commands are similar to our (char)(integer) command strings that we use with our RPi-Hindbrain communication, but generally more complicated. Assembling commands by hand is very tedious, so we will use an Arduino library provided by Adafruit specifically for the LSM6DSOX. This wraps up the I2c commands into developer-friendly functions.

## Files

Name|Description
:-------|:----------
`hindbrain_with_sensing.ino`|This is our hindbrain servo controller, extended to support a `?` command that reports the LSM6DSOX accelerometer and gyroscope.
`navigation.py`|Example Python script that drives the robot in a square using gyro feedback. Run it with `--debug` to get a CSV trace instead of messages.
`plot_navigation.py`|Runs `navigation.py --debug`, then plots the yaw angle and yaw rate against time with the drive/turn commands marked, so you can see (for example) whether the robot keeps rotating after a stop command.


---

## Part 1: How the wheels steer the robot

### A robot with two driven wheels

Our robot is a triangle. Two powered wheels sit at the left and right rear corners, and a passive castor wheel at the front point keeps it balanced.

```
                 ^
                 | forwards
              .-----.
             /       \
            /  castor \
           /     o     \
          /             \
         /               \
        /                 \
       o-------------------o
     LEFT                 RIGHT
     wheel                 wheel
       <-------- b -------->
```

Each driven wheel can be told to roll forwards or backwards at any speed. Let

- $v_L$ = speed of the left wheel,
- $v_R$ = speed of the right wheel,
- $b$ = distance between the wheels (the *wheelbase*).

### Same speed: straight line

If both wheels turn at the same speed, $v_L = v_R = v$, the robot moves straight forwards (or backwards) at speed $v$. It does not rotate at all.

### Different speeds: a curve

If the right wheel turns a little faster than the left, the right side of the robot travels further in the same time. The robot must therefore swing around to the left - it follows a circular arc.

Think of the robot as a rigid body rotating about some point on the line joining the wheels. The centre of the robot moves at the average of the two wheel speeds:

$$v = \frac{v_L + v_R}{2}$$

and the robot rotates with angular velocity:

$$\omega = \frac{v_R - v_L}{b}$$

(positive = turning left, negative = turning right). Two special cases make this concrete:

- **Spin on the spot:** $v_L = -v_R$. The average is zero, so the robot goes nowhere, but $\omega = 2v_R/b$ - it turns on the spot. This is how `navigation.py` makes a 90 degree turn.
- **Pivot around one wheel:** $v_L = 0$. The robot rotates around the stationary left wheel.

### Speed and turning are independent

The two equations above are the key to the whole folder. We can choose the **average** wheel speed and the **difference** independently:

$$v_L = v - \frac{\omega b}{2}, \qquad v_R = v + \frac{\omega b}{2}$$

So we can say "keep moving forwards at speed $v$, *and* turn at rate $\omega$" at the same time. In `navigation.py` this appears as:

```python
set_wheel_speeds(BASE_SPEED - turn, BASE_SPEED + turn)
```

`BASE_SPEED` sets the average (how fast we drive), and `turn` sets the difference (how fast we rotate). Changing `turn` never changes the average speed - it only steers. `set_wheel_speeds` takes care of the fact that the right servo is mounted in reverse, so a positive speed means "forwards" for both wheels.

### From numbers to servo commands

The servos are continuous-rotation, so a command is a *speed*, not a position:

- left wheel: `90` = stop, `180` = full speed forwards,
- right wheel: `90` = stop, `0` = full speed forwards (it is mounted in reverse).

That is why "forwards" is `set_wheels(180, 0)` and "spin right" is left forwards with right backwards.

---

## Part 2: Closing the loop with P control

### The problem with open loop

We could try to drive a square *without* sensors: "full speed for 2 seconds" and "spin right for 0.4 seconds". This is **open-loop** control - we command the motors and hope. It fails because:

- the two servos are not identical, so the robot curves;
- the battery voltage, the floor surface, and the castor wheel all change the motion;
- a timed spin has no idea how far the robot actually turned.

### Measure the error

The gyroscope measures angular velocity $\omega$ directly (in rad/s, around the vertical Z axis). We want to drive straight, so our **goal** is $\omega = 0$. The **error** is how far we are from the goal:

$$e = \omega_{goal} - \omega_{measured} = 0 - \omega_{measured}$$

### Proportional control

A **P controller** makes the correction proportional to the error:

$$u = K_p \, e$$

- If the robot is turning left ($\omega > 0$), the error is negative, so $u$ is negative: we speed up the left wheel and slow the right one, rotating the robot back to the right.
- If it is turning right, the correction pushes it left.
- The bigger the unwanted rotation, the bigger the correction. As the robot straightens, the correction shrinks to zero.

In `navigation.py`:

```python
error = 0.0 - yaw_rate     # goal: no rotation at all
turn = KP * error          # proportional correction
set_wheel_speeds(BASE_SPEED - turn, BASE_SPEED + turn)
```

This loop runs about 50 times per second. Each time it measures, computes the error, and nudges the wheels. That is a **feedback loop**.

### Choosing $K_p$

- **Too small:** the robot reacts lazily and keeps curving for a long time.
- **Too large:** the robot overcorrects, swings the other way, and weaves or oscillates.
- **Just right:** it settles quickly onto a straight line.

Start small and increase `KP` until it corrects promptly without oscillating.

### Why we also need $K_i$

A P controller always needs a standing error to produce a standing correction. Keeping two mismatched servos in a straight line takes a small, permanent difference between the wheel speeds, and with P alone the only way to get that difference is for the robot to keep rotating slowly. The drift never disappears, it only gets smaller as you raise $K_p$ - at the cost of a twitchy robot. The **integral** (I) term fixes this by adding up the error over time:

$$u = K_p\,e + K_i \sum e \, \Delta t$$

As soon as that sum has grown large enough to supply the correction on its own, the error can fall to zero and the robot really does drive straight. The sum is in radians, so it is easy to read: it is roughly the heading error the robot has been carrying, and $1/K_i$ sets how quickly that memory builds up. Two practical details: clear the sum at the start of each straight section (otherwise it carries the error from the last one with it), and clamp it (`KI_LIMIT` in `navigation.py`), or it can build up while the robot is standing still and then produce a lurch as soon as it moves.

### Turning exactly 90 degrees

For the turn we use the same sensor differently. Angular velocity is the rate of change of angle, so we add up (integrate) the gyro readings over time:

$$\theta = \sum \omega \, \Delta t$$

We spin on the spot and stop as soon as $\theta$ reaches $-90^\circ$ ($-\pi/2$ radians; negative because a right turn is clockwise). No more guessing with timers - the gyro tells us when we are there.

### Two practical details

- **Gyro bias.** A real gyro does not read exactly zero when it is still; it has a small offset that also drifts with temperature. `calibrate_gyro()` measures this offset while the robot stands still, and we subtract it from every reading. Keep the robot still during calibration.
- **Mounting direction.** If the IMU is mounted upside down, "positive" means the opposite direction. Flip `GYRO_Z_SIGN` to `-1` if the robot turns the wrong way or the straight-line controller steers *into* the curve instead of out of it.

---

## Running it

1. Install the Arduino libraries with the Library Manager: **Adafruit LSM6DSOX** (it will also ask for **Adafruit Unified Sensor** and **Adafruit BusIO**).
2. Wire the IMU: SDA to A4, SCL to A5, 3.3V and GND.
3. Upload `hindbrain_with_sensing.ino` to the Arduino Nano.
4. Open the Serial Monitor at 115200 baud and send `?`. You should get one line of six numbers, for example:

   ```
   0.1234,-0.0456,9.7812,0.0012,-0.0034,0.0007
   ```

   The last number is the Z gyro. Turn the robot by hand and watch it change sign.

5. On the Raspberry Pi, activate the LBB virtual environment (see the [virtual environment guide](../../../python/virtual_environments/README.md)) and run:

   ```bash
   python navigation.py
   ```

   Keep the robot still while it calibrates, then put it on the floor with room to move.

## Things to try

- Set `KP = 0`. What happens to the square? (This is open-loop driving again.)
- Double `KP` until the robot oscillates. What does the motion look like?
- Print `yaw_rate` and `turn` while driving. Watch the correction shrink as the robot straightens.
- Drive a bigger square by increasing `DRIVE_TIME`. Does the turn still land at 90 degrees?
- The gyro drifts over time. After a few squares, does the robot still drive straight? How could you measure and remove the drift?

